# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Inkling-loop flavors: a looped model and its non-looped baseline per size.

Flavor names give total and active parameters, e.g. ``113M-A25M`` is ~113M
total with ~25M active per token (see SIZES.md).
"""

import dataclasses
import math
from functools import partial

import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.common import Sigmoid, VocabParallelEmbedding
from torchtitan.models.common.attention import FlexInnerAttention
from torchtitan.models.common.config_utils import (
    make_moe_config,
    make_routed_experts_config,
    make_router_config,
)
from torchtitan.models.common.decoder_sharding import (
    lm_head_sharding_config,
    norm_sharding_config,
    replicated_state_sharding_config,
    token_embedding_sharding_config,
)
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.nn_modules import RMSNorm

from .model import (
    AttentionResidual,
    DynamicShortConvolution,
    InklingAttention,
    InklingBlock,
    InklingLoopModel,
    MessageGate,
    ShortConvolution,
    SoftcappedLinear,
    SoftcappedSwiGLU,
)

__all__ = ["MODEL_FLAVORS", "build_model_config"]


@dataclasses.dataclass(frozen=True, kw_only=True)
class _Size:
    dim: int
    num_layers: int
    layers_per_block: int
    """Attention-residual block size (Inkling: 6 of 24 layers)."""
    n_heads: int
    n_kv_heads: int
    head_dim: int
    num_experts: int
    top_k: int
    expert_dim: int
    vocab_size: int
    max_context_length: int
    core: tuple[int, int] | None
    """``[start, end)`` of the looped core, ``None`` for the baseline."""
    num_passes: int = 3
    gate_rank: int | None = 64
    """Message-gate bottleneck. ``None``: plain loop, no messages or gates."""
    parallel_core_blocks: bool = False
    """Ablation: the core's blocks run side by side, combined by a learned
    attention-residual mix (``LoopConfig.parallel_combine``)."""


# Inkling 2 Mini values that do not scale with size.
_STD = 0.02
_EPS = 1e-6
_CONV_KERNEL = 4
_REL_DIM = 16
_REL_EXTENT = 1024
_REL_L2_CLIP = 8.0
_LOG_SCALING_ALPHA = 0.1
_LOG_SCALING_N_FLOOR = 8192
_MLP_GATE_SOFTCAP = 4.0
_MLP_UP_SOFTCAP = 25.0
_LOGIT_SOFTCAP = 30.0

_NORMAL = partial(nn.init.normal_, std=_STD)
_LINEAR_INIT = {"weight": _NORMAL}
_ONES = {"weight": nn.init.ones_}


def _linear(in_features: int, out_features: int, **kwargs) -> Linear.Config:
    return Linear.Config(
        in_features=in_features,
        out_features=out_features,
        param_init=_LINEAR_INIT,
        sharding_config=replicated_state_sharding_config("weight"),
        # Every _linear runs inside the inkling_block compile region, which
        # cannot trace the in-place WGRAD accumulation.
        inplace_wgrad_accum=False,
        **kwargs,
    )


def _norm(dim: int) -> RMSNorm.Config:
    return RMSNorm.Config(
        normalized_shape=dim,
        eps=_EPS,
        param_init=_ONES,
        sharding_config=replicated_state_sharding_config("weight"),
    )


def _attention_residual(dim: int, num_queries: int) -> AttentionResidual.Config:
    # Zero queries: every state starts with equal weight.
    return AttentionResidual.Config(
        dim=dim,
        num_queries=num_queries,
        param_init={"query_ND": nn.init.zeros_},
        sharding_config=replicated_state_sharding_config("query_ND"),
        preserve_dtype_params=("query_ND",),
    )


def _short_conv(dim: int) -> ShortConvolution.Config:
    return ShortConvolution.Config(
        dim=dim,
        kernel_size=_CONV_KERNEL,
        param_init={"weight_CD": _NORMAL},
        sharding_config=replicated_state_sharding_config("weight_CD"),
        preserve_dtype_params=("weight_CD",),
    )


def _dynamic_conv(s: _Size) -> DynamicShortConvolution.Config:
    return DynamicShortConvolution.Config(
        num_heads=s.n_kv_heads,
        head_dim=s.head_dim,
        kernel_size=_CONV_KERNEL,
        weight_proj=_linear(s.dim, s.n_kv_heads * _CONV_KERNEL),
        param_init={"static_weight_CF": nn.init.zeros_},
        sharding_config=replicated_state_sharding_config("static_weight_CF"),
        preserve_dtype_params=("static_weight_CF",),
    )


def _attention(s: _Size) -> InklingAttention.Config:
    q_dim = s.n_heads * s.head_dim
    kv_dim = s.n_kv_heads * s.head_dim
    return InklingAttention.Config(
        n_heads=s.n_heads,
        n_kv_heads=s.n_kv_heads,
        head_dim=s.head_dim,
        inner_attention=FlexInnerAttention.Config(),
        wq=_linear(s.dim, q_dim),
        wk=_linear(s.dim, kv_dim),
        wv=_linear(s.dim, kv_dim),
        k_conv=_dynamic_conv(s),
        v_conv=_dynamic_conv(s),
        gate_proj=_linear(s.dim, q_dim),
        wo=_linear(q_dim, s.dim),
        sink_proj=_linear(s.dim, s.n_heads),
        rel_proj=_linear(s.dim, s.n_heads * _REL_DIM),
        rel_dim=_REL_DIM,
        rel_extent=_REL_EXTENT,
        # Inkling: sqrt(512) at head_dim 128, i.e. 2 * sqrt(head_dim).
        qk_l2_clip=2 * math.sqrt(s.head_dim),
        rel_l2_clip=_REL_L2_CLIP,
        log_scaling_alpha=_LOG_SCALING_ALPHA,
        log_scaling_n_floor=_LOG_SCALING_N_FLOOR,
        param_init={
            "q_scale_HK": nn.init.ones_,
            "rel_scale_HR": nn.init.ones_,
            "rel_profiles_RE": _NORMAL,
        },
        sharding_config=replicated_state_sharding_config(
            "q_scale_HK", "rel_scale_HR", "rel_profiles_RE"
        ),
    )


def _moe(s: _Size):
    router = make_router_config(
        dim=s.dim,
        num_experts=s.num_experts,
        gate_param_init=_LINEAR_INIT,
        top_k=s.top_k,
        score_func=Sigmoid.Config(),
        route_norm=True,
        # Inkling: route_scale = top_k = 8, so each chosen expert has weight ~1.
        route_scale=float(s.top_k),
    )
    # The router runs inside the inkling_block compile region (see _linear).
    router = dataclasses.replace(
        router, gate=dataclasses.replace(router.gate, inplace_wgrad_accum=False)
    )
    return make_moe_config(
        num_experts=s.num_experts,
        router=router,
        routed_experts=dataclasses.replace(
            make_routed_experts_config(
                dim=s.dim,
                hidden_dim=s.expert_dim,
                num_experts=s.num_experts,
                top_k=s.top_k,
                param_init={"w1_EFD": _NORMAL, "w2_EDF": _NORMAL, "w3_EFD": _NORMAL},
                enable_ep=False,
            ),
            activation_fn=SoftcappedSwiGLU.Config(
                gate_softcap=_MLP_GATE_SOFTCAP, up_softcap=_MLP_UP_SOFTCAP
            ),
        ),
        # Aux-loss-free balancing bias, updated with the DeepSeek-V3 sign rule.
        load_balance_coeff=1e-3,
        enable_sp=False,
    )


def _message_gate(s: _Size) -> MessageGate.Config:
    assert s.gate_rank is not None
    fp32 = {"preserve_dtype_params": ("weight",)}
    return MessageGate.Config(
        down_proj=_linear(2 * s.dim, s.gate_rank),
        forget_proj=_linear(s.gate_rank, s.dim, **fp32),
        message_proj=_linear(s.gate_rank, s.dim, **fp32),
    )


def _build(s: _Size) -> InklingLoopModel.Config:
    layers = []
    for i in range(s.num_layers):
        is_core = s.core is not None and s.core[0] <= i < s.core[1]
        has_gates = is_core and s.gate_rank is not None
        layers.append(
            InklingBlock.Config(
                attention=_attention(s),
                feed_forward=_moe(s),
                attention_norm=_norm(s.dim),
                k_norm=_norm(s.dim),
                v_norm=_norm(s.dim),
                ffn_norm=_norm(s.dim),
                attention_input=_attention_residual(s.dim, 3) if i > 0 else None,
                moe_input=_attention_residual(s.dim, 1),
                post_attention_conv=_short_conv(s.dim),
                post_moe_conv=_short_conv(s.dim),
                is_block_boundary=i % s.layers_per_block == 0,
                message_gates=_message_gate(s) if has_gates else None,
            )
        )
    loop = None
    if s.core is not None:
        loop = InklingLoopModel.LoopConfig(
            core_start=s.core[0],
            core_end=s.core[1],
            num_passes=s.num_passes,
            parallel_combine=(
                _attention_residual(s.dim, 1) if s.parallel_core_blocks else None
            ),
            message_input=(
                _attention_residual(s.dim, 4 * (s.core[1] - s.core[0]))
                if s.gate_rank is not None
                else None
            ),
        )
    return InklingLoopModel.Config(
        dim=s.dim,
        vocab_size=s.vocab_size,
        max_context_length=s.max_context_length,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=s.vocab_size,
            embedding_dim=s.dim,
            param_init={"weight": _NORMAL},
            sharding_config=token_embedding_sharding_config(enable_sp=False),
        ),
        embed_norm=_norm(s.dim),
        layers=layers,
        final_input=_attention_residual(s.dim, 1),
        norm=dataclasses.replace(
            _norm(s.dim), sharding_config=norm_sharding_config(enable_sp=False)
        ),
        lm_head=SoftcappedLinear.Config(
            in_features=s.dim,
            out_features=s.vocab_size,
            softcap=_LOGIT_SOFTCAP,
            param_init=_LINEAR_INIT,
            sharding_config=lm_head_sharding_config(),
        ),
        loop=loop,
        local_compile=LocalCompileConfig(regions=["inkling_block", "loss"]),
    )


# S size of SIZES.md: d=512, 8 layers split 2 / 4 / 2, blocks of 2 layers.
# Vocab: /mnt/erl/data/tokenizers/interplay_bpe_op2-20 has 1503 tokens; the
# embedding is padded to 1536 (multiple of 128), the extra rows are never used.
_S = _Size(
    dim=512,
    num_layers=8,
    layers_per_block=2,
    n_heads=8,
    n_kv_heads=2,
    head_dim=64,
    num_experts=32,
    top_k=4,
    expert_dim=256,
    vocab_size=1536,
    max_context_length=2048,
    core=(2, 6),
)

# M, M' and L of SIZES.md: d=768, 64 experts / top-8 of width d/2, so the
# active MoE width equals a dense 4d FFN. They differ only in depth.
_M = _Size(
    dim=768,
    num_layers=8,
    layers_per_block=2,
    n_heads=12,
    n_kv_heads=4,
    head_dim=64,
    num_experts=64,
    top_k=8,
    expert_dim=384,
    vocab_size=1536,
    max_context_length=2048,
    core=(2, 6),
)
_M_DEEP = dataclasses.replace(_M, num_layers=12, layers_per_block=3, core=(3, 9))
_L = dataclasses.replace(_M, num_layers=24, layers_per_block=6, core=(6, 18))

_DEBUG = _Size(
    dim=128,
    num_layers=4,
    layers_per_block=1,
    n_heads=4,
    n_kv_heads=2,
    head_dim=32,
    num_experts=8,
    top_k=2,
    expert_dim=64,
    vocab_size=2048,
    max_context_length=2048,
    core=(1, 3),
)

MODEL_FLAVORS: dict[str, _Size] = {
    "debugmodel": _DEBUG,
    "debugmodel-baseline": dataclasses.replace(_DEBUG, core=None),
    "debugmodel-plainloop": dataclasses.replace(_DEBUG, gate_rank=None),
    "113M-A25M": _S,
    # Same weights as the baseline, core run 3 times as h = core(h).
    "111M-A22M-plainloop": dataclasses.replace(_S, gate_rank=None),
    "111M-A22M-baseline": dataclasses.replace(_S, core=None),
    "475M-A78M-plainloop": dataclasses.replace(_M, gate_rank=None),
    "475M-A78M-baseline": dataclasses.replace(_M, core=None),
    "711M-A116M-plainloop": dataclasses.replace(_M_DEEP, gate_rank=None),
    "711M-A116M-baseline": dataclasses.replace(_M_DEEP, core=None),
    "1.4B-A230M-plainloop": dataclasses.replace(_L, gate_rank=None),
    "1.4B-A230M-baseline": dataclasses.replace(_L, core=None),
}


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    size_overrides: dict | None = None,
) -> InklingLoopModel.Config:
    """``size_overrides``: ``_Size`` fields by name that replace the flavor's
    values, e.g. ``{"dim": 1024, "core": [4, 12]}``."""
    if (
        parallelism.tensor_parallel_degree > 1
        or parallelism.pipeline_parallel_degree > 1
        or parallelism.context_parallel_degree > 1
        or parallelism.expert_parallel_degree > 1
    ):
        raise ValueError("inkling_loop supports data parallelism (FSDP/DDP) only.")
    size = MODEL_FLAVORS[flavor]
    if size_overrides:
        unknown = set(size_overrides) - {f.name for f in dataclasses.fields(_Size)}
        if unknown:
            raise ValueError(f"Unknown model size fields: {sorted(unknown)}")
        overrides = dict(size_overrides)
        if overrides.get("core") is not None:  # JSON gives a list
            overrides["core"] = tuple(overrides["core"])
        size = dataclasses.replace(size, **overrides)
    return _build(size)
