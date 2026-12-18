# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Inkling-style looped MoE decoder (prelude -> core x num_passes -> coda).

Follows the Inkling 2 Mini reference (HF transformers ``inkling2_loop``) with
every layer using full attention. See ARCHITECTURE.md for diagrams.

Shape suffixes used in this file:
    T  packed tokens of the microbatch
    D  model dim
    H  query heads           G  key/value heads
    K  head dim              R  relative-position state dim (d_rel)
    E  relative-position extent (max backward distance with a bias)
    C  short-convolution kernel size (taps)
    S  states stacked for an attention residual (block states + partial)
    N  learned queries of an attention residual
    M  messages per core layer (4: query, key, value, MoE)
"""

import math
from dataclasses import dataclass

import spmd_types as spmd
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchtitan.distributed.local_compile import local_compile
from torchtitan.models.base.model import FlopsEstimator
from torchtitan.models.base.module import Module, ModuleDict
from torchtitan.models.common.activation import BinaryActivationFn
from torchtitan.models.common.attention import (
    Attention,
    AttentionMetadataMap,
    FlexInnerAttention,
)
from torchtitan.models.common.decoder import Decoder, TransformerBlock
from torchtitan.models.common.flops import (
    active_parameter_flops_per_token,
    quadratic_attention_flops_per_token,
)
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.moe import MoE
from torchtitan.models.common.nn_modules import RMSNorm

__all__ = ["InklingLoopModel", "InklingBlock", "InklingAttention"]


def _unweighted_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """RMSNorm without a gain, computed in fp32 (output stays fp32)."""
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


def _l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    """Scale each last-dim vector down to norm ``threshold`` if it is longer."""
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return x * (threshold / (norm + 1e-6)).clamp(max=1.0)


def _softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(x / cap) * cap


def _shifted_taps(
    x_TD: torch.Tensor, positions_T: torch.Tensor, num_taps: int
) -> torch.Tensor:
    """Inputs of a causal short convolution: tap ``c`` is the token ``c`` steps back.

    Taps that reach before the start of the token's document are zero, so the
    convolution does not mix packed documents.
    """
    taps = []
    for lag in range(num_taps):
        shifted_TD = F.pad(x_TD, (0, 0, lag, 0))[: x_TD.shape[0]]
        valid_T1 = (positions_T >= lag).unsqueeze(-1)
        taps.append(shifted_TD * valid_T1)
    return torch.stack(taps)


class SoftcappedSwiGLU(BinaryActivationFn):
    """``softcap(gate) * sigmoid(gate) * softcap(up)``; the sigmoid sees the raw gate."""

    @dataclass(kw_only=True, slots=True)
    class Config(BinaryActivationFn.Config):
        gate_softcap: float
        up_softcap: float

    def __init__(self, config: Config) -> None:
        self.gate_softcap = config.gate_softcap
        self.up_softcap = config.up_softcap

    def _activation_fn(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        dtype = gate.dtype
        gate, up = gate.float(), up.float()
        out = (
            _softcap(gate, self.gate_softcap)
            * torch.sigmoid(gate)
            * _softcap(up, self.up_softcap)
        )
        return out.to(dtype)


class SoftcappedLinear(Linear):
    """Output head with ``cap * tanh(logits / cap)`` on the logits."""

    @dataclass(kw_only=True, slots=True)
    class Config(Linear.Config):
        softcap: float

    def __init__(self, config: Config):
        super().__init__(config)
        self.softcap = config.softcap

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return _softcap(Linear.forward(self, input).float(), self.softcap)


class ShortConvolution(Module):
    """Depthwise causal convolution over tokens, ``(conv(x) + x) / sqrt(C + 1)``.

    ``weight_CD[c]`` weights the token ``c`` steps back.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        kernel_size: int

    def __init__(self, config: Config):
        super().__init__()
        self.kernel_size = config.kernel_size
        self.weight_CD = nn.Parameter(torch.empty(config.kernel_size, config.dim))

    def forward(self, x_TD: torch.Tensor, positions_T: torch.Tensor) -> torch.Tensor:
        dtype = x_TD.dtype
        x_TD = x_TD.float()
        taps_CTD = _shifted_taps(x_TD, positions_T, self.kernel_size)
        out_TD = (taps_CTD * self.weight_CD.float().unsqueeze(1)).sum(0)
        return ((out_TD + x_TD) / math.sqrt(self.kernel_size + 1)).to(dtype)


class DynamicShortConvolution(Module):
    """Short convolution for keys/values whose taps are static per channel plus
    per-token, per-head weights projected from the projection's input.

    ``(conv(x) + x) / sqrt(2C + 1)``.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        num_heads: int
        head_dim: int
        kernel_size: int
        weight_proj: Linear.Config
        """Projects the input ``D`` to ``num_heads * kernel_size`` tap weights."""

    def __init__(self, config: Config):
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.kernel_size = config.kernel_size
        self.static_weight_CF = nn.Parameter(
            torch.empty(config.kernel_size, config.num_heads * config.head_dim)
        )
        self.weight_proj = config.weight_proj.build()

    def forward(
        self,
        x_TF: torch.Tensor,
        dynamic_input_TD: torch.Tensor,
        positions_T: torch.Tensor,
    ) -> torch.Tensor:
        # F = G * K: key/value features of all heads.
        dtype = x_TF.dtype
        num_tokens = x_TF.shape[0]
        dynamic_TGC = self.weight_proj(dynamic_input_TD).float()
        dynamic_TGC = dynamic_TGC.view(num_tokens, self.num_heads, self.kernel_size)
        x_TF = x_TF.float()
        taps_CTF = _shifted_taps(x_TF, positions_T, self.kernel_size)
        taps_CTGK = taps_CTF.view(
            self.kernel_size, num_tokens, self.num_heads, self.head_dim
        )
        static_CGK = self.static_weight_CF.float().view(
            self.kernel_size, self.num_heads, self.head_dim
        )
        dynamic_CTG1 = dynamic_TGC.permute(2, 0, 1).unsqueeze(-1)
        weights_CTGK = static_CGK.unsqueeze(1) + dynamic_CTG1
        out_TF = (taps_CTGK * weights_CTGK).sum(0).reshape(num_tokens, -1)
        return ((out_TF + x_TF) / math.sqrt(2 * self.kernel_size + 1)).to(dtype)


class AttentionResidual(Module):
    """Per-token softmax mix of RMS-normed stacked states with learned queries.

    ``out_n = sum_s softmax_s(q_n . norm(x_s) / sqrt(D)) * norm(x_s)``. Used for
    the block attention residuals (states = finished block states + the
    current partial state) and for the loop messages.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        num_queries: int

    def __init__(self, config: Config):
        super().__init__()
        self.query_ND = nn.Parameter(torch.empty(config.num_queries, config.dim))

    def forward(self, states: list[torch.Tensor]) -> torch.Tensor:
        """``states``: list of ``[T, D]``. Returns ``[T, N, D]`` in fp32."""
        x_TSD = _unweighted_rms_norm(torch.stack(states, dim=-2))
        query_ND = self.query_ND.float()
        # S and N are a handful, so the einsums would be per-token [N, D] x
        # [D, S] bmms. The scores are instead one GEMM over all T * S states,
        # and the weighted sum is a multiply-and-sum that fuses with the norm.
        scores_TSN = x_TSD @ query_ND.t()
        weights_TNS = torch.softmax(
            scores_TSN.transpose(1, 2) / math.sqrt(x_TSD.shape[-1]), dim=-1
        )
        return (weights_TNS.unsqueeze(-1) * x_TSD.unsqueeze(1)).sum(-2)


class MessageGate(Module):
    """``(1 - f) * h + g * msg`` with ``f, g = tanh(W_f z), tanh(W_g z)`` and
    ``z = down(cat(norm(h), norm(msg)))``."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        down_proj: Linear.Config
        """``2D -> rank``."""
        forget_proj: Linear.Config
        """``rank -> D``, kept in fp32."""
        message_proj: Linear.Config
        """``rank -> D``, kept in fp32."""

    def __init__(self, config: Config):
        super().__init__()
        self.down_proj = config.down_proj.build()
        self.forget_proj = config.forget_proj.build()
        self.message_proj = config.message_proj.build()

    def forward(self, h_TD: torch.Tensor, message_TD: torch.Tensor) -> torch.Tensor:
        h_TD, message_TD = h_TD.float(), message_TD.float()
        cat_T2D = torch.cat(
            [_unweighted_rms_norm(h_TD), _unweighted_rms_norm(message_TD)], dim=-1
        )
        z_TR = self.down_proj(cat_T2D.to(self.down_proj.weight.dtype))
        # forget_proj and message_proj keep fp32 weights (preserve_dtype_params).
        forget_TD = torch.tanh(self.forget_proj(z_TR.float()))
        gate_TD = torch.tanh(self.message_proj(z_TR.float()))
        return (1 - forget_TD) * h_TD + gate_TD * message_TD


class InklingAttention(Attention):
    """Full causal GQA with Inkling's extras, NoPE.

    - Q: linear, learned per-head scale, L2 clip, log-length scale.
    - K: linear, dynamic short conv, L2 clip. V: linear, dynamic short conv,
      unweighted RMSNorm. Q, K and V read separate inputs.
    - Logits get a token-conditioned relative-position bias for backward
      distances ``< rel_extent``, and an extra per-token, per-head sink logit
      that only absorbs probability mass.
    - Output: ``wo(o * sigmoid(gate_proj(query_input)))``.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Attention.Config):
        n_kv_heads: int
        head_dim: int
        wq: Linear.Config
        wk: Linear.Config
        wv: Linear.Config
        k_conv: DynamicShortConvolution.Config
        v_conv: DynamicShortConvolution.Config
        gate_proj: Linear.Config
        wo: Linear.Config
        sink_proj: Linear.Config
        rel_proj: Linear.Config
        """``D -> H * rel_dim``: per-token relative-position states."""
        rel_dim: int
        rel_extent: int
        qk_l2_clip: float
        rel_l2_clip: float
        log_scaling_alpha: float
        log_scaling_n_floor: int

        def __post_init__(self) -> None:
            Attention.Config.__post_init__(self)
            if not isinstance(self.inner_attention, FlexInnerAttention.Config):
                raise ValueError(
                    "InklingAttention needs the flex backend for its "
                    "relative-position bias and sinks."
                )
            if self.n_heads % self.n_kv_heads != 0:
                raise ValueError(
                    f"n_heads ({self.n_heads}) must be divisible by "
                    f"n_kv_heads ({self.n_kv_heads})"
                )

        def flops_per_token(self, seq_len: int) -> int:
            return quadratic_attention_flops_per_token(
                num_heads=self.n_heads,
                qk_head_dim=self.head_dim,
                v_head_dim=self.head_dim,
                seq_len=seq_len,
                sliding_window_size=None,
            )

    def __init__(self, config: Config):
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.rel_extent = config.rel_extent
        self.qk_l2_clip = config.qk_l2_clip
        self.rel_l2_clip = config.rel_l2_clip
        self.log_scaling_alpha = config.log_scaling_alpha
        self.log_scaling_n_floor = config.log_scaling_n_floor

        self.wq = config.wq.build()
        self.wk = config.wk.build()
        self.wv = config.wv.build()
        self.k_conv = config.k_conv.build()
        self.v_conv = config.v_conv.build()
        self.gate_proj = config.gate_proj.build()
        self.wo = config.wo.build()
        self.sink_proj = config.sink_proj.build()
        self.rel_proj = config.rel_proj.build()
        self.inner_attention = config.inner_attention.build()

        self.q_scale_HK = nn.Parameter(torch.empty(config.n_heads, config.head_dim))
        self.rel_scale_HR = nn.Parameter(torch.empty(config.n_heads, config.rel_dim))
        # Bank of bias-vs-distance profiles mixed by each token's relative states.
        self.rel_profiles_RE = nn.Parameter(
            torch.empty(config.rel_dim, config.rel_extent)
        )

    def _log_scale(self, positions_T: torch.Tensor) -> torch.Tensor:
        scale_T = 1.0 + self.log_scaling_alpha * torch.log(
            ((positions_T + 1).float() / self.log_scaling_n_floor).clamp(min=1.0)
        )
        return scale_T[:, None, None]

    def forward(
        self,
        q_input_TD: torch.Tensor,
        k_input_TD: torch.Tensor,
        v_input_TD: torch.Tensor,
        attention_metadata,
        positions_T: torch.Tensor,
    ) -> torch.Tensor:
        inputs = self.project(q_input_TD, k_input_TD, v_input_TD, positions_T)
        out_THK = self.attend(*inputs, attention_metadata)
        return self.output(out_THK, q_input_TD)

    def project(
        self,
        q_input_TD: torch.Tensor,
        k_input_TD: torch.Tensor,
        v_input_TD: torch.Tensor,
        positions_T: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Q, K, V, the relative-position bias table [H, T, E] and the sink
        logits [T, H]: everything before the attention kernel."""
        num_tokens = q_input_TD.shape[0]
        dtype = q_input_TD.dtype
        log_scale_T11 = self._log_scale(positions_T)

        q_THK = self.wq(q_input_TD).view(num_tokens, self.n_heads, self.head_dim)
        q_THK = _l2_clip(q_THK.float() * self.q_scale_HK.float(), self.qk_l2_clip)
        q_THK = (q_THK * log_scale_T11).to(dtype)

        k_TF = self.k_conv(self.wk(k_input_TD), k_input_TD, positions_T)
        k_TGK = k_TF.view(num_tokens, self.n_kv_heads, self.head_dim)
        k_TGK = _l2_clip(k_TGK.float(), self.qk_l2_clip).to(dtype)

        v_TF = self.v_conv(self.wv(v_input_TD), v_input_TD, positions_T)
        v_TGK = v_TF.view(num_tokens, self.n_kv_heads, self.head_dim)
        v_TGK = _unweighted_rms_norm(v_TGK).to(dtype)

        rel_THR = self.rel_proj(q_input_TD).view(num_tokens, self.n_heads, -1)
        rel_THR = _l2_clip(
            rel_THR.float() * self.rel_scale_HR.float(), self.rel_l2_clip
        )
        rel_THR = rel_THR * log_scale_T11
        # Transpose the R-wide factor, not the E-wide table, so neither the
        # forward nor the backward copies [T, H, E].
        rel_HTE = (rel_THR.transpose(0, 1) @ self.rel_profiles_RE.float()).to(dtype)

        sink_TH = self.sink_proj(q_input_TD).float()
        return q_THK, k_TGK, v_TGK, rel_HTE, sink_TH

    def attend(
        self,
        q_THK: torch.Tensor,
        k_TGK: torch.Tensor,
        v_TGK: torch.Tensor,
        rel_HTE: torch.Tensor,
        sink_TH: torch.Tensor,
        attention_metadata,
    ) -> torch.Tensor:
        """The flex attention kernel, with the bias and the sink."""
        rel_extent = self.rel_extent

        # The block mask keeps (q, kv) in one document with kv <= q, so the
        # packed-index difference is the in-document backward distance. Flex
        # also evaluates masked-out scores, so clamp the index at both ends.
        def rel_bias_score_mod(score, b, h, q_idx, kv_idx):
            distance = q_idx - kv_idx
            bias = rel_HTE[h, q_idx, distance.clamp(0, rel_extent - 1)]
            return score + torch.where(distance < rel_extent, bias, 0.0)

        def apply_sink(out_THK: torch.Tensor, lse_TH: torch.Tensor) -> torch.Tensor:
            # softmax over [scores, sink] without the sink column
            # == softmax(scores) * sigmoid(lse - sink).
            keep_TH = torch.sigmoid(lse_TH.float() - sink_TH)
            return (out_THK.float() * keep_TH.unsqueeze(-1)).to(out_THK.dtype)

        return self.inner_attention(
            q_THK,
            k_TGK,
            v_TGK,
            attention_metadata=attention_metadata,
            score_mod=rel_bias_score_mod,
            scale=self.head_dim**-0.5,
            enable_gqa=self.n_heads > self.n_kv_heads,
            out_transform=apply_sink,
        )

    def output(self, out_THK: torch.Tensor, q_input_TD: torch.Tensor) -> torch.Tensor:
        """Output gate and projection: everything after the attention kernel."""
        out_TF = out_THK.reshape(out_THK.shape[0], -1)
        gate_TF = torch.sigmoid(self.gate_proj(q_input_TD).float())
        return self.wo((out_TF.float() * gate_TF).to(q_input_TD.dtype))


class InklingBlock(TransformerBlock):
    """One layer: attention-residual inputs -> attention -> conv, then
    attention-residual input -> MoE -> conv.

    ``attention_norm`` is the query input norm and ``ffn_norm`` the MoE input
    norm; keys and values have their own input norms. Core layers carry four
    message gates (query, key, value, MoE inputs) used in passes 2+.
    """

    attention: InklingAttention

    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        attention: InklingAttention.Config
        feed_forward: MoE.Config
        k_norm: RMSNorm.Config
        v_norm: RMSNorm.Config
        attention_input: AttentionResidual.Config | None
        """Three queries (Q, K, V inputs). ``None`` for layer 0, which reads the
        embedding directly."""
        moe_input: AttentionResidual.Config
        post_attention_conv: ShortConvolution.Config
        post_moe_conv: ShortConvolution.Config
        is_block_boundary: bool
        """Push the layer input onto the block-state stack and restart the
        partial residual from this layer's attention output."""
        message_gates: MessageGate.Config | None = None
        """Core layers of a looped model only."""

    def __init__(self, config: Config):
        super().__init__()
        self.attention = config.attention.build()
        self.feed_forward = config.feed_forward.build()
        self.attention_norm = config.attention_norm.build()
        self.k_norm = config.k_norm.build()
        self.v_norm = config.v_norm.build()
        self.ffn_norm = config.ffn_norm.build()
        self.attention_input = (
            config.attention_input.build()
            if config.attention_input is not None
            else None
        )
        self.moe_input = config.moe_input.build()
        self.post_attention_conv = config.post_attention_conv.build()
        self.post_moe_conv = config.post_moe_conv.build()
        self.is_block_boundary = config.is_block_boundary
        if config.message_gates is not None:
            self.q_message_gate = config.message_gates.build()
            self.k_message_gate = config.message_gates.build()
            self.v_message_gate = config.message_gates.build()
            self.moe_message_gate = config.message_gates.build()

    def forward(
        self,
        h_TD: torch.Tensor,
        block_states: list[torch.Tensor],
        attention_metadata,
        positions_T: torch.Tensor,
        *,
        messages_TMD: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns the new partial state. At a block boundary the caller pushes
        ``h_TD`` onto its stack too (kept out of the return value so the layer
        returns one tensor for activation remat).

        The work before and after the attention kernel runs in two
        ``local_compile`` regions; the kernel itself (flex attention, compiled
        on its own) stays outside them."""
        q_in_TD, attention_inputs = self._before_attention(
            h_TD, block_states, positions_T, messages_TMD
        )
        out_THK = self.attention.attend(*attention_inputs, attention_metadata)
        return self._after_attention(
            out_THK,
            q_in_TD,
            h_TD,
            block_states,
            positions_T,
            messages_TMD,
            padding_mask,
            aux_loss_denominator,
        )

    # One graph per call signature: number of stacked block states, block
    # boundary or not, with or without messages, and grad mode (training vs
    # validation). Measured for 113M-A25M with training and validation: 16
    # graphs here, 36 in _after_attention.
    @local_compile("inkling_block", batch_invariant=False, recompile_limit=64)
    def _before_attention(
        self,
        h_TD: torch.Tensor,
        block_states: list[torch.Tensor],
        positions_T: torch.Tensor,
        messages_TMD: torch.Tensor | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """Residual mixes, message gates, norms, then the attention inputs.
        Returns the normed Q input (the output gate reads it) and
        ``InklingAttention.project``'s outputs."""
        dtype = h_TD.dtype
        if self.attention_input is None:
            q_in_TD = k_in_TD = v_in_TD = h_TD
        else:
            q_in_TD, k_in_TD, v_in_TD = self.attention_input(
                [*block_states, h_TD]
            ).unbind(-2)

        if messages_TMD is not None:
            q_msg_TD, k_msg_TD, v_msg_TD, _ = messages_TMD.unbind(-2)
            q_in_TD = self.q_message_gate(q_in_TD, q_msg_TD)
            k_in_TD = self.k_message_gate(k_in_TD, k_msg_TD)
            v_in_TD = self.v_message_gate(v_in_TD, v_msg_TD)

        q_in_TD = self.attention_norm(q_in_TD).to(dtype)
        attention_inputs = self.attention.project(
            q_in_TD,
            self.k_norm(k_in_TD).to(dtype),
            self.v_norm(v_in_TD).to(dtype),
            positions_T,
        )
        return q_in_TD, attention_inputs

    @local_compile("inkling_block", batch_invariant=False, recompile_limit=64)
    def _after_attention(
        self,
        out_THK: torch.Tensor,
        q_in_TD: torch.Tensor,
        h_TD: torch.Tensor,
        block_states: list[torch.Tensor],
        positions_T: torch.Tensor,
        messages_TMD: torch.Tensor | None,
        padding_mask: torch.Tensor | None,
        aux_loss_denominator: torch.Tensor | None,
    ) -> torch.Tensor:
        """Output gate, residual, MoE mix, message gate, MoE."""
        dtype = h_TD.dtype
        attn_TD = self.attention.output(out_THK, q_in_TD)
        attn_TD = self.post_attention_conv(attn_TD, positions_T).float()

        if self.is_block_boundary:
            block_states = [*block_states, h_TD]
            partial_TD = attn_TD
        else:
            partial_TD = h_TD.float() + attn_TD

        moe_in_TD = self.moe_input([*block_states, partial_TD]).squeeze(-2)
        if messages_TMD is not None:
            moe_in_TD = self.moe_message_gate(moe_in_TD, messages_TMD[:, 3])
        moe_TD = self.feed_forward(
            self.ffn_norm(moe_in_TD).to(dtype),
            padding_mask_T=padding_mask,
            aux_loss_denominator=aux_loss_denominator,
        )
        moe_TD = self.post_moe_conv(moe_TD, positions_T)
        return (partial_TD + moe_TD.float()).to(dtype)


class InklingLoopModel(Decoder):
    """Prelude -> core (run ``num_passes`` times) -> coda, with block attention
    residuals instead of a plain residual stream.

    ``loop=None`` is the non-looped baseline: every layer runs once and there
    are no message gates or message queries. ``loop.message_input=None`` is a
    plain loop without message gates (see ``LoopConfig``).
    """

    # Pipeline stages would split the prelude/core/coda structure.
    supports_pipeline_parallel = False

    layers: ModuleDict[InklingBlock]

    @dataclass(kw_only=True, slots=True)
    class LoopConfig:
        core_start: int
        core_end: int
        """Exclusive."""
        num_passes: int
        message_input: AttentionResidual.Config | None
        """Inkling loop: every pass restarts from the prelude output and reads
        messages from the previous pass through the core layers' message gates.
        ``num_queries = 4 * num_core_layers``: per core layer, one query per
        message (Q, K, V, MoE).

        ``None``: plain loop without messages or message gates. Pass ``p + 1``
        starts from pass ``p``'s output (``h = core(h)``) on the prelude's
        block-state stack."""
        parallel_combine: AttentionResidual.Config | None = None
        """Depth-vs-width ablation (plain loop only); ``None``: the core's
        attention-residual blocks run one after the other. Set: they run side
        by side, every block from the pass input on the same stack. Each
        block's output is pushed onto the stack, and the pass output is this
        learned mix (one query) of the block outputs. Same weights and FLOPs
        as sequential (plus one query), but each pass is one block deep."""

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        embed_norm: RMSNorm.Config
        final_input: AttentionResidual.Config
        loop: "InklingLoopModel.LoopConfig | None"

        def __post_init__(self) -> None:
            Decoder.Config.__post_init__(self)
            if self.loop is None:
                if any(layer.message_gates is not None for layer in self.layers):
                    raise ValueError("Message gates need a loop config.")
                return
            loop = self.loop
            if not 0 < loop.core_start < loop.core_end < len(self.layers):
                raise ValueError(
                    "Need a non-empty prelude, core and coda, got core "
                    f"[{loop.core_start}, {loop.core_end}) of {len(self.layers)} layers."
                )
            if loop.num_passes < 2:
                raise ValueError("A looped model needs num_passes >= 2.")
            if not self.layers[loop.core_start].is_block_boundary:
                raise ValueError("The core must start at a block boundary.")
            if loop.parallel_combine is not None:
                if loop.message_input is not None:
                    raise ValueError("parallel_combine needs the plain loop.")
                if loop.parallel_combine.num_queries != 1:
                    raise ValueError("parallel_combine needs one query.")
                core_layers = self.layers[loop.core_start : loop.core_end]
                if sum(layer.is_block_boundary for layer in core_layers) < 2:
                    raise ValueError("parallel_combine needs >= 2 core blocks.")
                if not self.layers[loop.core_end].is_block_boundary:
                    raise ValueError(
                        "parallel_combine: the core must end at a block boundary."
                    )
            has_messages = loop.message_input is not None
            num_core = loop.core_end - loop.core_start
            if has_messages and loop.message_input.num_queries != 4 * num_core:
                raise ValueError("message_input needs 4 queries per core layer.")
            for i, layer in enumerate(self.layers):
                is_core = loop.core_start <= i < loop.core_end
                if (is_core and has_messages) != (layer.message_gates is not None):
                    raise ValueError(
                        "With message_input, exactly the core layers have "
                        "message gates; without it, no layer has them."
                    )

        def build_flops_estimator(
            self,
            model: Module,
            *,
            seq_len: int,
            excluded_submodules: tuple[Module | None, ...] = (),
        ) -> FlopsEstimator:
            """Count every layer run: core layers once per pass, message gates
            in passes 2+."""
            assert isinstance(model, InklingLoopModel)
            flops = active_parameter_flops_per_token(
                model, excluded_submodules=excluded_submodules
            )
            flops += sum(
                attention.flops_per_token(seq_len)
                for _, attention, _, _ in self.traverse(Attention.Config)
            )
            if self.loop is not None:
                loop = self.loop
                extra_passes = loop.num_passes - 1
                for i in range(loop.core_start, loop.core_end):
                    layer = model.layers[str(i)]
                    gates = ()
                    if loop.message_input is not None:
                        gates = (
                            layer.q_message_gate,
                            layer.k_message_gate,
                            layer.v_message_gate,
                            layer.moe_message_gate,
                        )
                    layer_flops = active_parameter_flops_per_token(
                        layer, excluded_submodules=(*excluded_submodules, *gates)
                    )
                    layer_flops += self.layers[i].attention.flops_per_token(seq_len)
                    gate_flops = sum(
                        active_parameter_flops_per_token(gate) for gate in gates
                    )
                    # Gates are counted once above but run in passes 2..P.
                    flops += (
                        extra_passes * layer_flops + (extra_passes - 1) * gate_flops
                    )
            return lambda input_dict: flops * input_dict["input"].numel()

    def __init__(self, config: Config):
        super().__init__(config)
        self.embed_norm = config.embed_norm.build()
        self.final_input = config.final_input.build()
        self.message_input = (
            config.loop.message_input.build()
            if config.loop is not None and config.loop.message_input is not None
            else None
        )
        self.parallel_combine = (
            config.loop.parallel_combine.build()
            if config.loop is not None and config.loop.parallel_combine is not None
            else None
        )

    @classmethod
    def _register_optimizer_hooks(
        cls, optimizers, model_parts, parallelism_context
    ) -> None:
        from torchtitan.models.common.moe import register_moe_load_balancing_hook

        register_moe_load_balancing_hook(optimizers, model_parts, parallelism_context)

    def _run_layers(
        self,
        layer_ids: range,
        h_TD: torch.Tensor,
        block_states: list[torch.Tensor],
        attention_metadata,
        positions_T: torch.Tensor,
        *,
        previous_pass: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run ``layer_ids`` in order. ``previous_pass`` = (block states pushed
        by the previous core pass after its first, final hidden state)."""
        all_messages = None
        if previous_pass is not None:
            assert self.message_input is not None
            states, final_TD = previous_pass
            # [T, 4 * num_core_layers, D] -> one [T, 4, D] chunk per core layer.
            all_messages = self.message_input([*states, final_TD]).chunk(
                len(layer_ids), dim=-2
            )
        for idx_in_group, i in enumerate(layer_ids):
            layer = self.layers[str(i)]
            messages_TMD = None if all_messages is None else all_messages[idx_in_group]
            new_h_TD = layer(
                h_TD,
                block_states,
                attention_metadata,
                positions_T,
                messages_TMD=messages_TMD,
                **kwargs,
            )
            if layer.is_block_boundary:
                block_states = [*block_states, h_TD]
            h_TD = new_h_TD
        return h_TD, block_states

    def _run_parallel_core(
        self,
        layer_ids: range,
        h_TD: torch.Tensor,
        block_states: list[torch.Tensor],
        attention_metadata,
        positions_T: torch.Tensor,
        **kwargs,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """``LoopConfig.parallel_combine``: each attention-residual block of
        ``layer_ids`` runs on its own from ``h_TD`` and ``block_states``. Returns
        the learned mix of the block outputs, and the stack the blocks share
        (``block_states`` plus ``h_TD``, pushed at the block start) with every
        block output pushed on it.

            sequential:  h -> block 1 -> block 2 -> out
            parallel:    h -> block 1 -> b1 -+
                         h -> block 2 -> b2 -+-> mix(b1, b2) -> out
                         stack after: [..., h, b1, b2]
        """
        blocks, start = [], layer_ids.start
        for i in layer_ids[1:]:
            if self.layers[str(i)].is_block_boundary:
                blocks.append(range(start, i))
                start = i
        blocks.append(range(start, layer_ids.stop))
        assert self.parallel_combine is not None
        outputs = []
        for block in blocks:
            block_out_TD, shared_states = self._run_layers(
                block, h_TD, block_states, attention_metadata, positions_T, **kwargs
            )
            outputs.append(block_out_TD)
        out_TD = self.parallel_combine(outputs).squeeze(-2).to(h_TD.dtype)
        return out_TD, [*shared_states, *outputs]

    def forward_embeddings(
        self,
        h: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_metadata: AttentionMetadataMap | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
    ):
        if positions is None or attention_metadata is None:
            raise ValueError("InklingLoopModel needs positions and attention metadata.")
        with spmd.no_typecheck():
            aux_loss_denominator = (
                None if aux_loss_denominators is None else aux_loss_denominators[0]
            )
        layer0 = self.layers["0"]
        metadata = attention_metadata[type(layer0.attention.inner_attention)]
        kwargs = dict(
            padding_mask=padding_mask, aux_loss_denominator=aux_loss_denominator
        )

        h_TD = self.embed_norm(h)
        block_states: list[torch.Tensor] = []
        num_layers = len(self.layers)
        loop = self.config.loop
        if loop is None:
            h_TD, block_states = self._run_layers(
                range(num_layers), h_TD, block_states, metadata, positions, **kwargs
            )
        else:
            core = range(loop.core_start, loop.core_end)
            h_TD, block_states = self._run_layers(
                range(loop.core_start),
                h_TD,
                block_states,
                metadata,
                positions,
                **kwargs,
            )
            prelude_h_TD, prelude_states = h_TD, block_states
            num_prelude_states = len(prelude_states)
            run_core = (
                self._run_layers
                if loop.parallel_combine is None
                else self._run_parallel_core
            )
            h_TD, block_states = run_core(
                core, h_TD, block_states, metadata, positions, **kwargs
            )
            for _ in range(1, loop.num_passes):
                if self.message_input is None:
                    # Plain loop: continue from the previous pass's output.
                    h_TD, block_states = run_core(
                        core, h_TD, prelude_states, metadata, positions, **kwargs
                    )
                    continue
                # Skip the first state pushed in the core: it is the prelude output.
                previous_pass = (block_states[num_prelude_states + 1 :], h_TD)
                h_TD, block_states = self._run_layers(
                    core,
                    prelude_h_TD,
                    prelude_states,
                    metadata,
                    positions,
                    previous_pass=previous_pass,
                    **kwargs,
                )
            h_TD, block_states = self._run_layers(
                range(loop.core_end, num_layers),
                h_TD,
                block_states,
                metadata,
                positions,
                **kwargs,
            )

        h_TD = self.final_input([*block_states, h_TD]).squeeze(-2).to(h.dtype)
        h_TD = self._pre_lm_head_norm_and_gather(h_TD)
        if self._skip_lm_head:
            return h_TD
        return self.lm_head(h_TD)
