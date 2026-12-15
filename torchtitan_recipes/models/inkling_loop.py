# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Inkling-loop recipes (torchtitan/experiments/inkling_loop).

``inkling_loop_pretrain``: pretraining on a tokenized Interplay store (see
prepare_data.py). Its settings come from a JSON file of ``PretrainSpec``
fields named by the ``INKLING_PRETRAIN_SPEC`` environment variable, which the
launch file writes once per run; a field left out keeps its default (the
Interplay paper's pretraining recipe).

    INKLING_PRETRAIN_SPEC=/path/run.json NGPU=8 \\
        MODULE=torchtitan_recipes.models.inkling_loop CONFIG=inkling_loop_pretrain \\
        ./run_train.sh --output-dir /mnt/erl/runs/inkling_loop/<run>

Smoke recipes (the Qwen3 test tokenizer and c4_test, 10 steps):

    NGPU=1 MODULE=torchtitan_recipes.models.inkling_loop CONFIG=inkling_loop_s \\
        ./run_train.sh
"""

import json
import os
import re
from dataclasses import dataclass
from typing import Literal

import torch
from torch.distributed.tensor import Shard

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data import (
    ConcatThenSplitPackingConfig,
    FirstFitPackingConfig,
    GrainDataLoader,
    SingleDatasetConfig,
)
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import (
    AdamW,
    DistMuon,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.components.validator import Validator
from torchtitan.config import DebugConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.distributed.flex_shard import BucketConfig, ComputeLayout, Owned
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.experiments.inkling_loop import build_model_config
from torchtitan.experiments.inkling_loop.data import (
    read_manifest,
    TokenizedDocumentSource,
)
from torchtitan.experiments.inkling_loop.trainer import InklingLoopTrainer
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.observability.metrics import (
    MetricsProcessor,
    TensorBoardLogger,
    WandBLogger,
)
from torchtitan.trainer import Trainer

from torchtitan_recipes.tests.models.qwen3 import qwen3_moe_debug

# The Qwen3 test tokenizer in tests/assets/tokenizer.
_TEST_TOKENIZER_VOCAB_SIZE = 2048
_SEQ_LEN = 2048


def _smoke_recipe(flavor: str) -> Trainer.Config:
    parallelism = ParallelismConfig()
    config = qwen3_moe_debug(
        seq_len=_SEQ_LEN, parallelism=parallelism, attn_backend="flex"
    )
    config.model = build_model_config(
        flavor, parallelism=parallelism, vocab_size=_TEST_TOKENIZER_VOCAB_SIZE
    )
    # The model code declares no remat.recompute_needs_tensor markers, which
    # the default (save linear outputs) policy needs; recompute each layer.
    config.activation_remat = FullActivationRematConfig()
    return config


def inkling_loop_debug() -> Trainer.Config:
    return _smoke_recipe("debugmodel")


def inkling_loop_debug_baseline() -> Trainer.Config:
    return _smoke_recipe("debugmodel-baseline")


def inkling_loop_s() -> Trainer.Config:
    """S looped: ~113M total, ~25M active."""
    return _smoke_recipe("113M-A25M")


def inkling_loop_s_plainloop() -> Trainer.Config:
    """S plain loop (no message gates): ~111M total, ~22M active."""
    return _smoke_recipe("111M-A22M-plainloop")


def inkling_loop_s_baseline() -> Trainer.Config:
    """S baseline (no loop): ~111M total, ~22M active."""
    return _smoke_recipe("111M-A22M-baseline")


@dataclass(frozen=True, kw_only=True)
class PretrainSpec:
    """Settings of one pretraining run. Defaults: the Interplay paper's recipe
    (pt-diff2_10-tok10B-lr1e-4-bs512k-schedcos-minlr3e-5)."""

    flavor: str
    """A flavor of torchtitan/experiments/inkling_loop/flavors.py."""
    train_data: str
    """Store written by prepare_data.py; its tokenizer is the run's tokenizer."""
    num_train_tokens: int
    """Token slots trained on (padding included); steps = this / tokens_per_step."""
    val_data: str | None = None
    """Store for the validation loss; None: no validation."""

    # Batch
    tokens_per_step: int = 524_288
    """Global batch in token slots (paper: 256 x 2048 = 512k)."""
    tokens_per_microbatch_per_gpu: int = 16_384
    """Token slots per GPU per forward; gradient accumulation makes up the rest."""
    packing: Literal["first_fit", "concat_split"] = "first_fit"
    """first_fit: whole documents per row, padded. concat_split: documents
    concatenated and cut at row ends, no padding (what the paper's loader does)."""

    # Optimizer
    optimizer: Literal["adamw", "muon"] = "adamw"
    """muon: Muon for the hidden-layer matrices (attention and gate projections,
    router, experts), AdamW for the rest (embedding, LM head, norms, ...)."""
    lr: float = 1e-4
    """Peak LR. With muon it is Muon's LR; its updates are scaled to AdamW's RMS
    (Moonlight), so the same LR suits both."""
    muon_adamw_lr: float | None = None
    """muon only: LR of the AdamW parameters; None: lr."""
    weight_decay: float = 0.1
    """Not applied to norms, scales, residual-mix queries, convolution taps
    and the relative position profiles."""
    adamw_betas: tuple[float, float] = (0.9, 0.999)
    adamw_eps: float = 1e-8
    muon_momentum: float = 0.95
    muon_nesterov: bool = True
    muon_ns_steps: int = 5
    max_grad_norm: float = 1.0
    """Must be > 0 (torchtitan's clipping with 0 zeroes the gradients)."""

    # LR schedule
    warmup_fraction: float = 0.05
    decay_type: Literal["cosine", "linear", "sqrt"] = "cosine"
    decay_fraction: float | None = None
    """None: decay right after warmup. 0.2: hold the peak, decay over the last
    20% of steps (warmup-stable-decay)."""
    min_lr_ratio: float = 0.3
    """Final LR / peak LR (paper: 3e-5 / 1e-4)."""

    # Run
    seed: int = 0
    activation_recompute: bool = True
    """Recompute each layer in the backward: less memory, ~1/3 more compute."""
    log_every_steps: int = 10
    val_every_steps: int = 500
    val_steps: int = 20
    """Validation microbatches per GPU each time (the launch file sizes it)."""
    checkpoint_every_steps: int | None = 1000
    """None: no checkpoints."""
    keep_latest_checkpoints: int = 2
    wandb: bool = True
    """Project, run name and group come from WANDB_* environment variables."""

    def __post_init__(self) -> None:
        if self.tokens_per_step % self.tokens_per_microbatch_per_gpu:
            raise ValueError(
                "tokens_per_step must be a multiple of tokens_per_microbatch_per_gpu"
            )
        if self.optimizer == "adamw" and self.muon_adamw_lr is not None:
            raise ValueError("muon_adamw_lr is only used with optimizer='muon'")
        if self.num_train_tokens < self.tokens_per_step:
            raise ValueError("num_train_tokens is less than one step")
        if self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be > 0")


# Parameters with no weight decay: norm weights, per-head scales, the
# residual-mix queries, convolution taps and the relative position profiles.
_NO_WEIGHT_DECAY = (
    r".*(norm\.weight|_scale_[A-Z]+|query_ND|weight_CD|static_weight_CF"
    r"|rel_profiles_RE)$"
)
# Muon parameters: the matrices of the hidden layers.
_MUON = (
    r"layers\.\d+\.("
    r"attention\.(wq|wk|wv|wo|gate_proj|sink_proj|rel_proj"
    r"|[kv]_conv\.weight_proj)\.weight"
    r"|feed_forward\.(router\.gate|routed_experts\.w13|routed_experts\.w2)\.weight"
    r"|[a-z]+_message_gate\.(down_proj|forget_proj|message_proj)\.weight"
    r")$"
)


def _muon(spec: PretrainSpec, model_config) -> DistMuon.Config:
    """DistMuon over the FSDP (dp_shard) storage of the Muon parameters."""
    with torch.device("meta"):
        model = model_config.build()
    fqns_by_layer: dict[str, list[str]] = {}
    for fqn, _ in model.named_parameters():
        if re.fullmatch(_MUON, fqn):
            fqns_by_layer.setdefault(fqn.split(".")[1], []).append(fqn)
    # Newton-Schulz on whole matrices, each one on one rank; the stacked
    # experts [E, ...] are split by expert over the ranks instead.
    owned = ComputeLayout(
        shardings_by_mesh_axis={MeshAxisName.DP_SHARD.value: Owned()},
        compute_dtype=torch.bfloat16,
    )
    per_expert = ComputeLayout(
        shardings_by_mesh_axis={MeshAxisName.DP_SHARD.value: Shard(0)},
        compute_dtype=torch.bfloat16,
    )
    compute_sharding_by_fqn = {
        fqn: per_expert if ".routed_experts." in fqn else owned
        for fqns in fqns_by_layer.values()
        for fqn in fqns
    }
    return DistMuon.Config(
        pattern=_MUON,
        # One communication bucket per layer.
        bucket_configs=tuple(
            BucketConfig(name=f"layers.{layer}", patterns=tuple(fqns))
            for layer, fqns in fqns_by_layer.items()
        ),
        compute_sharding_by_fqn=compute_sharding_by_fqn,
        lr=spec.lr,
        weight_decay=spec.weight_decay,
        momentum=spec.muon_momentum,
        nesterov=spec.muon_nesterov,
        ns_steps=spec.muon_ns_steps,
        adjust_lr_fn="match_rms_adamw",
        ns_device="accelerator",
    )


def _dataset(spec: PretrainSpec, path: str):
    dataset = SingleDatasetConfig(source=TokenizedDocumentSource.Config(path=path))
    if spec.packing == "first_fit":
        return FirstFitPackingConfig(dataset=dataset)
    return ConcatThenSplitPackingConfig(dataset=dataset)


def inkling_loop_pretrain() -> InklingLoopTrainer.Config:
    with open(os.environ["INKLING_PRETRAIN_SPEC"]) as f:
        spec = PretrainSpec(**json.load(f))

    train_manifest = read_manifest(spec.train_data)
    if spec.num_train_tokens > train_manifest["num_tokens"]:
        raise ValueError(
            f"num_train_tokens {spec.num_train_tokens} exceeds the "
            f"{train_manifest['num_tokens']} tokens of {spec.train_data}"
        )
    if spec.val_data is not None:
        val_manifest = read_manifest(spec.val_data)
        if (
            val_manifest["tokenizer_json_sha256"]
            != train_manifest["tokenizer_json_sha256"]
        ):
            raise ValueError("train_data and val_data use different tokenizers")

    parallelism = ParallelismConfig()
    model_config = build_model_config(spec.flavor, parallelism=parallelism)
    steps = spec.num_train_tokens // spec.tokens_per_step

    adamw_lr = spec.lr if spec.muon_adamw_lr is None else spec.muon_adamw_lr
    # JSON gives the betas as a list.
    adamw = dict(lr=adamw_lr, betas=tuple(spec.adamw_betas), eps=spec.adamw_eps)
    # Patterns are tried in order; the first match wins.
    optimizers = [
        AdamW.Config(pattern=_NO_WEIGHT_DECAY, weight_decay=0.0, **adamw),
        AdamW.Config(pattern=r".*", weight_decay=spec.weight_decay, **adamw),
    ]
    if spec.optimizer == "muon":
        optimizers.insert(0, _muon(spec, model_config))

    loggers = [TensorBoardLogger.Config()]
    if spec.wandb:
        loggers.append(WandBLogger.Config())

    return InklingLoopTrainer.Config(
        model=model_config,
        hf_assets_path=train_manifest["tokenizer_dir"],
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model_config),
            ),
        ),
        metrics=MetricsProcessor.Config(log_freq=spec.log_every_steps, loggers=loggers),
        dataloader=GrainDataLoader.Config(
            dataset=_dataset(spec, spec.train_data), seed=spec.seed
        ),
        validator=(
            None
            if spec.val_data is None
            else Validator.Config(
                freq=spec.val_every_steps,
                steps=spec.val_steps,
                dataloader=GrainDataLoader.Config(
                    dataset=_dataset(spec, spec.val_data), shuffle=False
                ),
            )
        ),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(optimizers=optimizers),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=round(spec.warmup_fraction * steps),
                decay_ratio=spec.decay_fraction,
                decay_type=spec.decay_type,
                min_lr_factor=spec.min_lr_ratio,
            ),
            max_norm=spec.max_grad_norm,
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=spec.tokens_per_microbatch_per_gpu,
            num_tokens_per_train_step=spec.tokens_per_step,
            steps=steps,
        ),
        parallelism=parallelism,
        checkpointer=(
            None
            if spec.checkpoint_every_steps is None
            else CheckpointManager.Config(
                interval=spec.checkpoint_every_steps,
                keep_latest_k=spec.keep_latest_checkpoints,
            )
        ),
        activation_remat=(
            FullActivationRematConfig() if spec.activation_recompute else None
        ),
        debug=DebugConfig(seed=spec.seed),
    )
