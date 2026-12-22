# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Trainer with per-layer diagnostics, logged on the trainer's log steps.

    grad_norm/<group>      gradient L2 norm before clipping
    param_norm/<group>     parameter L2 norm (before the optimizer step)
    act_rms/<site>         RMS of activations, averaged over the training
                           forwards since the previous log and over the
                           data-parallel ranks
    moe_max_load/layers.N  tokens of the busiest expert / mean tokens per
                           expert (1 = balanced), over the step
    loss_metrics/ppl       exp(training loss), on every log step
    validation_metrics/ppl exp(validation loss)

Groups: ``layers.N`` (the whole layer) and ``layers.N/<part>`` with part one
of attention, router, experts, message_gates, residual_mix, norms_convs; and
the top-level parameters (embedding, lm_head, message_input, final_input,
norms). Activation sites: ``embedding`` (after its norm), ``layers.N`` (layer
output; core layers once per pass: ``layers.N/pass1`` ...) and
``final_hidden`` (after the final norm, the LM head's input).
"""

import math
import re
from collections import defaultdict
from dataclasses import dataclass

import torch
import torch_remat as remat
from torch.distributed.tensor import DTensor

from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.trainer import Trainer
from torchtitan.training_engine import TrainingEngine

_PART_PATTERNS = (
    ("router", r"feed_forward\.router\."),
    ("experts", r"feed_forward\."),
    ("attention", r"attention\."),
    ("message_gates", r"[a-z]+_message_gate\."),
    ("residual_mix", r"(attention_input|moe_input)\."),
    (
        "norms_convs",
        r"(attention_norm|k_norm|v_norm|ffn_norm|post_attention_conv"
        r"|post_moe_conv)\.",
    ),
)


def _groups(fqn: str) -> list[str]:
    """The groups a parameter belongs to."""
    match = re.match(r"layers\.(\d+)\.(.*)", fqn)
    if match is None:
        return [fqn.split(".")[0]]
    layer, rest = f"layers.{match.group(1)}", match.group(2)
    for part, pattern in _PART_PATTERNS:
        if re.match(pattern, rest):
            return [layer, f"{layer}/{part}"]
    raise ValueError(f"no diagnostics group for {fqn}")


def _full(x: torch.Tensor) -> torch.Tensor:
    return x.full_tensor() if isinstance(x, DTensor) else x


def _squared_norms(tensors_by_group: dict[str, list[torch.Tensor]]) -> dict:
    """Squared L2 norm of each group's tensors (one global value per group)."""
    out = {}
    for group, tensors in tensors_by_group.items():
        total = None
        for t in tensors:
            sq = torch.linalg.vector_norm(t, dtype=torch.float32) ** 2
            total = sq if total is None else total + sq
        out[group] = _full(total)
    return out


class InklingLoopEngine(TrainingEngine):
    """Records gradient and parameter norms and expert loads before the
    optimizer step (gradient clipping happens inside it) when asked."""

    record_diagnostics: bool = False
    diagnostics: dict[str, float] = {}

    def optim_step(self) -> torch.Tensor:
        if self.record_diagnostics:
            self.diagnostics = self._norms_and_loads()
        return super().optim_step()

    @torch.no_grad()
    def _norms_and_loads(self) -> dict[str, float]:
        grads, params = defaultdict(list), defaultdict(list)
        for model in self.model_parts:
            for fqn, p in model.named_parameters():
                for group in _groups(fqn):
                    params[group].append(p)
                    if p.grad is not None:
                        grads[group].append(p.grad)
        metrics = {}
        for prefix, by_group in (("grad_norm", grads), ("param_norm", params)):
            for group, sq in _squared_norms(by_group).items():
                metrics[f"{prefix}/{group}"] = sq.sqrt()

        # Expert loads: the MoE balancing hook sums and resets these counts in
        # the optimizer step; read them first and sum them over the ranks.
        names, counts = [], []
        for model in self.model_parts:
            for name, module in model.layers.items():
                router = getattr(module.feed_forward, "router", None)
                if router is not None:
                    names.append(f"moe_max_load/layers.{name}")
                    counts.append(router.tokens_per_expert_E.float())
        if counts:
            counts_LE = torch.stack(counts)
            loss_mesh = self.parallelism_context.get_optional_mesh("loss")
            if loss_mesh is not None:
                torch.distributed.all_reduce(counts_LE, group=loss_mesh.get_group())
            max_load_L = counts_LE.max(dim=1).values / counts_LE.mean(dim=1)
            metrics.update(zip(names, max_load_L.unbind()))
        # One device-to-host copy for all of them.
        keys = list(metrics)
        values = torch.stack([metrics[k] for k in keys]).tolist()
        return dict(zip(keys, values))


class _ActivationRecorder:
    """Forward hooks that add each site's activation RMS into a fixed device
    buffer with in-place ops, so a captured CUDA graph replays them too.
    Training forwards only (not validation, not activation recompute)."""

    def __init__(self, model: torch.nn.Module, device: torch.device) -> None:
        loop = model.config.loop
        core = set() if loop is None else set(range(loop.core_start, loop.core_end))
        num_passes = 1 if loop is None else loop.num_passes
        sites = ["embedding"]
        for name in model.layers:
            if int(name) in core:
                sites += [f"layers.{name}/pass{p + 1}" for p in range(num_passes)]
            else:
                sites.append(f"layers.{name}")
        sites.append("final_hidden")
        self._sites = sites
        self._index = {site: i for i, site in enumerate(sites)}
        self._sums_S = torch.zeros(len(sites), device=device)
        self._counts_S = torch.zeros(len(sites), device=device)
        self._core = {str(i) for i in core}
        self._calls: dict[str, int] = defaultdict(int)
        model.register_forward_pre_hook(lambda module, args: self._calls.clear())
        model.embed_norm.register_forward_hook(self._hook("embedding"))
        model.norm.register_forward_hook(self._hook("final_hidden"))
        for name, layer in model.layers.items():
            layer.register_forward_hook(self._hook(f"layers.{name}"))

    def _hook(self, site: str):
        def hook(module, args, output) -> None:
            if not module.training or remat.is_recomputing():
                return
            self._calls[site] += 1
            name = site
            if site.removeprefix("layers.") in self._core:
                name = f"{site}/pass{self._calls[site]}"
            i = self._index[name]
            with torch.no_grad():
                self._sums_S[i] += output.float().pow(2).mean().sqrt()
                self._counts_S[i] += 1

        return hook

    def collect(self, loss_mesh) -> dict[str, float]:
        """Mean RMS per site over the forwards since the last call and over
        the ranks; resets the buffers."""
        means_S = self._sums_S / self._counts_S.clamp_min(1)
        if loss_mesh is not None:
            torch.distributed.all_reduce(means_S, group=loss_mesh.get_group())
            means_S /= loss_mesh.size()
        self._sums_S.zero_()
        self._counts_S.zero_()
        return {f"act_rms/{k}": v for k, v in zip(self._sites, means_S.tolist())}


def _ppl(loss: float) -> float:
    # math.exp overflows above ~709 (a diverged run); log inf instead of crashing.
    return math.exp(loss) if loss < 700 else math.inf


class InklingLoopMetricsProcessor(MetricsProcessor):
    """MetricsProcessor that also logs perplexity, exp(loss), for training and
    validation."""

    @dataclass(kw_only=True, slots=True)
    class Config(MetricsProcessor.Config):
        pass

    def log(
        self,
        step,
        global_avg_loss,
        global_max_loss,
        grad_norm,
        extra_metrics=None,
        *,
        num_flops,
    ):
        extra_metrics = {
            "loss_metrics/ppl": _ppl(global_avg_loss),
            **(extra_metrics or {}),
        }
        super().log(
            step,
            global_avg_loss,
            global_max_loss,
            grad_norm,
            extra_metrics,
            num_flops=num_flops,
        )

    def log_validation(self, loss, step, extra_metrics=None):
        extra_metrics = {"validation_metrics/ppl": _ppl(loss), **(extra_metrics or {})}
        super().log_validation(loss, step, extra_metrics)


class InklingLoopTrainer(Trainer):
    """Trainer that also logs the per-layer diagnostics of the module docstring."""

    engine_cls = InklingLoopEngine

    @dataclass(kw_only=True, slots=True)
    class Config(Trainer.Config):
        pass

    def __init__(self, config: Config):
        super().__init__(config)
        (model,) = self.engine.model_parts  # no pipeline parallelism
        self._activations = _ActivationRecorder(model, self.engine.device)

    def train_step(self, data_iterator):
        engine = self.engine
        step = engine.num_completed_steps + 1
        record = self.metrics_processor.should_log(step)
        engine.record_diagnostics = record
        super().train_step(data_iterator)
        if not record:
            return
        metrics = {
            **engine.diagnostics,
            **self._activations.collect(
                engine.parallelism_context.get_optional_mesh("loss")
            ),
        }
        for metric_logger in self.metrics_processor.loggers:
            metric_logger.log(metrics, engine.num_completed_steps)
