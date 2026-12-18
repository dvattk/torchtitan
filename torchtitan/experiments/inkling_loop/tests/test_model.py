# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""GPU tests for the Inkling-loop model.

- The flex attention path (relative-position bias via score_mod, sink via the
  log-sum-exp) matches a dense eager reference written like Inkling's
  ``eager_attention_forward``, forward and backward. This guards the two
  places where a flex detail (LSE base, captured-tensor gradients) would
  silently change numerics.
- Looped and baseline debug models train end to end and every parameter gets
  a gradient (catches unused message gates / queries).
"""

import unittest

import torch
import torch.nn.functional as F

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.experiments.inkling_loop import build_model_config

_DEVICE = "cuda"


def _packed_positions(doc_lengths: list[int]) -> torch.Tensor:
    return torch.cat([torch.arange(n) for n in doc_lengths]).to(_DEVICE)


def _build(flavor: str, size_overrides: dict | None = None):
    config = build_model_config(
        flavor, parallelism=ParallelismConfig(), size_overrides=size_overrides
    )
    with torch.device(_DEVICE):
        model = config.build()
    model.init_states(buffer_device=torch.device(_DEVICE))
    return config, model


def _reference_attention(attn, q_in, k_in, v_in, positions):
    """Dense version of InklingAttention.forward, mask built from positions."""
    num_tokens = q_in.shape[0]
    doc_id = torch.cumsum((positions == 0).long(), 0)
    idx = torch.arange(num_tokens, device=_DEVICE)
    allowed = (doc_id[:, None] == doc_id[None, :]) & (idx[None, :] <= idx[:, None])
    distance = idx[:, None] - idx[None, :]

    log_scale = attn._log_scale(positions)
    q = attn.wq(q_in).view(num_tokens, attn.n_heads, attn.head_dim).float()
    q = q * attn.q_scale_HK
    q = q * (attn.qk_l2_clip / (q.norm(dim=-1, keepdim=True) + 1e-6)).clamp(max=1)
    q = q * log_scale
    k = attn.k_conv(attn.wk(k_in), k_in, positions).view(
        num_tokens, attn.n_kv_heads, -1
    )
    k = k * (attn.qk_l2_clip / (k.norm(dim=-1, keepdim=True) + 1e-6)).clamp(max=1)
    v = attn.v_conv(attn.wv(v_in), v_in, positions).view(
        num_tokens, attn.n_kv_heads, -1
    )
    v = v * torch.rsqrt(v.square().mean(-1, keepdim=True) + 1e-6)
    rep = attn.n_heads // attn.n_kv_heads
    k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)

    rel = attn.rel_proj(q_in).view(num_tokens, attn.n_heads, -1) * attn.rel_scale_HR
    rel = rel * (attn.rel_l2_clip / (rel.norm(dim=-1, keepdim=True) + 1e-6)).clamp(
        max=1
    )
    rel = rel * log_scale
    rel_logits = (rel @ attn.rel_profiles_RE).transpose(0, 1)
    gather = distance.clamp(0, attn.rel_extent - 1).expand(attn.n_heads, -1, -1)
    bias = rel_logits.gather(-1, gather)
    bias = bias.masked_fill((distance < 0) | (distance >= attn.rel_extent), 0.0)

    scores = torch.einsum("qhk,shk->hqs", q, k) * attn.head_dim**-0.5 + bias
    scores = scores.masked_fill(~allowed, float("-inf"))
    sinks = attn.sink_proj(q_in).float().T.unsqueeze(-1)
    probs = F.softmax(torch.cat([scores, sinks], dim=-1), dim=-1)[..., :-1]
    out = torch.einsum("hqs,shk->qhk", probs, v).reshape(num_tokens, -1)
    gate = torch.sigmoid(attn.gate_proj(q_in).float())
    return attn.wo(out * gate)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestInklingLoop(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_attention_matches_dense_reference(self):
        config, model = _build("debugmodel")
        attn = model.layers["1"].attention
        # Larger relative profiles so the bias matters; extent shorter than a
        # document so the "beyond extent -> 0" branch is exercised.
        attn.rel_extent = 96
        attn.rel_profiles_RE = torch.nn.Parameter(
            torch.randn(attn.rel_profiles_RE.shape[0], 96, device=_DEVICE)
        )
        positions = _packed_positions([200, 56])
        metadata = model._get_attention_metadata(positions=positions)
        metadata = metadata[type(attn.inner_attention)]
        dim = config.dim
        inputs = [
            torch.randn(256, dim, device=_DEVICE, requires_grad=True) for _ in range(3)
        ]

        out = attn(*inputs, metadata, positions)
        grads = torch.autograd.grad(
            out.square().sum(), [*inputs, attn.rel_profiles_RE, attn.sink_proj.weight]
        )
        ref = _reference_attention(attn, *inputs, positions)
        ref_grads = torch.autograd.grad(
            ref.square().sum(),
            [*inputs, attn.rel_profiles_RE, attn.sink_proj.weight],
        )
        torch.testing.assert_close(out, ref, atol=2e-4, rtol=2e-4)
        for g, rg in zip(grads, ref_grads):
            torch.testing.assert_close(g, rg, atol=2e-3, rtol=2e-3)

    def _train_step(self, flavor: str, size_overrides: dict | None = None):
        config, model = _build(flavor, size_overrides)
        positions = _packed_positions([300, 212])
        tokens = torch.randint(0, config.vocab_size, (512,), device=_DEVICE)
        metadata = model._get_attention_metadata(positions=positions)
        logits = model(tokens, positions, metadata)
        self.assertEqual(logits.shape, (512, config.vocab_size))
        loss = F.cross_entropy(logits.float()[:-1], tokens[1:])
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        no_grad = [
            n
            for n, p in model.named_parameters()
            if p.grad is None or not torch.isfinite(p.grad).all()
        ]
        self.assertEqual(no_grad, [])
        return model

    def test_looped_train_step(self):
        model = self._train_step("debugmodel")
        # Zero-init queries still get gradients through the softmax mix.
        self.assertGreater(model.message_input.query_ND.grad.abs().sum().item(), 0)

    def test_plain_loop_train_step(self):
        model = self._train_step("debugmodel-plainloop")
        self.assertIsNone(model.message_input)
        self.assertFalse(hasattr(model.layers["1"], "q_message_gate"))

    def test_parallel_core_train_step(self):
        # Both core blocks (layers 1 and 2) run from the pass input and, with
        # the combining mix, get gradients; the gated loop rejects the option.
        model = self._train_step("debugmodel-plainloop", {"parallel_core_blocks": True})
        self.assertGreater(model.parallel_combine.query_ND.grad.abs().sum().item(), 0)
        with self.assertRaises(ValueError):
            _build("debugmodel", {"parallel_core_blocks": True})

    def test_baseline_train_step(self):
        model = self._train_step("debugmodel-baseline")
        self.assertIsNone(model.message_input)


if __name__ == "__main__":
    unittest.main()
