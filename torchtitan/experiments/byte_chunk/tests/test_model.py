# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from torchtitan.experiments.byte_chunk import ByteChunkConfig, ByteChunkModel


KINDS = [
    ("cosine", "cosine"),
    ("sigmoid", "sigmoid"),
    ("sigmoid", "cosine"),
    ("cosine", "sigmoid"),
]


def _model(kinds: tuple[str, str], seed: int = 0) -> ByteChunkModel:
    torch.manual_seed(seed)
    config = ByteChunkConfig(
        dim=64,
        num_heads=4,
        num_encoder1_layers=2,
        num_encoder2_layers=2,
        num_main_layers=2,
        max_bytes_per_small_chunk=4,
        max_small_chunks_per_big_chunk=3,
        cutter1=kinds[0],
        cutter2=kinds[1],
    )
    model = ByteChunkModel(config)
    # Random cutters, so chunks have mixed sizes (at init the cosine cutter
    # cuts nowhere on its own and every chunk would be a forced, full-size one).
    for cutter in (model.cutter1, model.cutter2):
        for p in cutter.parameters():
            torch.nn.init.normal_(p, std=0.3)
    return model


@pytest.mark.parametrize("kinds", KINDS)
def test_train_step_reaches_every_parameter(kinds):
    model = _model(kinds)
    out = model(torch.randint(0, 256, (3, 200)))
    assert torch.isfinite(out["loss"])
    assert out["byte_logits_BLV"].shape == (3, 200, 256)
    assert int(out["num_bytes_BC"].max()) <= model.config.max_bytes_per_big_chunk
    assert (out["num_bytes_BC"].sum(dim=1) == 200).all()
    out["loss"].backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name


@pytest.mark.parametrize("kinds", KINDS)
def test_no_peeking(kinds):
    """A byte must not change the predictions of bytes in earlier big chunks,
    nor the count of its own big chunk (written before the chunk is read)."""
    model = _model(kinds).eval()
    bytes_BL = torch.randint(0, 256, (1, 300))
    with torch.no_grad():
        before = model(bytes_BL)
    for t in (150, 220, 299):
        changed_BL = bytes_BL.clone()
        changed_BL[0, t] = (changed_BL[0, t] + 1) % 256
        with torch.no_grad():
            after = model(changed_BL)
        big = int(before["big_of_byte_BL"][0, t])
        assert big >= 1
        safe_L = before["big_of_byte_BL"][0] < big
        assert safe_L.sum() > 0
        torch.testing.assert_close(
            after["byte_logits_BLV"][0, safe_L], before["byte_logits_BLV"][0, safe_L]
        )
        torch.testing.assert_close(
            after["count_logits_BCA"][0, : big + 1],
            before["count_logits_BCA"][0, : big + 1],
        )


@pytest.mark.parametrize("kinds", KINDS)
def test_inference_matches_training(kinds):
    """The cached, chunk-by-chunk inference path gives the training logits."""
    model = _model(kinds).eval()
    bytes_L = torch.randint(0, 256, (240,))
    with torch.no_grad():
        full = model(bytes_L[None])
    chunks = model.segment(bytes_L)
    assert len(chunks) > 5
    state = model.new_state()
    plan_D = model.start_D
    offset = 0
    for k, chunk_A in enumerate(chunks):
        n = chunk_A.shape[0]
        count_logits, byte_logits = model.write(plan_D[None], torch.tensor([n]), n)
        torch.testing.assert_close(
            count_logits[0], full["count_logits_BCA"][0, k], atol=1e-4, rtol=1e-4
        )
        torch.testing.assert_close(
            byte_logits[0],
            full["byte_logits_BLV"][0, offset : offset + n],
            atol=1e-4,
            rtol=1e-4,
        )
        plan_D = model.read_big_chunk(chunk_A, state)
        offset += n
    assert offset == 240


@pytest.mark.parametrize("kinds", KINDS)
def test_generate(kinds):
    model = _model(kinds).eval()
    prompt_L = torch.randint(0, 256, (50,))
    out_L = model.generate(prompt_L, max_new_bytes=40)
    assert out_L.shape[0] >= 90
    assert (out_L[:50] == prompt_L).all()
    assert int(out_L.min()) >= 0 and int(out_L.max()) < 256
