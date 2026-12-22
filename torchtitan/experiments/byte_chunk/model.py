# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Byte-chunk model: bytes in, bytes out, no tokenizer (see ARCHITECTURE.md).

Read side:  bytes -> encoder 1 -> small chunks -> encoder 2 -> big chunks ->
main model. Write side: one main-model row writes the whole next big chunk:
how many bytes (``count``) and which bytes (one softmax per byte slot).

Shape letters: B batch, L bytes, S small chunks, C big chunks, A byte slots
of a big chunk, D width, V = 256 byte values, R rows of any sequence.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

NUM_BYTE_VALUES = 256


@dataclass(kw_only=True)
class ByteChunkConfig:
    dim: int = 512
    num_heads: int = 8
    num_encoder1_layers: int = 2
    num_encoder2_layers: int = 2
    num_main_layers: int = 8
    num_output_layers: int = 1
    max_bytes_per_small_chunk: int = 16
    max_small_chunks_per_big_chunk: int = 4
    target_bytes_per_small_chunk: float = 4.5
    target_small_chunks_per_big_chunk: float = 3.0
    cutter1: str = "cosine"
    cutter2: str = "cosine"
    """"sigmoid" or "cosine" (see Cutter)."""
    boundary_dim: int | None = None
    """Width of the cosine cutter's projections; None: dim."""
    ratio_loss_weight: float = 0.03
    """H-Net's weight for the loss that keeps the chunk sizes near the targets."""

    @property
    def max_bytes_per_big_chunk(self) -> int:
        return self.max_bytes_per_small_chunk * self.max_small_chunks_per_big_chunk


def _rope(x_RHD: torch.Tensor, positions_R: torch.Tensor) -> torch.Tensor:
    """Rotary position embedding on ``[..., R, H, d]`` with positions ``[..., R]``."""
    half = x_RHD.shape[-1] // 2
    freqs = 1.0 / (10000 ** (torch.arange(half, device=x_RHD.device) / half))
    angles = positions_R[..., None, None].float() * freqs
    cos, sin = angles.cos(), angles.sin()
    x1, x2 = x_RHD.float()[..., :half], x_RHD.float()[..., half:]
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.to(x_RHD.dtype)


class KVCache:
    """Keys and values of the rows one attention layer has seen (inference)."""

    def __init__(self) -> None:
        self.k: torch.Tensor | None = None
        self.v: torch.Tensor | None = None

    def append(self, k: torch.Tensor, v: torch.Tensor) -> None:
        self.k = k if self.k is None else torch.cat([self.k, k], dim=2)
        self.v = v if self.v is None else torch.cat([self.v, v], dim=2)


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

    def forward(
        self,
        x_BRD: torch.Tensor,
        positions_BR: torch.Tensor,
        *,
        causal: bool,
        key_mask_BR: torch.Tensor | None = None,
        cache: KVCache | None = None,
    ) -> torch.Tensor:
        B, R, D = x_BRD.shape
        shape = (B, R, self.num_heads, D // self.num_heads)
        q = _rope(self.wq(x_BRD).view(shape), positions_BR).transpose(1, 2)
        k = _rope(self.wk(x_BRD).view(shape), positions_BR).transpose(1, 2)
        v = self.wv(x_BRD).view(shape).transpose(1, 2)
        mask = None
        if cache is not None:
            # New rows see every cached row and, causally, each other.
            num_old = 0 if cache.k is None else cache.k.shape[2]
            cache.append(k, v)
            k, v = cache.k, cache.v
            mask = torch.ones(R, num_old + R, dtype=torch.bool, device=x_BRD.device)
            mask[:, num_old:] = torch.tril(mask[:, num_old:])
            causal = False
        elif key_mask_BR is not None:
            mask = key_mask_BR[:, None, None, :]
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=causal and mask is None
        )
        return self.wo(out.transpose(1, 2).reshape(B, R, D))


class Block(nn.Module):
    """x = x + Attn(norm(x)); x = x + MLP(norm(x)), MLP = SwiGLU."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        hidden = int(8 * dim / 3)
        self.attention_norm = nn.RMSNorm(dim)
        self.attention = Attention(dim, num_heads)
        self.mlp_norm = nn.RMSNorm(dim)
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x_BRD: torch.Tensor, positions_BR: torch.Tensor, **kwargs):
        x_BRD = x_BRD + self.attention(
            self.attention_norm(x_BRD), positions_BR, **kwargs
        )
        h = self.mlp_norm(x_BRD)
        return x_BRD + self.w2(F.silu(self.w1(h)) * self.w3(h))


class Stack(nn.Module):
    def __init__(self, dim: int, num_heads: int, num_layers: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(Block(dim, num_heads) for _ in range(num_layers))

    def forward(
        self,
        x_BRD: torch.Tensor,
        positions_BR: torch.Tensor,
        *,
        causal: bool = True,
        key_mask_BR: torch.Tensor | None = None,
        caches: list[KVCache] | None = None,
    ) -> torch.Tensor:
        for i, block in enumerate(self.blocks):
            x_BRD = block(
                x_BRD,
                positions_BR,
                causal=causal,
                key_mask_BR=key_mask_BR,
                cache=None if caches is None else caches[i],
            )
        return x_BRD

    def new_caches(self) -> list[KVCache]:
        return [KVCache() for _ in self.blocks]


class Cutter(nn.Module):
    """Decides where chunks end. ``p_i`` is the probability that the chunk is
    closed after row ``i``; it is closed where ``p_i > 0.5``, and also when it
    reaches ``max_len`` rows. Both kinds read rows ``<= i`` only.

    sigmoid:  p_i = sigmoid(e_i w + b)
    cosine:   p_i = (1 - cos(e_i Wq, e_{i-1} Wk)) / 2      (H-Net's rule)
    """

    def __init__(self, dim: int, max_len: int, kind: str, boundary_dim: int) -> None:
        super().__init__()
        if kind not in ("sigmoid", "cosine"):
            raise ValueError(f"unknown cutter kind {kind!r}")
        self.kind = kind
        self.max_len = max_len
        if kind == "cosine":
            self.wq = nn.Linear(dim, boundary_dim, bias=False)
            self.wk = nn.Linear(dim, boundary_dim, bias=False)
        else:
            self.proj = nn.Linear(dim, 1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            if self.kind == "sigmoid":
                nn.init.normal_(self.proj.weight, std=0.02)
                nn.init.zeros_(self.proj.bias)
            elif self.wq.weight.shape[0] == self.wq.weight.shape[1]:
                # H-Net: start as plain cosine similarity
                self.wq.weight.copy_(torch.eye(self.wq.weight.shape[0]))
                self.wk.weight.copy_(torch.eye(self.wk.weight.shape[0]))
            else:
                nn.init.normal_(self.wq.weight, std=0.02)
                nn.init.normal_(self.wk.weight, std=0.02)

    def probs(
        self, x_BRD: torch.Tensor, previous_B1D: torch.Tensor | None = None
    ) -> torch.Tensor:
        """``p [B, R]``. ``previous_B1D``: the row before row 0 (inference);
        without it the cosine rule gives row 0 ``p = 0``."""
        x = x_BRD.float()
        if self.kind == "sigmoid":
            return torch.sigmoid(self.proj(x)[..., 0].float())
        first = x[:, :1] if previous_B1D is None else previous_B1D.float()
        before = torch.cat([first, x[:, :-1]], dim=1)
        cos_BR = F.cosine_similarity(
            self.wq(x).float(), self.wk(before).float(), dim=-1
        )
        p_BR = ((1 - cos_BR) / 2).clamp(0, 1)
        if previous_B1D is None:
            p_BR = torch.cat([torch.zeros_like(p_BR[:, :1]), p_BR[:, 1:]], dim=1)
        return p_BR

    def starts(self, p_BR: torch.Tensor, valid_BR: torch.Tensor) -> torch.Tensor:
        """``[B, R]`` bool: a chunk starts at this row, i.e. the row before it
        closed one (exclusive cumulative sum of the ends). Row 0 starts a
        chunk; a chunk of ``max_len`` rows is closed."""
        starts_BR = F.pad(p_BR[:, :-1] > 0.5, (1, 0), value=True)
        index_R = torch.arange(starts_BR.shape[1], device=starts_BR.device)
        chunk_start_BR = torch.where(starts_BR, index_R, 0).cummax(dim=1).values
        starts_BR = starts_BR | ((index_R - chunk_start_BR) % self.max_len == 0)
        return starts_BR & valid_BR

    def ratio_loss(
        self,
        p_BR: torch.Tensor,
        starts_BR: torch.Tensor,
        valid_BR: torch.Tensor,
        target: float,
    ) -> torch.Tensor:
        """H-Net's loss: pulls the fraction of cuts toward ``1 / target``."""
        num_valid = valid_BR.sum().clamp_min(1)
        f = (starts_BR & valid_BR).sum() / num_valid
        g = (p_BR * valid_BR).sum() / num_valid
        return target / (target - 1) * ((target - 1) * f * g + (1 - f) * (1 - g))


def _pool(
    x_BRD: torch.Tensor,
    p_BR: torch.Tensor,
    starts_BR: torch.Tensor,
    valid_BR: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mean of each chunk's rows. Returns the chunk vectors ``[B, N, D]``, each
    row's chunk id ``[B, R]`` and each chunk's row count ``[B, N]`` (0: padding).

    Each row is weighted by a straight-through factor of the cutter's
    confidence (1 in value), so the task loss reaches the cutter.
    """
    ids_BR = (starts_BR.cumsum(dim=1) - 1).clamp_min(0)
    num_chunks = int(ids_BR.max()) + 1
    # Row i closed its chunk if row i + 1 starts one.
    ends_BR = F.pad(starts_BR[:, 1:], (0, 1), value=True)
    confidence_BR = torch.where(ends_BR, p_BR, 1 - p_BR)
    weight_BR = (1 + confidence_BR - confidence_BR.detach()) * valid_BR
    B, R, D = x_BRD.shape
    sums_BND = torch.zeros(B, num_chunks, D, dtype=torch.float32, device=x_BRD.device)
    sums_BND.scatter_add_(
        1, ids_BR[..., None].expand(B, R, D), x_BRD.float() * weight_BR[..., None]
    )
    counts_BN = torch.zeros(B, num_chunks, device=x_BRD.device)
    counts_BN.scatter_add_(1, ids_BR, valid_BR.float())
    return sums_BND / counts_BN.clamp_min(1)[..., None], ids_BR, counts_BN


def _last_row(
    ids_BR: torch.Tensor, valid_BR: torch.Tensor, num_chunks: int
) -> torch.Tensor:
    """Index of the last valid row of each chunk ``[B, N]`` (0 for padding)."""
    index_BR = torch.arange(ids_BR.shape[1], device=ids_BR.device).expand_as(ids_BR)
    last_BN = torch.zeros(
        ids_BR.shape[0], num_chunks, dtype=torch.long, device=ids_BR.device
    )
    return last_BN.scatter_reduce(
        1, ids_BR, torch.where(valid_BR, index_BR, 0), reduce="amax"
    )


def _take(x_BRD: torch.Tensor, index_BN: torch.Tensor) -> torch.Tensor:
    return x_BRD.gather(1, index_BN[..., None].expand(-1, -1, x_BRD.shape[-1]))


class ByteChunkModel(nn.Module):
    def __init__(self, config: ByteChunkConfig) -> None:
        super().__init__()
        self.config = config
        D, H = config.dim, config.num_heads
        self.embedding = nn.Embedding(NUM_BYTE_VALUES, D)
        self.encoder1 = Stack(D, H, config.num_encoder1_layers)
        boundary_dim = config.boundary_dim or D
        self.cutter1 = Cutter(
            D, config.max_bytes_per_small_chunk, config.cutter1, boundary_dim
        )
        self.encoder2 = Stack(D, H, config.num_encoder2_layers)
        self.cutter2 = Cutter(
            D, config.max_small_chunks_per_big_chunk, config.cutter2, boundary_dim
        )
        self.main = Stack(D, H, config.num_main_layers)
        # Mix: h = norm(Z) + skip2(E2 of the last small chunk) + skip1(E1 of the last byte)
        self.main_norm = nn.RMSNorm(D)
        self.skip1 = nn.Linear(D, D, bias=False)
        self.skip2 = nn.Linear(D, D, bias=False)
        self.start_D = nn.Parameter(torch.zeros(D))  # writes the first big chunk
        # Output: how many bytes, and which byte in each slot
        self.count_head = nn.Linear(D, config.max_bytes_per_big_chunk, bias=False)
        self.slot_AD = nn.Parameter(torch.zeros(config.max_bytes_per_big_chunk, D))
        self.output = Stack(D, H, config.num_output_layers)
        self.output_norm = nn.RMSNorm(D)
        self.byte_head = nn.Linear(D, NUM_BYTE_VALUES, bias=False)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
        nn.init.normal_(self.start_D, std=0.02)
        nn.init.normal_(self.slot_AD, std=0.02)
        for cutter in (self.cutter1, self.cutter2):
            cutter.reset_parameters()

    # ---------------------------------------------------------------- read

    def read(self, bytes_BL: torch.Tensor) -> dict[str, torch.Tensor]:
        """Bytes -> plans. ``plan_BCD[b, k]`` has read big chunks ``0..k`` and
        writes big chunk ``k + 1``."""
        B, L = bytes_BL.shape
        device = bytes_BL.device
        positions_BL = torch.arange(L, device=device).expand(B, L)
        valid_BL = torch.ones(B, L, dtype=torch.bool, device=device)

        e1_BLD = self.encoder1(self.embedding(bytes_BL), positions_BL)
        p1_BL = self.cutter1.probs(e1_BLD)
        starts1_BL = self.cutter1.starts(p1_BL, valid_BL)
        small_BSD, small_of_byte_BL, bytes_per_small_BS = _pool(
            e1_BLD, p1_BL, starts1_BL, valid_BL
        )
        S = small_BSD.shape[1]
        valid_BS = bytes_per_small_BS > 0
        positions_BS = torch.arange(S, device=device).expand(B, S)

        e2_BSD = self.encoder2(small_BSD.to(e1_BLD.dtype), positions_BS)
        p2_BS = self.cutter2.probs(e2_BSD)
        starts2_BS = self.cutter2.starts(p2_BS, valid_BS)
        big_BCD, big_of_small_BS, smalls_per_big_BC = _pool(
            e2_BSD, p2_BS, starts2_BS, valid_BS
        )
        C = big_BCD.shape[1]
        valid_BC = smalls_per_big_BC > 0
        positions_BC = torch.arange(C, device=device).expand(B, C)

        z_BCD = self.main(big_BCD.to(e1_BLD.dtype), positions_BC)

        big_of_byte_BL = big_of_small_BS.gather(1, small_of_byte_BL)
        last_small_BC = _last_row(big_of_small_BS, valid_BS, C)
        last_byte_BC = _last_row(big_of_byte_BL, valid_BL, C)
        plan_BCD = (
            self.main_norm(z_BCD)
            + self.skip2(_take(e2_BSD, last_small_BC))
            + self.skip1(_take(e1_BLD, last_byte_BC))
        )
        return dict(
            plan_BCD=plan_BCD,
            valid_BC=valid_BC,
            big_of_byte_BL=big_of_byte_BL,
            last_byte_BC=last_byte_BC,
            p1_BL=p1_BL,
            starts1_BL=starts1_BL,
            valid_BL=valid_BL,
            p2_BS=p2_BS,
            starts2_BS=starts2_BS,
            valid_BS=valid_BS,
        )

    # --------------------------------------------------------------- write

    def write(
        self, plan_RD: torch.Tensor, num_bytes_R: torch.Tensor, num_slots: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One plan -> count logits ``[R, A_max]`` and byte logits
        ``[R, num_slots, 256]``. Slot ``a`` of row ``r`` is used only if
        ``a < num_bytes_R[r]``; the used slots of a row attend to each other."""
        count_logits = self.count_head(plan_RD)
        slots_RAD = plan_RD[:, None, :] + self.slot_AD[:num_slots].to(plan_RD.dtype)
        slot_index_RA = torch.arange(num_slots, device=plan_RD.device).expand(
            plan_RD.shape[0], num_slots
        )
        # Slot 0 stays visible so a padding row (0 bytes) has something to attend to.
        key_mask_RA = slot_index_RA < num_bytes_R[:, None].clamp_min(1)
        slots_RAD = self.output(
            slots_RAD, slot_index_RA, causal=False, key_mask_BR=key_mask_RA
        )
        return count_logits, self.byte_head(self.output_norm(slots_RAD))

    def forward(self, bytes_BL: torch.Tensor) -> dict[str, torch.Tensor]:
        """Training forward. Returns the loss and its parts.

        ``loss`` = (byte NLL + count NLL) / number of bytes + ratio losses.
        The first term is a proper code length: the text is sent as, for each
        big chunk, its number of bytes and then its bytes; ``bits_per_byte``
        is that term in bits.
        """
        config = self.config
        B, L = bytes_BL.shape
        r = self.read(bytes_BL)
        C = r["plan_BCD"].shape[1]
        D = r["plan_BCD"].shape[2]

        # Row k writes big chunk k: the start vector, then the plans shifted by one.
        start_B1D = self.start_D.to(r["plan_BCD"].dtype).expand(B, 1, D)
        writer_BCD = torch.cat([start_B1D, r["plan_BCD"][:, :-1]], dim=1)

        big_BL = r["big_of_byte_BL"]
        first_byte_BC = torch.full((B, C), L, dtype=torch.long, device=bytes_BL.device)
        index_BL = torch.arange(L, device=bytes_BL.device).expand(B, L)
        first_byte_BC = first_byte_BC.scatter_reduce(1, big_BL, index_BL, reduce="amin")
        num_bytes_BC = torch.where(
            r["valid_BC"], r["last_byte_BC"] - first_byte_BC + 1, 0
        )
        # Chunks are written in groups of similar length (1, 2, 3-4, 5-8, ...),
        # so a group pads to at most 2x.
        writer_RD = writer_BCD.reshape(B * C, D)
        num_bytes_R = num_bytes_BC.reshape(B * C)
        first_byte_R = (
            first_byte_BC + L * torch.arange(B, device=bytes_BL.device)[:, None]
        ).reshape(B * C)
        count_logits = self.count_head(writer_RD)
        byte_logits_BLV = None
        num_slots = 1
        while num_slots // 2 < int(num_bytes_R.max()):
            rows = (
                (num_bytes_R > num_slots // 2) & (num_bytes_R <= num_slots)
            ).nonzero()[:, 0]
            if rows.numel():
                width = min(num_slots, config.max_bytes_per_big_chunk)
                _, logits_RAV = self.write(writer_RD[rows], num_bytes_R[rows], width)
                slot_RA = torch.arange(width, device=bytes_BL.device).expand(
                    rows.numel(), width
                )
                used_RA = slot_RA < num_bytes_R[rows, None]
                if byte_logits_BLV is None:
                    byte_logits_BLV = logits_RAV.new_zeros(B * L, NUM_BYTE_VALUES)
                byte_logits_BLV = byte_logits_BLV.index_put(
                    ((first_byte_R[rows, None] + slot_RA)[used_RA],),
                    logits_RAV[used_RA],
                )
            num_slots *= 2
        byte_logits_BLV = byte_logits_BLV.view(B, L, NUM_BYTE_VALUES)
        byte_nll = F.cross_entropy(
            byte_logits_BLV.reshape(B * L, NUM_BYTE_VALUES).float(),
            bytes_BL.reshape(B * L),
            reduction="sum",
        )
        # The last big chunk of a sequence is cut by the sequence end, not by
        # the model, so its count is not scored.
        is_last_BC = torch.arange(C, device=bytes_BL.device) == (
            r["valid_BC"].sum(dim=1, keepdim=True) - 1
        )
        scored_BC = r["valid_BC"] & ~is_last_BC
        count_nll = F.cross_entropy(
            count_logits.view(B, C, -1)[scored_BC].float(),
            num_bytes_BC[scored_BC] - 1,
            reduction="sum",
        )
        nll_per_byte = (byte_nll + count_nll) / (B * L)

        ratio1 = self.cutter1.ratio_loss(
            r["p1_BL"],
            r["starts1_BL"],
            r["valid_BL"],
            config.target_bytes_per_small_chunk,
        )
        ratio2 = self.cutter2.ratio_loss(
            r["p2_BS"],
            r["starts2_BS"],
            r["valid_BS"],
            config.target_small_chunks_per_big_chunk,
        )
        loss = nll_per_byte + config.ratio_loss_weight * (ratio1 + ratio2)
        num_small = r["valid_BS"].sum()
        num_big = r["valid_BC"].sum()
        return dict(
            loss=loss,
            bits_per_byte=nll_per_byte.detach() / math.log(2),
            byte_bits=byte_nll.detach() / (B * L) / math.log(2),
            count_bits=count_nll.detach() / (B * L) / math.log(2),
            bytes_per_small_chunk=B * L / num_small,
            small_chunks_per_big_chunk=num_small / num_big,
            bytes_per_big_chunk=B * L / num_big,
            max_bytes_per_big_chunk=num_bytes_BC.max(),
            # For tests: per-byte logits and the segmentation.
            byte_logits_BLV=byte_logits_BLV,
            count_logits_BCA=count_logits.view(B, C, -1),
            big_of_byte_BL=big_BL,
            num_bytes_BC=num_bytes_BC,
        )

    # ----------------------------------------------------------- inference

    def new_state(self) -> dict:
        return dict(
            caches1=self.encoder1.new_caches(),
            caches2=self.encoder2.new_caches(),
            caches_main=self.main.new_caches(),
            last_e1=None,
            num_bytes=0,
            num_small=0,
            num_big=0,
        )

    @torch.no_grad()
    def read_big_chunk(self, chunk_A: torch.Tensor, state: dict) -> torch.Tensor:
        """Reads one finished big chunk (its bytes ``[A]``) into the caches and
        returns the plan ``[D]`` for the next big chunk."""
        device = chunk_A.device
        A = chunk_A.shape[0]
        positions_1A = state["num_bytes"] + torch.arange(A, device=device)[None]
        e1_1AD = self.encoder1(
            self.embedding(chunk_A)[None], positions_1A, caches=state["caches1"]
        )
        # The first byte of a big chunk starts a small chunk; its last byte
        # closes one.
        valid_1A = torch.ones(1, A, dtype=torch.bool, device=device)
        p1_1A = self.cutter1.probs(e1_1AD, state["last_e1"])
        starts1_1A = self.cutter1.starts(p1_1A, valid_1A)
        state["last_e1"] = e1_1AD[:, -1:]
        small_1SD, _, _ = _pool(e1_1AD, p1_1A, starts1_1A, valid_1A)
        S = small_1SD.shape[1]
        positions_1S = state["num_small"] + torch.arange(S, device=device)[None]
        e2_1SD = self.encoder2(
            small_1SD.to(e1_1AD.dtype), positions_1S, caches=state["caches2"]
        )
        big_11D = e2_1SD.float().mean(dim=1, keepdim=True).to(e1_1AD.dtype)
        positions_11 = torch.tensor([[state["num_big"]]], device=device)
        z_11D = self.main(big_11D, positions_11, caches=state["caches_main"])
        state["num_bytes"] += A
        state["num_small"] += S
        state["num_big"] += 1
        return (
            self.main_norm(z_11D[0, 0])
            + self.skip2(e2_1SD[0, -1])
            + self.skip1(e1_1AD[0, -1])
        )

    @torch.no_grad()
    def segment(self, bytes_L: torch.Tensor) -> list[torch.Tensor]:
        """The big chunks the training forward cuts ``bytes_L`` into."""
        r = self.read(bytes_L[None])
        return [
            bytes_L[r["big_of_byte_BL"][0] == k]
            for k in range(int(r["valid_BC"].sum()))
        ]

    @torch.no_grad()
    def generate(
        self, prompt_L: torch.Tensor, max_new_bytes: int, temperature: float = 1.0
    ) -> torch.Tensor:
        """Writes big chunks after ``prompt_L`` until ``max_new_bytes`` are out.
        One step = one main-model row = one big chunk."""
        state = self.new_state()
        plan_D = self.start_D
        for chunk_A in self.segment(prompt_L):  # prefill
            plan_D = self.read_big_chunk(chunk_A, state)
        out = [prompt_L]
        num_new = 0
        while num_new < max_new_bytes:
            count_logits = self.count_head(plan_D)
            n = int(count_logits.argmax()) + 1
            _, byte_logits = self.write(
                plan_D[None], torch.tensor([n], device=plan_D.device), n
            )
            if temperature == 0:
                chunk_A = byte_logits[0].argmax(dim=-1)
            else:
                probs = F.softmax(byte_logits[0].float() / temperature, dim=-1)
                chunk_A = torch.multinomial(probs, 1)[:, 0]
            out.append(chunk_A)
            num_new += n
            plan_D = self.read_big_chunk(chunk_A, state)
        return torch.cat(out)
