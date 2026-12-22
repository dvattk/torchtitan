# Sizes

## Ratios kept from Inkling 2 Mini

- Layer split prelude : core : coda = 1 : 2 : 1 (Inkling: 6 / 12 / 6), 3 passes.
- Every layer is MoE. No shared expert. Sigmoid router with balance bias, no aux loss.
- Expert width `d/2`. With top-8, the active MoE width equals a dense `4d` FFN.
- Total / active ≈ 8× (Inkling: 26.4B / 3.4B).
- Attention: all layers full attention (our choice; Inkling uses one full layer
  per block of 6 and a 1024-token sliding window in the rest).

## Ladder (vocab 1,536, context 2,048)

| Size | d | Layers (pre/core/coda) | Heads q/kv × dim | Experts (total / top-k, width) |
| --- | --- | --- | --- | --- |
| S | 512 | 2 / 4 / 2 | 8 / 2 × 64 | 32 / 4, 256 |
| M | 768 | 2 / 4 / 2 | 12 / 4 × 64 | 64 / 8, 384 |
| M′ | 768 | 3 / 6 / 3 | 12 / 4 × 64 | 64 / 8, 384 |
| L | 768 | 6 / 12 / 6 | 12 / 4 × 64 | 64 / 8, 384 |

## Parameters

"Total" = every weight stored (all experts). "Active" = weights one token uses
(top-k experts). "Compute" = active weights counting each core pass.

S is measured on the built model (`flavors.py`). M, M′ and L are estimates
from the earlier formula, which left out a few small projections (rel-pos,
sink, conv weights) and the embeddings in "active"; expect them ~2-4M higher.

| Size | Baseline total | Baseline active | Looped total | Looped active | Looped compute / token |
| --- | --- | --- | --- | --- | --- |
| S (measured) | 111M | 22M | 113M | 25M | 47M |
| M | ~471M | 74M | ~474M | 77M | 152M |
| M′ | ~706M | 111M | ~711M | 116M | 228M |
| L | ~1.41B | 223M | ~1.42B | 232M | 455M |

Measured plain-loop / baseline flavors (`flavors.py`; total, active, compute
per token of the plain loop): M `475M-A78M` 475M, 78M, 154M; M′ `711M-A116M`
711M, 116M, 230M; L `1.4B-A230M` 1.42B, 230M, 459M. Any size field can also be
set per run (`PretrainSpec.model`).

The plain loop (no message gates, see README.md) has the baseline's weights
and runs the core 3 times: S plain loop = 111M total, 22M active, 43M
compute / token.

Reference: the Interplay paper's dense model is 101M (12 layers, d=768, FFN 3072).
M's baseline is the closest match to it.

The looped model is slightly larger only because of the message gates
(1024·d per core layer) and the message queries.

## Open points

- S uses 32 experts / top-4, which makes its active MoE only `2d` wide.
  Matching the other sizes would mean 64 experts / top-8 / width 256
  (~22M active, ~210M total).
- M, M′, L share d=768 and differ only in depth; S is narrower.
- Same-compute baselines (core unrolled to 3× depth, no sharing) are not in
  the ladder. Possible for one or two sizes.
- At 2048 context, relative-position bias, short convs,
  softcaps and L2 clipping could be kept for fidelity or simplified.
