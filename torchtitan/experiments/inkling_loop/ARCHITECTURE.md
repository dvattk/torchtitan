# Architecture

A looped MoE in the style of Inkling 2 Mini: prelude -> core (run 3 times) -> coda.
One layer = attention + MoE. Shown for the S size; other sizes only change the
numbers (table below, details in [SIZES.md](SIZES.md)).

## Sizes

Layers split prelude : core : coda = 1 : 2 : 1. The core is always 2 blocks.

| Flavor | Width | Prelude | Core (x3) | Coda | Stored layers | Layer runs per token |
| --- | --- | --- | --- | --- | --- | --- |
| S `111M-A22M` | 512 | L0-L1 | L2-L5 | L6-L7 | 8 | 16 |
| M `475M-A78M` | 768 | L0-L1 | L2-L5 | L6-L7 | 8 | 16 |
| M' `711M-A116M` | 768 | L0-L2 | L3-L8 | L9-L11 | 12 | 24 |
| L `1.4B-A230M` | 768 | L0-L5 | L6-L17 | L18-L23 | 24 | 48 |
| Inkling 2 Mini | 2304 | L0-L5 | L6-L17 | L18-L23 | 24 | 48 |

- Layer runs count the core 3 times (S: 2 + 4 x 3 + 2 = 16).
- Names use the Interplay vocab (1,536). With the FineWeb-Edu vocab (49,152),
  S is 159M total, 71M active.
- `-baseline` flavors: the same layers, each run once (no loop).

## Three models we compare

```
no loop (baseline):     prelude -> block 1 -> block 2 -> coda

loop, sequential        prelude -> [ block 1 -> block 2 ] x3 -> coda
(default):

loop, parallel          prelude -> [ block 1 -+               ] x3 -> coda
(ablation):                        [ block 2 -+-> mix(b1, b2) ]
```

- block 1 = L2-L3, block 2 = L4-L5 (S). The loop reuses the same weights every pass.
- Sequential and parallel have the same weights and compute. Parallel makes each
  pass 1 block deep instead of 2.
- Parallel is turned on with `model = {"parallel_core_blocks": True}` in the
  launch file.

## One layer

```
x
|-- attention:  Q, K, V inputs = 3 learned mixes of the stack (see below)
|               GQA 8 q / 2 kv heads x 64, full causal attention
|               learned relative-position bias (no RoPE), conv on K and V
|               output gate: o = o * sigmoid(W x)
|-- MoE:        input = learned mix of the stack
|               32 experts, top-4, sigmoid router, expert width 256
v
layer output
```

## Attention residuals (how each sublayer gets its input)

This replaces the usual `x = x + layer(x)`.

- Layers are grouped into blocks of 2 (S). Inside a block, outputs add up into
  a running sum `p`.
- At the start of each block, the finished sum is pushed onto a **stack**, and
  `p` restarts.
- Each sublayer reads a **learned per-token weighted average** of everything
  on the stack plus `p`. The weights are a softmax of one learned vector
  dotted with each (normed) entry. It starts as a plain average.

## What is on the stack (S, sequential loop)

`e` = embedding. `c1`, `c2` = outputs of core block 1 and block 2.

| Step | Stack | Output |
| --- | --- | --- |
| prelude L0-L1 | `[e]` | `h_pre` |
| pass 1 | `[e, h_pre]`, then `+ c1` | `c2` |
| pass 2 | reset to `[e, c2 of pass 1]`, then `+ c1` | `c2` |
| pass 3 | reset to `[e, c2 of pass 2]`, then `+ c1` | `c2` |
| coda L6-L7 | `[e, c2 of pass 2, c1, c2 of pass 3]` | logits |

- Every pass resets the stack, so it never grows with the number of passes.
- A core layer reads at most 4 things: `e`, the pass input, `c1`, and its own
  running sum.
- Each pass computes its own K/V. Nothing from earlier passes is reused.

## What is on the stack (S, parallel loop)

| Step | Stack | Output |
| --- | --- | --- |
| pass 1 | both blocks read `[e, h_pre]`; then push `b1`, `b2` | `mix(b1, b2)` |
| pass 2, 3 | both blocks read `[e, previous pass output]`; then push `b1`, `b2` | `mix(b1, b2)` |
| coda L6-L7 | `[e, pass-2 output, b1, b2]`, then the pass-3 output | logits |

- Block 2 does not see block 1.
- `b1` and `b2` are separate stack entries, so the coda can weight them
  separately.

## Gated loop (not used by default)

Inkling's own design, flavor `113M-A25M`. Each pass restarts from `h_pre`, and
the previous pass enters only through **message gates**: each core layer mixes
a learned blend of the previous pass's `c1, c2` into its Q, K, V and MoE
inputs, as `h' = (1 - f) * h + g * msg`. `f` and `g` are tanh of a rank-64
projection.

## Differences from Inkling 2 Mini

Details in [REFERENCE.md](REFERENCE.md).

| | Inkling 2 Mini | Ours |
| --- | --- | --- |
| Size | 26.4B total, 3.4B active | S 159M total, 71M active (FineWeb vocab) |
| Width | 2304 | 512 (S), 768 (M, M', L) |
| Block size | 6 layers | 2 (S, M), 3 (M'), 6 (L) |
| Attention span | window 1024, full in the last layer of each block | full everywhere |
| MoE | 128 experts, top-8 | 32 top-4 (S), 64 top-8 (M, M', L) |
| Loop | gated | plain loop (default) |
| MTP drafter | yes | no |

## Training

- All 3 passes run in one forward. Backprop goes through all of them, and a
  core weight's gradient is the sum over the passes.
- Expert balance: a per-expert bias used only to pick experts, nudged after
  each step (DeepSeek-V3 rule, no aux loss).
- Optimizer: Muon for the hidden matrices, AdamW for embeddings, LM head,
  norms and mix queries.
