# Findings

Short notes on things we learned while building and training inkling_loop.

## Why Muon + AdamW, not Muon for everything (2026-12-15)

With `optimizer = "muon"` the recipe uses three optimizers, and every weight is
trained by exactly one of them (the first whose pattern matches):

```
Muon   -> the matrices inside the layers (attention, router, experts,
          message gates): 110.9M of the 113M weights
AdamW  -> norms, scales, residual-mix queries, conv taps (no weight decay)
AdamW  -> the rest: embedding and lm_head (with weight decay)
```

Why not Muon for all of them:

- **What Muon does:** it treats a weight as a matrix and evens out its update,
  so every direction of the matrix changes by the same amount. That suits
  layer matrices, which mix inputs into outputs.
- **Norm weights and scales are 1D** (a single list of numbers). Evening out
  a list only rescales the whole update to a fixed size and throws away how
  much each number should change.
- **The embedding is a lookup table:** each row is one token, and a row only
  gets a gradient when its token appears. Evening out the matrix mixes rare
  and common tokens together. The LM head behaves similarly. Muon's authors
  and Moonlight found Muon worse on both, so they stay on AdamW.

This split is the standard Muon setup. Code: `_MUON` and `_NO_WEIGHT_DECAY` in
`torchtitan_recipes/models/inkling_loop.py`.
