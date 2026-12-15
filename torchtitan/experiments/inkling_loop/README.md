# Inkling-style looped MoE

Small-scale versions of the Inkling 2 Mini looped MoE, trained from scratch on
the Interplay synthetic reasoning data, with an equivalent non-looped MoE
transformer as the baseline.

| File | Contents |
| --- | --- |
| [model.py](model.py) | `InklingLoopModel` (prelude / core / coda), `InklingBlock`, `InklingAttention`, attention residuals, message gates, short convolutions |
| [flavors.py](flavors.py) | Sizes and `build_model_config(flavor, parallelism=..., vocab_size=...)` |
| [tests/test_model.py](tests/test_model.py) | GPU tests: flex attention vs a dense reference, train steps |
| [build_tokenizer.py](build_tokenizer.py) | Trains the byte-level BPE tokenizer on Interplay train shards |
| [prepare_data.py](prepare_data.py) | Tokenizes Interplay examples once into a document store (train: a fixed op mix by tokens) |
| [data.py](data.py) | `TokenizedDocumentSource`: reads a store in the Grain data pipeline |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Prelude / core / coda, one layer in detail, tensor shapes, where the MoEs are, how passes exchange messages |
| [SIZES.md](SIZES.md) | Size ladder (S / M / M′ / L), parameter counts, baselines |
| [REFERENCE.md](REFERENCE.md) | Inkling 2 Mini config and code facts, Interplay paper setup and data |

## The three models

All three are built from the same layers.

```
Baseline:     prelude ─► core ×1 ─► coda
Inkling loop: prelude ─► core ×3 ─► coda   passes 2-3 restart from the prelude
                                           output and read gated messages from
                                           the previous pass
Plain loop:   prelude ─► core ×3 ─► coda   pass p+1 starts from pass p's output
                                           (h = core(h)); no message gates
```

| Flavor | Model | Total | Active | Compute / token |
| --- | --- | --- | --- | --- |
| `113M-A25M` | S, Inkling loop | 113M | 25M | 47M |
| `111M-A22M-plainloop` | S, plain loop | 111M | 22M | 43M |
| `111M-A22M-baseline` | S, no loop | 111M | 22M | 22M |
| `debugmodel`, `debugmodel-plainloop`, `debugmodel-baseline` | tiny, for tests | 2.0M / 1.7M / 1.7M | | |

The plain loop needs no messages: it does not restart, so pass 2 already sees
pass 1's result. (The Inkling loop without messages would compute the same
thing in every pass, since each pass restarts from the same input.)

## Tokenizer

`/mnt/erl/data/tokenizers/interplay_bpe_op2-20`: byte-level BPE, 1,503
tokens (cap 4,096, min frequency 2), trained on 10k examples per op from the
op2-20 composition train shards (seed 0, no val/test/heldout, no RL shard).
Numbers are split into chunks of 1-3 digits. Same design as the Interplay
paper's tokenizer, with its pre-split regex fixed (see `build_tokenizer.py`).
The model's embedding is padded to 1,536.

Most 3-digit number tokens (614 of 1,503) come from op11-20 problems: a
tokenizer trained on op2-10 alone has 889 tokens and the same words. So in
pretraining (op2-10) those number tokens are rare.

## Pretraining

1. Stores (on the dev box; the 6B train store takes ~10 min with 60 workers):

   ```bash
   python -m torchtitan.experiments.inkling_loop.prepare_data --split train \
       --num-tokens 6_000_000_000 \
       --op-weights 2=0.06,3=0.06,4=0.08,5=0.1,6=0.1,7=0.1,8=0.16,9=0.16,10=0.18 \
       --save-dir /mnt/erl/data/tokenized/interplay_op2-10_20e30m50h_6B
   python -m torchtitan.experiments.inkling_loop.prepare_data --split val --ops 2-10 \
       --save-dir /mnt/erl/data/tokenized/interplay_val_op2-10
   ```

   The weights are the paper's 20/30/50 easy/medium/hard mix, by tokens. The
   paper's PRESET.json has 0.86 for op3 (a typo for 0.06), and its loader then
   takes all 3 op3 shards, so op3 is about a quarter of its data. 6B of our
   tokens is about the paper's 10B (our tokenizer needs 0.59 tokens per one of
   theirs).

2. Runs: `inkling_loop_pretrain` in `torchtitan_recipes/models/inkling_loop.py`
   reads its settings (`PretrainSpec`: model, data, batch, AdamW or Muon, LR
   schedule, ...) from the JSON file named by `INKLING_PRETRAIN_SPEC`; the
   defaults are the paper's recipe (AdamW, LR 1e-4, 512k-token batches, 5%
   warmup, cosine to 3e-5, weight decay 0.1, clip 1.0). EAI jobs are
   launched with `/home/toolkit/torchtitan/launch/launch_pretrain.py` (not in
   the repo), which writes one spec per run.

   Muon (`optimizer = "muon"`) uses torchtitan's `DistMuon` for the hidden-layer
   matrices (attention and gate projections, router, experts as separate
   matrices, message gates; 110.9M of the 113M parameters), with updates scaled
   to AdamW's RMS, and AdamW for the embedding, LM head, norms, scales,
   residual-mix queries and convolution taps.

## Running

Smoke recipes (Qwen3 test tokenizer, c4_test, 10 steps) are in
`torchtitan_recipes/models/inkling_loop.py`:

```bash
NGPU=1 MODULE=torchtitan_recipes.models.inkling_loop CONFIG=inkling_loop_s ./run_train.sh
# also: inkling_loop_s_plainloop, inkling_loop_s_baseline,
#       inkling_loop_debug, inkling_loop_debug_baseline
```

Tests: `pytest torchtitan/experiments/inkling_loop/tests/test_model.py` (GPU).

## Supported

- Data parallelism (FSDP): verified on 1 and 2 GPUs (smoke recipes, and
  `inkling_loop_pretrain` with AdamW and with Muon). TP, PP, CP and EP raise
  in `build_model_config`.
- Attention backend: flex only (the relative-position bias is a `score_mod`,
  the sink uses flex's log-sum-exp).
- Activation remat: `FullActivationRematConfig` (each layer recomputed). The
  default policy needs `remat.recompute_needs_tensor` markers the model does
  not have yet.
- No HF checkpoint loading: we train from scratch.

## Differences from Inkling 2 Mini

- All layers use full attention (Inkling: sliding window 1024 in 5 of 6).
- Packed documents: short convolutions do not reach into the previous
  document, and the relative distance is the in-document distance. Inkling's
  reference code handles padding but not packing.
- Initialization: normal(0.02) for all projections, experts and embeddings,
  zeros for attention-residual queries and the static K/V conv taps, ones for
  norms and scales. Inkling's training init is not published; this follows
  the defaults in its released code.
- `route_scale = top_k` (Inkling: 8 = its top-k).
- Q/K L2-clip threshold `2 * sqrt(head_dim)` (Inkling: sqrt(512) at
  head_dim 128).
- Expert balance bias: updated with the DeepSeek-V3 sign rule
  (`load_balance_coeff = 1e-3`); Inkling's update rule is not published.
- Not implemented: the multi-token-prediction drafter and the KV cache.

Relation to `experiments/looped_moe`: that experiment loops the whole Qwen3-MoE
stack. This one loops only the middle group, with Inkling's layer design.
