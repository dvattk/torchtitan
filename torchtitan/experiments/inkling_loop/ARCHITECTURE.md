# Architecture

Shown for the S size: width `d = 512`, 8 layers split 2 / 4 / 2, core run 3
times. Other sizes change only the numbers (see [SIZES.md](SIZES.md) and the
tables right below).

Two loop variants exist. The **plain loop is the default** (flavors
`*-plainloop`): no message gates, each core pass continues from the previous
pass's output (section 7b). The **gated loop** (`113M-A25M`, Inkling's design)
restarts every pass from the prelude output and passes messages between passes;
sections 1, 4c, 5, 6 and 7 below describe it.

## Layers per size

Every size splits its layers prelude : core : coda = 1 : 2 : 1 and runs the
core 3 times. The attention-residual block is the prelude's length.

| Flavor (plain loop / baseline) | Width | Prelude | Core (x3) | Coda | Stored layers | Layer runs per token (loop; core counted 3x) | Block size |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S `111M-A22M` | 512 | L0-L1 (2) | L2-L5 (4) | L6-L7 (2) | 8 | 16 | 2 |
| M `475M-A78M` | 768 | L0-L1 (2) | L2-L5 (4) | L6-L7 (2) | 8 | 16 | 2 |
| M' `711M-A116M` | 768 | L0-L2 (3) | L3-L8 (6) | L9-L11 (3) | 12 | 24 | 3 |
| L `1.4B-A230M` | 768 | L0-L5 (6) | L6-L17 (12) | L18-L23 (6) | 24 | 48 | 6 |

The baseline of each size has the same layers and runs each once.

## The full Inkling 2 Mini, for comparison

From its `config.json` and modeling code (details in [REFERENCE.md](REFERENCE.md)).
26.4B total, 3.4B active, ~5.4B compute per token. Gated loop, fixed 3 passes.

| Item | Inkling 2 Mini | Our S |
| --- | --- | --- |
| Width | 2304 | 512 |
| Layers | 24: prelude L0-L5, core L6-L17 (x3), coda L18-L23 | 8: 2 / 4 / 2 |
| Layer runs per token | 48 (6 + 12 x 3 + 6) | 16 |
| Attention-residual block | 6 layers: (L0-5) (L6-11) (L12-17) (L18-23) | 2 layers |
| Attention | GQA 24 q / 8 kv heads x 128 | 8 q / 2 kv heads x 64 |
| Attention span | sliding window 1024, full attention in the last layer of each block (L5, L11, L17, L23) | full attention everywhere |
| MoE | 128 experts, top-8, width 1152 | 32 experts, top-4, width 256 |
| Loop | gated (message gates rank 64), passes restart from the prelude | plain loop (default) or gated |
| Extras | logit softcap 30, untied embeddings, separate KV cache per pass, 3-layer MTP drafter | same softcaps and untied embeddings; no MTP drafter |

Per layer of Inkling 2 Mini (computed from the dimensions above, ignoring
norms, convs, router and mix queries):

24 stored layers (one layer = attention + MoE), 48 layer runs per token
(6 + 12 x 3 + 6).

| Group | Layers | Block | Runs / token | Attention span | Attention per layer | MoE per layer, stored (used / token) |
| --- | --- | --- | --- | --- | --- | --- |
| prelude | L0-L5 (6 layers) | 0 | 1 | window 1024 in L0-L4, full in L5 | ~26M | ~1.02B (~64M) |
| core | L6-L11 (6 layers) | 1 | 3 | window 1024 in L6-L10, full in L11 | ~26M | ~1.02B (~64M) |
| core | L12-L17 (6 layers) | 2 | 3 | window 1024 in L12-L16, full in L17 | ~26M | ~1.02B (~64M) |
| coda | L18-L23 (6 layers) | 3 | 1 | window 1024 in L18-L22, full in L23 | ~26M | ~1.02B (~64M) |

Attention ~26M = Q, output gate and output (3 x 2304 x 3072) plus K and V
(2 x 2304 x 1024). One expert = 2304 x 2 x 1152 + 1152 x 2304 = 8.0M.
24 layers x (26M + 1.02B) = ~25B; the rest of the 26.4B is the embedding and
LM head.

Our L flavor (`1.4B-A230M`) copies this layer layout (6 / 12 / 6, blocks of 6)
at width 768, with full attention everywhere and 64 experts top-8.

## Per layer (S plain loop, FineWeb-Edu vocab 49,152)

Measured on the built model. Every layer has the same weights shape; they
differ in where they sit and what their input mixes can read (section 3).

| Layer | Group | Block | Runs / token | Attention | MoE stored (used / token) | Router | Input mix can read |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L0 | prelude | 0 (start) | 1 | 1.01M | 12.6M (1.57M) | 16k | embedding only |
| L1 | prelude | 0 | 1 | 1.01M | 12.6M (1.57M) | 16k | `e`, block 0 so far |
| L2 | core | 1 (start) | 3 | 1.01M | 12.6M (1.57M) | 16k | `e`, pass input |
| L3 | core | 1 | 3 | 1.01M | 12.6M (1.57M) | 16k | `e`, pass input, block 1 so far |
| L4 | core | 2 (start) | 3 | 1.01M | 12.6M (1.57M) | 16k | `e`, pass input, block 1 |
| L5 | core | 2 | 3 | 1.01M | 12.6M (1.57M) | 16k | `e`, pass input, block 1, block 2 so far |
| L6 | coda | 3 (start) | 1 | 1.01M | 12.6M (1.57M) | 16k | `e`, pass-3 input, pass-3 blocks 1-2 |
| L7 | coda | 3 | 1 | 1.01M | 12.6M (1.57M) | 16k | as L6, plus block 3 so far |

- Pass input: the prelude output in pass 1, the previous pass's output in
  passes 2 and 3 (section 7b). Passes 2 and 3 do not see the prelude output.
- Each layer also has ~2k mix-query and ~6k norm and conv parameters.
- Embedding 25.2M and LM head 25.2M (49,152 x 512, not tied).
- Totals: 159M stored, 71M active per token. With the Interplay vocab (1,536)
  the embedding and head are 0.8M each: 111M stored, 22M active.

Size of S (measured on the built model, vocab 1536): **113M total (25M active,
47M compute per token)** for the looped model, **111M total (22M active)** for
the baseline. "Compute" counts every core pass and excludes the embedding
lookup.

`B` = batch size, `T` = sequence length (2048), `d` = 512.

Everything here follows the Inkling 2 Mini code
(`transformers/models/inkling2_loop/modeling_inkling2_loop.py`) except one
choice of ours: **all layers use full attention** (Inkling uses a 1024-token
sliding window in 5 of every 6 layers; at 2048 context that buys little).

Contents:

1. Whole model
2. One layer
3. Attention residuals (how every sublayer builds its input)
4. The gates in Inkling
5. Messages between core passes
6. How core layers differ from prelude / coda layers
7. Walk-through: what is on the stack, layer by layer (gated loop)
7b. Walk-through: the plain loop (default)
7c. Ablation: parallel core blocks (depth vs width)
8. How it is trained
9. Summary per group

---

## 1. Whole model

```
token ids                                                  [B, T]
   │
   ▼
┌──────────────────────────────────────────────┐
│ Embedding 1536 × 512  +  RMSNorm   = e       │           [B, T, 512]
└──────────────────────────────────────────────┘
   │
   ▼
╔══════════════════ PRELUDE (run once) ═══════════════════╗
║  L0  [Attention + MoE]                                  ║
║  L1  [Attention + MoE]                                  ║
╚═════════════════════════════════════════════════════════╝
   │  h_pre                                                [B, T, 512]
   │  (saved: every core pass starts from it)
   ▼
╔════════════ CORE (same 4 layers, run 3 times) ══════════╗
║                                                         ║
║  pass 1:  h_pre ─► L2 ─► L3 ─► L4 ─► L5                 ║
║                          (c1)        (c2)               ║
║                            └──messages──┘               ║
║                                  ▼                      ║
║  pass 2:  h_pre ─► L2 ─► L3 ─► L4 ─► L5                 ║
║                          (c1)        (c2)               ║
║                            └──messages──┘               ║
║                                  ▼                      ║
║  pass 3:  h_pre ─► L2 ─► L3 ─► L4 ─► L5 ─► out          ║
║                                                         ║
║  L2..L5 = the SAME weights in every pass                ║
╚═════════════════════════════════════════════════════════╝
   │
   ▼
╔═══════════════════ CODA (run once) ═════════════════════╗
║  L6  [Attention + MoE]                                  ║
║  L7  [Attention + MoE]                                  ║
╚═════════════════════════════════════════════════════════╝
   │
   ▼
┌──────────────────────────────────────────────┐
│ final attention-residual mix over the stack  │           [B, T, 512]
│ RMSNorm                                      │
│ LM head 512 → 1536 (not tied)                │           [B, T, 1536]
└──────────────────────────────────────────────┘
```

- 8 stored layers, 16 layer runs per token (2 + 4×3 + 2).
- Every layer has attention and an MoE. There are no dense FFN layers.
- `c1`, `c2` = the outputs of the two core blocks (L2–L3 and L4–L5) in a pass.
  They are what the next pass reads its messages from (section 5).
- The baseline is the same picture with only pass 1 and no messages.

---

## 2. One layer

All 8 layers have this structure. Core layers in passes 2–3 add the parts
marked `[loop]` (section 5).

```
x  (layer input)                                           [B, T, 512]
│
├────────────────────── ATTENTION SUBLAYER ───────────────────────────────
│  a_q, a_k, a_v = AttnRes_attn(stack, x)   3 learned mixes, section 3
│                                         (L0 has none: a_q = a_k = a_v = x)
│  [loop] a_q = MsgGate_q(a_q, msg_q)   a_k = MsgGate_k(a_k, msg_k)
│         a_v = MsgGate_v(a_v, msg_v)
│
│  Q = Wq · RMSNorm(a_q)    512 → 8 heads × 64             [B, T, 8, 64]
│  K = conv4(Wk · RMSNorm(a_k))  512 → 2 heads × 64        [B, T, 2, 64]
│  V = conv4(Wv · RMSNorm(a_v))  512 → 2 heads × 64        [B, T, 2, 64]
│      (GQA: 4 query heads share each key/value head)
│  Q, K: L2-clipped;  V: RMS-normalized (no gain)
│
│  scores = Q·Kᵀ/√64 + relative_position_bias              [B, 8, T, T]
│  sink   = Wsink · RMSNorm(a_q)     512 → 8, one extra logit per head and token
│  probs  = softmax over [causal(scores), sink], sink column dropped
│  o      = probs · V                                      [B, T, 512]
│
│  o = o ⊙ sigmoid(Wgate · RMSNorm(a_q)) output gate, section 4   [B, T, 512]
│  o = conv4(Wo · o)                     512 → 512          [B, T, 512]
│  (residual update, section 3)
│
├────────────────────── MoE SUBLAYER ─────────────────────────────────────
│  m = AttnRes_mlp(stack, current)       learned mix, section 3
│  [loop] m = MsgGate_mlp(m, msg_mlp)
│  m = RMSNorm(m)                                          [B, T, 512]
│
│  router:  s = sigmoid(Wr · m)          512 → 32 scores    [B, T, 32]
│           choose top-4 experts by (s + balance_bias)
│           weights = s_chosen / Σ s_chosen × route_scale
│
│      ┌──────────┐ ┌──────────┐        ┌──────────┐
│      │ expert 0 │ │ expert 1 │  ....  │ expert 31│   32 stored, 4 used per token
│      └──────────┘ └──────────┘        └──────────┘
│  expert e (SwiGLU):  gate, up = W1ₑ·m   512 → 2 × 256
│                      h = softcap₄(gate) ⊙ σ(gate) ⊙ softcap₂₅(up)
│                      out = W2ₑ · h       256 → 512
│  moe = Σ over the 4 chosen experts of weightₑ · outₑ      [B, T, 512]
│  moe = conv4(moe)
│  (residual update, section 3)
▼
layer output                                               [B, T, 512]
```

- `conv4` = causal depthwise convolution over time, kernel 4 (each channel
  mixes itself with the previous 3 tokens). On K and V the taps are a
  per-channel weight plus a per-token, per-head weight projected from the
  input (`a_k` / `a_v`). Taps never reach into the previous packed document.
- `relative_position_bias`: a learned bias that depends on the distance
  between query and key (up to 1024 back), plus a log-length scaling of Q.
  There is no RoPE.
- `balance_bias`: one number per expert, only used to pick the top-4, not in
  the weights. It keeps experts evenly loaded without an aux loss (section 8).
- Per-layer parameters (S): attention 1.0M (Q, K, V, output gate, output,
  rel-pos, sink, conv projections), MoE 12.6M stored (32 × 0.39M) of which
  1.6M used per token, router 16k.

---

## 3. Attention residuals

### Ordinary residual stream (what this replaces)

In a standard transformer each sublayer reads the running sum and adds to it:

```
x₀ = embedding
x₁ = x₀ + attn₀(x₀)
x₂ = x₁ + mlp₀(x₁)
...
```

Every sublayer sees the same kind of input: the sum of everything so far, with
fixed weight 1 for every earlier contribution.

### Inkling's version

Layers are grouped into blocks (Inkling: 6 layers; our S: 2 layers, so the
blocks are (L0,L1) (L2,L3) (L4,L5) (L6,L7)).

- Inside a block, the residual works as usual: a running sum called the
  **partial** state `p`.
- At the start of each new block, the finished state is **pushed onto a
  stack**, and the partial sum **restarts** from the new sublayer's output.
- Every sublayer (both attention and MoE, in every layer) builds its input as
  a **learned, per-token weighted average** of everything on the stack plus
  the current partial state.

```
stack = [ s₁, s₂, ..., s_n ]            finished block states, each [B, T, 512]
p                                       current partial state,    [B, T, 512]

candidates = [ RMSNorm(s₁), ..., RMSNorm(s_n), RMSNorm(p) ]       n + 1 vectors per token

score_j  = (q · candidate_j) / √512     q: ONE learned vector [512] for this sublayer
w_j      = softmax_j(score_j)           weights sum to 1, separately for every token
input    = Σ_j w_j · candidate_j        [B, T, 512]
```

So it is a tiny attention where:

- the **query** is a fixed learned vector `q` (not computed from the token),
- the **keys and values** are the normalized stacked states of the same token,
- it runs independently at every position (no mixing across tokens).

### What is learned, and how

| Parameter | Shape | Count per layer | Learned by |
| --- | --- | --- | --- |
| `q` for the attention inputs | [3, 512] | 3: one each for the Q, K and V inputs (layer 0 has none: nothing on the stack yet) | backprop, like any weight |
| `q` for the MoE input | [512] | 1 | backprop |
| `q` for the final output (model level) | [512] | 1 in total | backprop |

- All queries start at **zero**, so every score is 0 and the softmax gives
  **equal weights**: at initialization each sublayer reads the plain average
  of the stacked states.
- During training each `q` learns which kind of state that sublayer prefers.
  Because the score is `q · state_j`, the weights still change from token to
  token: a token whose block-2 state points along `q` will put more weight on
  block 2.
- The states are RMS-normalized before mixing, so the mix does not depend on
  their scale, only on their direction.

### Example: the MoE input of L3 in pass 1

```
stack:     [ e (embedding), h_pre ]
partial:   p = attn₂ + mlp₂ + attn₃     (sum of L2–L3 outputs so far)

w = softmax( q₃ᵐˡᵖ · [ n(e), n(h_pre), n(p) ] / √512 )            3 weights per token
MoE input = w₁·n(e) + w₂·n(h_pre) + w₃·n(p)
```

L3's MoE can choose, per token, how much to look at the raw token, at the
prelude result, and at what the core has computed so far in this block.

---

## 4. The gates in Inkling

Inkling has three kinds of gate. Only the message gates are specific to the
loop.

### 4a. Attention output gate (every layer)

After attention, before the output projection:

```
o = attention output                           [B, T, 512]
gate = sigmoid( Wgate · RMSNorm(a_q) )         Wgate: 512 → 512,  a_q = the layer's query input
o = o ⊙ gate                                   elementwise, each value in (0, 1)
o = Wo · o
```

Each token decides, per channel, how much of what it attended to it lets
through. It can shut attention off for a token (gate ≈ 0), which is one of the
reasons attention sinks / "attend to nothing" tricks are needed less. Cost:
one extra 512 × 512 matrix per layer (0.26M in S).

The relative-position bias and the attention sink also read the query input
`a_q`, so in core passes 2–3 they see the message-gated query input too.

### 4b. Router (every layer)

The router is also a gate: `sigmoid(Wr · m)` gives a score per expert, the
top-4 are used and their scores become the mixing weights (section 2).

### 4c. Message gates (core layers, passes 2–3)

Each core layer has 4 of them: for its Q input, K input, V input and MoE
input. Each one mixes a message from the previous pass into the layer's own
input `h`:

```
h    [B,T,512] ─RMSNorm─┐
                        ├─ concat  [B,T,1024] ─► down (1024 → 64) = z   [B,T,64]
msg  [B,T,512] ─RMSNorm─┘

f = tanh( W_f · z )        64 → 512     "forget":  how much of h to remove
g = tanh( W_g · z )        64 → 512     "message": how much of msg to add

h' = (1 − f) ⊙ h  +  g ⊙ msg                                   [B,T,512]
```

- `f` and `g` are vectors, computed per token and per channel from **both**
  `h` and `msg`. They are not fixed scalars.
- `tanh` keeps them in (−1, 1): a channel can keep `h`, remove it, amplify it
  (f < 0), add the message, or subtract it.
- The bottleneck of 64 keeps it cheap: 256·d parameters per gate, 1024·d per
  core layer (0.52M in S).
- `W_f` and `W_g` are kept in fp32 in Inkling.

---

## 5. Messages between core passes

### Where a message comes from

At the end of pass `p − 1` the core has produced two block states (in S):

```
c1 = output of block (L2, L3)        [B, T, 512]
c2 = output of block (L4, L5)        [B, T, 512]   (the pass's final output)
```

The model has a set of **message queries**: shape `[4 core layers, 4, 512]`,
i.e. for each core layer one query for Q, one for K, one for V, one for MoE.
They work exactly like the attention-residual queries of section 3, but over
the previous pass's states:

```
for core layer i, kind k ∈ {q, k, v, mlp}:
    w        = softmax( query[i, k] · [ n(c1), n(c2) ] / √512 )
    msg[i,k] = w₁ · n(c1) + w₂ · n(c2)                      [B, T, 512]
```

So each core layer picks its own mix of "middle of the previous pass" and
"end of the previous pass", separately for Q, K, V and MoE. It does **not**
receive the previous pass's activation of the same layer.

### Two inputs per core layer from pass 2 on

```
pass 1:   a_q, a_k, a_v = AttnRes(stack, ·)                  (input of the layer)

pass ≥ 2: a_q, a_k, a_v = AttnRes(stack, ·)  ── built from h_pre, like pass 1
          message = from previous pass's c1, c2
          Q input = MsgGate_q(a_q, msg_q)
          K input = MsgGate_k(a_k, msg_k)
          V input = MsgGate_v(a_v, msg_v)
          MoE input = MsgGate_mlp(AttnRes(...), msg_mlp)
```

Each pass restarts from `h_pre` and the prelude's stack. The previous pass
enters **only** through the messages: its states are not on the stack, and
attention never looks at another pass's keys and values.

---

## 6. How core layers differ from prelude / coda layers

| | Prelude / coda (L0, L1, L6, L7) | Core (L2–L5), pass 1 | Core (L2–L5), passes 2–3 |
| --- | --- | --- | --- |
| Input | attention-residual mix | attention-residual mix | attention-residual mix, then message gates |
| Q, K, V computed from | three mixes (L0: the embedding) | three mixes | three mixes, **each through its own gate** |
| Attention | GQA 8 q / 2 kv heads × 64, full | same | same weights; only this pass's K/V |
| Output gate | yes | yes | yes (same weights) |
| MoE | 32 experts, top-4 | same | **same experts and router** |
| MoE input | mix → norm | mix → norm | mix → **gate_mlp** → norm |
| Extra weights | none | none (gates unused) | 4 message gates + 4 message queries |

Attention and MoE are unchanged inside the core. Only how their inputs are
built changes in passes 2–3.

---

## 7. Walk-through: what is on the stack

S, block size 2. `p` is the partial state, `n()` is RMSNorm.

| Step | Stack before | Attention input mixes | After the layer |
| --- | --- | --- | --- |
| L0 | `[]` | (nothing to mix: reads `e` directly) | push `e`; `p = attn₀ + mlp₀` |
| L1 | `[e]` | `e, p` | `p = p + attn₁ + mlp₁` = **h_pre** |
| **pass 1** | | | |
| L2 | `[e]` | `e, h_pre` | push `h_pre`; `p = attn₂ + mlp₂` |
| L3 | `[e, h_pre]` | `e, h_pre, p` | `p += attn₃ + mlp₃` = **c1** |
| L4 | `[e, h_pre]` | `e, h_pre, c1` | push `c1`; `p = attn₄ + mlp₄` |
| L5 | `[e, h_pre, c1]` | `e, h_pre, c1, p` | `p += attn₅ + mlp₅` = **c2** |
| **pass 2** | reset to `[e]`, `p = h_pre` | messages from pass 1's `c1, c2` | |
| L2–L5 | as in pass 1 | as in pass 1, then message gates | new `c1, c2` |
| **pass 3** | reset to `[e]`, `p = h_pre` | messages from pass 2's `c1, c2` | |
| L2–L5 | as in pass 1 | as in pass 1, then message gates | new `c1, c2` |
| **coda** | `[e, h_pre, c1]` (pass 3) | | |
| L6 | | `e, h_pre, c1, c2` | push `c2`; `p = attn₆ + mlp₆` |
| L7 | `[e, h_pre, c1, c2]` | `e, h_pre, c1, c2, p` | `p += attn₇ + mlp₇` |
| final | | `e, h_pre, c1, c2, p` | RMSNorm → LM head |

(The MoE input of each layer mixes the same stack plus the partial state
after that layer's attention.)

---

## 7b. Walk-through: the plain loop (default)

No message gates. Each pass starts from the previous pass's output with the
stack reset to `[e]`, so the stack never grows with the number of passes.

| Step | Stack before | Attention input mixes | After the layer |
| --- | --- | --- | --- |
| L0 | `[]` | (reads `e` directly) | push `e`; `p = attn0 + mlp0` |
| L1 | `[e]` | `e, p` | `p += attn1 + mlp1` = **h_pre** |
| **pass 1** | | | |
| L2 | `[e]` | `e, h_pre` | push `h_pre`; `p = attn2 + mlp2` |
| L3 | `[e, h_pre]` | `e, h_pre, p` | `p += attn3 + mlp3` = **c1** |
| L4 | `[e, h_pre]` | `e, h_pre, c1` | push `c1`; `p = attn4 + mlp4` |
| L5 | `[e, h_pre, c1]` | `e, h_pre, c1, p` | `p += attn5 + mlp5` = **c2 (pass 1)** |
| **pass 2** | reset to `[e]`, `p = c2 (pass 1)` | | |
| L2 | `[e]` | `e, c2 (pass 1)` | push `c2 (pass 1)`; `p = attn2 + mlp2` |
| L3-L5 | as in pass 1, with `c2 (pass 1)` in place of `h_pre` | | new `c1`, **c2 (pass 2)** |
| **pass 3** | reset to `[e]`, `p = c2 (pass 2)` | | |
| L2-L5 | as in pass 2, with `c2 (pass 2)` in place of `c2 (pass 1)` | | new `c1`, **c2 (pass 3)** |
| **coda** | `[e, c2 (pass 2), c1 (pass 3)]` | | |
| L6 | | `e, c2 (pass 2), c1, c2 (pass 3)` | push `c2 (pass 3)`; `p = attn6 + mlp6` |
| L7 | `[e, c2 (pass 2), c1, c2 (pass 3)]` | the stack and `p` | `p += attn7 + mlp7` |
| final | | the stack and `p` | RMSNorm -> LM head |

So `h_pre` reaches passes 2 and 3 only through pass 1's output, and the coda
sees the input and blocks of pass 3 only. Every pass attends with its own
K/V (computed from that pass's mixes); nothing from earlier passes' K/V is
reused.

---

## 7c. Ablation: parallel core blocks (depth vs width)

`parallel_core_blocks=True` (launch file: `model = {"parallel_core_blocks": True}`),
plain loop only. The core's blocks run side by side instead of one after the
other. Same weights and FLOPs plus one learned query, but each pass is one
block deep instead of two.

```
sequential (default):  pass input -> block 1 -> block 2 -> pass output

parallel:              pass input -> block 1 -> b1 -+
                       pass input -> block 2 -> b2 -+-> mix(b1, b2) -> pass output
```

- Both blocks start from the same stack: `[e, pass input]`. Block 2 does not
  see block 1.
- `b1` and `b2` are pushed onto the stack as separate entries, so the coda and
  the final output can weight each one with their own learned mixes.
- The pass output (the next pass's input, and the coda's partial state) is a
  learned attention-residual mix of `b1, b2` (one query, zero-init: the plain
  average of the normed outputs at the start).

Coda stack after pass 3: `[e, c2 (pass 2), b1 (pass 3), b2 (pass 3)]`, then
L6 pushes the pass-3 output.

---

## 8. How it is trained

- One forward runs all 3 passes unrolled; the loss is next-token
  cross-entropy at the end, as usual.
- Backprop flows through all 3 passes. Each core weight is one tensor used 3
  times, so its gradient is the **sum of its gradients from the 3 passes**.
- The attention-residual queries, message queries, gate projections and
  router are ordinary parameters updated in the same optimizer step.
- The expert balance bias is a buffer, not a gradient-trained weight. The
  released code only loads it; how Inkling updated it during training is not
  published. We will use the DeepSeek-V3 rule: after each step, raise it for
  experts that got too few tokens and lower it for those that got too many.
- Activation memory grows with the 16 layer runs, not the 8 stored layers.

---

## 9. Summary per group (S)

| Group | Layers | Runs per token | MoEs run per token | Stored params |
| --- | --- | --- | --- | --- |
| Prelude | L0–L1 | 2 | 2 | ~27M |
| Core | L2–L5 | 12 (4 × 3) | 12 | ~56M (incl. gates) |
| Coda | L6–L7 | 2 | 2 | ~27M |
| Embedding + LM head | | | | 1.6M |
| Total | 8 | 16 | 16 | **113M total (25M active, 47M compute/token)** |
