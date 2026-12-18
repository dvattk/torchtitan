# Reference

## Inkling 2 Mini (Thinking Machines)

Sources: `config.json` of `thinkingmachines/Inkling-2-Mini` on Hugging Face and
`transformers/models/inkling2_loop/modeling_inkling2_loop.py`.

| Item | Value |
| --- | --- |
| Params | 26.4B total, 3.4B active, ~5.4B effective per token |
| Width | 2304 |
| Layers | 24 stored: prelude 0–5, core 6–17 (×3 passes, shared weights), coda 18–23 |
| Loop | `num_passes=3`, fixed; passes 2–3 restart from prelude output; message gates rank 64 |
| Attention | GQA 24 q / 8 kv heads, head dim 128; sliding window 1024 except layers 5, 11, 17, 23 (full) |
| Position | learned relative-position bias (`d_rel` 16, extent 1024), log length scaling; no RoPE |
| Attention extras | short conv (k=4) on K and V, sigmoid output gate, learned sink, L2 clip on Q/K, RMS norm on V |
| Residual | attention residuals over blocks of 6 layers |
| MoE | every layer; 128 experts, top-8, width 1152, no shared expert; sigmoid router + bias, scale 8; softcapped SwiGLU (gate 4, up 25) |
| Other | logit softcap 30, embeddings not tied, separate KV cache per pass, 3-layer MTP drafter |

Message gate (from the modeling code):

```python
g = down_proj(cat([rmsnorm(h), rmsnorm(msg)]))      # 2d -> 64
f = tanh(forget_gate_proj(g)); m = tanh(message_gate_proj(g))   # 64 -> d
h = (1 - f) * h + m * msg
```

## Interplay paper (arXiv 2512.07783)

- Model: dense Qwen2.5-style, ~100M (12 layers, d=768, FFN 3072, 12 heads, 2 kv heads), vocab 2,200, context 2,048. Only this size.
- Pretraining: 10B tokens (100× params), op 2–10 mix 20% op2–4 / 30% op5–7 / 50% op8–10, LR 2e-4 cosine to 3e-5, 5% warmup, wd 0.1, batch 512k tokens.
- Midtraining: 1B tokens, 20% op2–10 + 80% op11–14, LR 1e-4.
- RL: GRPO, batch 1024, 200 steps (~200k samples), LR 1e-6, KL 1e-3, max response 1024.
- Eval: in-distribution op2–10, edge op11–14, hard op15–20; strict process-verified pass@k.

## Data

Downloaded to `/mnt/erl/data/raw/interplay/`:

- `composition/train/<op>/op<op>_shard<k>_1B.jsonl`: pretraining (op 2–20)
- `composition/heldout/op<op>-50k.jsonl`: midtraining and RL
- `composition/{val,test}/`: evaluation
- `context/<template>/{train,heldout,val,test}/`: contextual-generalization variant
