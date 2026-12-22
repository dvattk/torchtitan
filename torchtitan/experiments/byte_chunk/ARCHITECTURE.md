# Byte-chunk model (MTP version)

One main-model step writes the next big chunk: how many bytes, and which bytes.

`L` = bytes (8192), `C1` = small chunks, `C2` = big chunks, `D` = width (512), `N` = max bytes written per step (64).

```
            bytes [L]
                |
   1. BYTE EMBEDDING
                |  [L, D]
   2. ENCODER 1 ---------------------------------+
                |  E1 [L, D]                     : SKIP 1
   3. CHUNK 1 (cut + pool)                       :
                |  [C1, D]                       :
   4. ENCODER 2 --------------------+            :
                |  E2 [C1, D]       : SKIP 2     :
   5. CHUNK 2 (cut + pool)          :            :
                |  [C2, D]          :            :
   6. MAIN MODEL                    :            :
                |  Z [C2, D]        :            :
   7. MIX  <------------------------+------------+
                |  h [C2, D]
   8. OUTPUT:  how many bytes  +  which bytes
```

## Math

```
Block(x):  x = x + Attn(RMSNorm(x));  x = x + MLP(RMSNorm(x))

READ:
    x  = Emb[b]                                              [L, D]
    E1 = Encoder1(x)                                         [L, D]
    cut where (1 - cos(E1_t Wq, E1_{t-1} Wk)) / 2 > 0.5
    y_j = mean(E1 in small chunk j)                          [C1, D]
    E2 = Encoder2(y)                                         [C1, D]
    same cut on E2;  m_k = mean(E2 in big chunk k)           [C2, D]
    Z  = Main(m)                                             [C2, D]

MIX (row k has read big chunks 1..k, writes big chunk k+1):
    h[k] = Z[k] + E2[last small chunk of k] + E1[last byte of k]      [C2, D]

OUTPUT:
    P_n[k]       = softmax( h[k] Wn )                        [C2, N]         how many bytes
    g[k, a]      = Block( h[k] + Slot[a] )     a = 1..N      [C2, N, D]
    P_byte[k, a] = softmax( g[k, a] U )                      [C2, N, 256]    which byte

LOSS:
    - log P_n[k][true number of bytes in big chunk k+1]
    - log P_byte[k, a][true byte a of big chunk k+1]         for a <= true number
    + ratio losses
```

## Inference math

Input: prompt bytes `x_1 .. x_t`. One step writes one big chunk (`n` bytes).

```
BLOCK WITH CACHE (one new row q, old rows kept in the cache):
    Block(q; cache):
        a = RMSNorm(q)
        cache.K = [cache.K ; a Wk]       cache.V = [cache.V ; a Wv]
        q = q + softmax( (a Wq) cache.K^T / sqrt(d) ) cache.V Wo
        q = q + MLP( RMSNorm(q) )
        return q
    Three caches: cache1 (Encoder1, one row per byte), cache2 (Encoder2, one row per
    small chunk), cacheM (Main, one row per big chunk).

PREFILL (once, on the prompt):
    run READ on x_1 .. x_t  ->  fills cache1, cache2, cacheM
    k = number of big chunks in the prompt
    h = Z[k] + E2[last small chunk] + E1[t]                          [D]

STEP (writes big chunk k+1):

  1. how many bytes
        n = argmax softmax( h Wn )                                   1 <= n <= N

  2. which bytes (all n at once)
        g_a = h + Slot[a]                      a = 1..n              [n, D]
        g   = Block(g)                         the n rows attend to each other
        x_{t+a} ~ softmax( g_a U )             a = 1..n              n new bytes

  3. read the new bytes back (bytes level)
        e1_{t+a} = Encoder1( Emb[x_{t+a}] ; cache1 )     a = 1..n    [n, D]

  4. cut them into small chunks
        p_{t+a} = ( 1 - cos( e1_{t+a} Wq , e1_{t+a-1} Wk ) ) / 2
        a new small chunk starts at t+1, and wherever p > 0.5
        y_j = mean( e1 over the bytes of new small chunk j )         [c, D]   c = new small chunks

  5. read the small chunks (chunk level)
        e2_j = Encoder2( y_j ; cache2 )        j = 1..c              [c, D]

  6. one vector for the whole new big chunk
        m = mean( e2_1 .. e2_c )                                     [D]

  7. main model, one row
        z = Main( m ; cacheM )                                       [D]

  8. next plan
        h = z + e2_c + e1_{t+n}                                      [D]
        t = t + n ;  k = k + 1 ;  go to 1
```

Cost per step: Main runs 1 row, Encoder2 runs `c` rows (~3), Encoder1 and the output block run `n` rows (~13).

In training the big-chunk ends come from the cutter on `E2`; in inference they come from `n`.

## What the code adds to the math above

- Two chunkers to choose from at each level (`cutter1`, `cutter2` in `ByteChunkConfig`):
  `sigmoid`: `p_i = sigmoid(e_i w + b)`; `cosine`: `p_i = (1 - cos(e_i Wq, e_{i-1} Wk)) / 2`.
  `p_i > 0.5` closes the chunk after row `i`; a chunk is also closed at its max size (16 bytes, 4 small chunks).
- Gradient through the hard cut: in the chunk mean each row is weighted by `1 + c - c.detach()`,
  `c = p_i` if row `i` closed a chunk, else `1 - p_i`. The ratio loss acts on the mean of `p`.
- Mix: `h = RMSNorm(Z) + skip2(E2[last small chunk]) + skip1(E1[last byte])`, `skip1`, `skip2` linear.
- A learned start vector writes the first big chunk; row `k` of the plans writes big chunk `k + 1`.
- The length target is the length the chunker gave the next big chunk; the last chunk of a sequence is not scored.
- Training writes chunks in groups of similar length (1, 2, 3-4, 5-8, ...) to limit padding.

## Files

- `model.py`: the model, its loss and the cached inference loop (`generate`).
- `train.py`: training loop (one GPU, or one per rank under torchrun), resume, wandb.
- `prepare_bytes.py`: FineWeb-Edu pages as raw bytes.
- `tests/test_model.py`: gradients reach every parameter, no peeking, inference = training, generation.
