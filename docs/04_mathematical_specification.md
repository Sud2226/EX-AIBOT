# 4. Mathematical architecture specification (as implemented)

Notation: B is batch size, L the segment length (64), S the segments per sample (4), D = d_model
(128), K the memory slots (16), V the vocabulary size (8,192). A document is split into
consecutive segments x^(1..S) of L tokens. Source files: `src/novarq/architecture/`.

## 4.1 Shared decoder (all models)

For segment s with tokens x_1..x_L (positions restart at 0 in every segment):

```
h^0_t = E[x_t] + P[t]                                    E ∈ R^{V×D}, P ∈ R^{L×D}
h^l   = h^{l-1} + MHA_causal(LN(h^{l-1}))                 (pre-norm block l = 1..N)
h^l   = h^l + W_2 GELU(W_1 LN(h^l))                       W_1 ∈ R^{D×4D}
logits_t = LN_f(h^N_t) E^T                               (tied output projection)
loss = mean over valid t of −log softmax(logits_t)[x_{t+1}]
```

Causal attention is restricted to the current segment. **Model A (baseline)** is exactly this
model, so it has no access to any earlier segment.

## 4.2 Memory read (Models B and C)

The memory M_{s−1} ∈ [−1, 1]^{K×D} is carried from the previous segment. After block r
(r = N for Model B, r = 2 of 4 for Model C / RIM-1):

```
H     = h^r                                  (L×D)
Ĥ     = LN_q(H)
Q     = Ĥ W_q,  K_m = M_{s−1} W_k,  V_m = M_{s−1} W_v           (heads: split D into h parts)
A     = softmax(Q K_m^T / sqrt(d_k))         (L×K, row-stochastic)
R     = A V_m
G     = sigmoid([Ĥ ; R] W_g + b_g)           (L×D, per-dimension fusion gate)
Z     = LN_z(H + G ⊙ (R W_o))
```

Z replaces h^r and continues through the remaining blocks (Model C) or goes straight to the
prediction head LN_f + E^T (Model B). This follows the directive's equations, with one documented
deviation: queries and the gate input use the normalised Ĥ rather than the raw residual stream.
This is standard pre-norm practice. The raw residual stream's scale grows with depth, which would
make the fusion gate depend on layer depth.

## 4.3 Memory write

The write runs **after** segment s has produced its predictions, and uses the final normalised
hidden states H^f = LN_f(h^N). Let m ∈ {0,1}^L mark valid (non-padding) tokens.

```
Q^w = M_{s−1} W^w_q,   K^w = H^f W^w_k,   V^w = H^f W^w_v
P   = softmax_t( Q^w (K^w)^T / sqrt(D) + log m )      (K×L: each slot pools over valid tokens)
U   = tanh(P V^w)                                     (candidate slots, U ∈ [−1,1]^{K×D})
g   = sigmoid([M_{s−1} ; U] W_u + b_u) · 1[any(m)]    (write gate, K×D; b_u initialised to −1)
M_s = (1 − g) ⊙ M_{s−1} + g ⊙ U
```

Initial and reset state: M_0 = tanh(θ_0), where θ_0 ∈ R^{K×D} is learned.

**Properties (each verified by a unit test):**

1. *Bounded:* M_0 ∈ [−1,1] and U ∈ [−1,1]. M_s is an element-wise convex combination, so
   ‖M_s‖_∞ ≤ 1 for every s by induction. Capacity is a constant K·D floats per sequence
   (2,048 floats = 8 KB in fp32 for RIM-0).
2. *Preservation:* where g → 0, M_s = M_{s−1} exactly. The negative bias b_u makes writes
   conservative at initialisation. An optional auxiliary loss λ·mean(g) penalises unnecessary
   writes; λ = 0 in RIM-0.
3. *No padding influence:* masked tokens get −∞ scores, and fully padded segments get g = 0, so
   memory is unchanged.
4. *Causality:* M_{s−1} is a function of segments < s only. Within segment s every token reads
   the same M_{s−1}, and attention is causal, so logit_t depends only on x_{≤t}. Test:
   `test_causality_future_tokens_do_not_change_past`.
5. *Document isolation:* each training sample is exactly one document (or one chunk of a long
   document) and starts from M_0. Batch rows never interact. `reset(state, mask)` restores rows
   to M_0 at inference time.

Training uses full backpropagation through time across the S = 4 segments of a sample. Memory
does not cross sample boundaries. For a document longer than S·L tokens, the memory therefore
resets every S segments; this horizon is a documented limitation.

## 4.4 Bounded adaptive computation (optional, Model C ablation)

A shared refinement block F is applied after the main blocks (and the memory read):

```
x_0 = h;  for n = 1..N_max:  x_n = F(x_{n−1});  λ_n = sigmoid(w^T LN(x_n) + b)   (λ_n := 0 if n < N_min)
N_t = min{ n : Σ_{i≤n} λ_{i,t} ≥ 1 − ε } ∧ N_max ;   R_t = 1 − Σ_{i<N_t} λ_{i,t}
y_t = Σ_{n<N_t} λ_{n,t} x_{n,t} + R_t x_{N_t,t} ;     loss += τ · mean_t(N_t + R_t)
```

The loop stops early once every token has halted. N_min, N_max and ε are configuration values,
and an inference-time cap can override N_max. This is Graves' ACT (arXiv:1603.08983) applied
over depth, as in Universal Transformers (arXiv:1807.03819).

## 4.5 Parameter accounting (RIM-0, V = 8,192, D = 128, d_ff = 512)

| component | parameters |
|---|---|
| token embedding (tied with output) | 1,048,576 |
| position embedding (L = 64) | 8,192 |
| one transformer block | 197,120 |
| memory module (read 4D² + gate 2D²+D, write 3D² + gate 2D²+D, M_0 KD, 2 LN) | 183,040 |
| final LN | 256 |

* Model A: 5 blocks gives **2,042,624** parameters.
* Model B / C: 4 blocks + memory gives **2,028,544** (−0.69% vs A).
* Model C + ACT: 3 blocks + memory + shared ACT block + halting unit gives **2,028,929**.

The parameter-matching test asserts that the difference stays below 5%.

## 4.6 Hypotheses (pre-registered in `docs/10_evaluation_methodology.md`)

* **H1 (memory utility):** on the cross-segment recall suite, the exact-match accuracy of B and C
  exceeds A's by ≥ 0.20 absolute. A cannot see the fact, so A ≈ chance (0.001).
* **H2 (no LM cost):** validation LM cross-entropy of B and C is no worse than A + 0.03 nats.
* **H3 (read depth):** C (read after block 2) ≥ B (read after the last block) on cross-segment
  recall. This is exploratory.
* **H4 (ACT):** C + ACT ≥ C on recall and LM loss at matched parameters. This is exploratory.
