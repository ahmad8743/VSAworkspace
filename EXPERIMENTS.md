# VSA sequence mixers: semester report experiments (revised)

## Objective
On Zoology's MQAR task, separate two questions that the original plan mixed together:

1. **Retrieval:** given the right key–value associations, how well do softmax attention, HRR binding and blockwise octonion binding retrieve, and how does that scale with dimension `d` and association load `M`?
2. **Association construction:** can a model find *which* positions are keys, values and queries and pair them correctly? Is that, rather than binding capacity, what limits VSA mixers?

The core experiment is a 3 × 3 grid: *who builds the associations* × *how they are retrieved*.

**Comparisons are parameter-matched.** Each run is given a maximum parameter count (`MAX_PARAMETERS`), and each architecture picks the largest `d_model` that fits that budget (`largest_width_under_budget` in `hrrformer_mqar.py`). We never fix `d_model` across architectures. Alphas add no parameters, so `alpha` and `noalpha` variants of a mechanism get the same width.

## Instructions for the implementing agent
Inspect the repository, launch scripts, mixers, MQAR generator, configs and W&B logging before editing. Map the labels below to classes and verify them; do not assume flags or class names. Recover existing comparable runs before scheduling duplicates. Write one configurable launcher with experiment selection, seed selection, dry-run, skip-completed and unique run names. Do not launch any grid until the dry-run and smoke tests pass. Preserve existing implementations; put new variants in new classes. Report missing implementations or infeasible settings instead of substituting.

## What the current code does (verified 2026-12-18; re-check before running)

| Label | Class | Behavior | Consequence |
|---|---|---|---|
| `mha` | `zoology.mixers.attention.MHA` | Causal softmax attention | Learns positions and pairing implicitly (needs 2 layers for the key→value shift) |
| `hrr_original` | `hrrformer.HRRFormerMixer` | Output at position t is `softmax_t(cos(v_t, vp_t)) · v_t` | Each position only rescales **its own** value. No token-to-token retrieval is possible, so it cannot solve MQAR by construction |
| `hrr_direct` | `hrrformer.MyHRRFormerMixer` | `memory = Σ_t bind(k_t, v_t)` over all T, output `unbind(memory, q_t)` | Binds key and value of the **same position**. In MQAR, keys and values are adjacent tokens, so this binds a token to itself unless an earlier layer learns a shift. Global (non-causal) memory |
| `octonion_direct` | `hrrformer.HRRFormerOctonionMixer` | Same as `hrr_direct` with blockwise octonion binding (similarity code after `return` is dead) | Same pairing problem. `d % 8 == 0` |
| `hrr_oracle` | `hrrformer.MQARAssociativeHRRMixer` | Binds hard-coded prefix pairs (2j, 2j+1), unbinds at every suffix position. **No learned parameters** | An oracle without projections. No longer in the sweep; replaced by `MyHRRFormerMixer(alphas=True)`, which keeps the projections |
| `mha_selector` | `restricted_attention.RestrictedMHA` | MHA restricted to learned positional selectors α_k, α_v (weight D) and α_q (complement, weight N − 2D). Keys pair with the next selected value | Learns *where* associations are, given D. In a 1-layer pilot (N=64, D=8, lr 1e-3) it found the exact positions and 100% accuracy in 2/4 seeds; the other 2 stayed at chance |

**Causality.** The VSA mixers use global memory that includes future positions. In MQAR, a query's answer never appears after the query, so this does not leak labels. Label it in the report; matched causal controls are not needed for these questions.

**Generator constraints** (`multiquery_ar.py`): `vocab_size > input_seq_len`, `4M ≤ N` (one pass), and `M ≤ vocab_size/2 − 1` unique keys. Queries sit only at even offsets after the context, and with `power_a = 0.01` they cluster near the start of the query region. The original Experiment 3 (`N=256`, vocab 128) fails the first assertion.

## Changes from the preliminary plan

- **Dropped: sweeping `hrr_original`.** It cannot retrieve across positions (see table). Run it once in Experiment 1 as a documented negative result.
- **Kept: parameter-budget matching** instead of a fixed `d`. Every architecture, including the new ones, needs an exact parameter-count formula so the width search is correct.
- **Dropped: `N=64`, `M=4` at a 10M budget as the default regime.** That gives `d ≈ 640–790` with vocabulary 128, where the embeddings can be exactly orthogonal and MHA and the oracle are likely at ceiling, so architecture differences won't show. Use a budget calibrated off the ceiling (below).
- **Merged Experiments 2 and 3** into one `budget × M` capacity grid. Capacity theory for HRR depends on `d/M` jointly, so two one-dimensional sweeps miss the interaction. The budget sets `d` per architecture.
- **Experiment 5 is now the core experiment,** as an `alpha` / `noalpha` switch on each existing mixer. No new selector mixers.
- **Added a learning-rate sweep.** The current script uses only 1e-4. Mixers have different optimal learning rates. Zoology's convention is to sweep the learning rate per architecture and report the best.
- **Replaced fixed 100 epochs** with a step budget calibrated in smoke tests, the same for all architectures within a comparison.
- **Demoted the scaling benchmark** to optional, isolated mixing only.

## Shared configuration

- **Regime:** `N=128`, vocabulary `256`, `M=8`, 2 layers, `MAX_PARAMETERS = 1M` (feasible: 4·8 ≤ 128, 256 > 128). At 1M, MHA gets `d ≈ 200`. Calibrate in smoke tests: if the `noalpha` MHA and `alpha` HRR runs are both ≥ 99% here, raise `M` to 16 or lower the budget, then fix the regime for the whole study and record why.
- **Width selection:** each architecture's `d_model` comes from `largest_width_under_budget(MAX_PARAMETERS, …)`, using that architecture's own parameter formula and width multiple (8 for octonion). Before any run, check that the formula equals `sum(p.numel())` of the instantiated model for every label. It did for `RestrictedMHA`, which adds 2N score parameters per layer. Log the chosen `d_model` and actual parameter count for every run.
- **Learning rates:** `{3e-4, 1e-3, 3e-3}` per architecture, 1 seed; carry the best learning rate (by best validation accuracy) to all seeds. Report the full sweep in an appendix.
- **Seeds:** `0, 1, 2`. Use the same generated dataset across architectures for a given seed. Record data and model seeds separately.
- **Metrics:** masked token accuracy (labels ≠ −100) and cross-entropy; final and best validation accuracy reported separately; mean ± sample SD across seeds.
- **Record:** parameter counts, steps, wall-clock, hardware, precision, git revision, resolved config.
- **Run names:** `<exp>_<label>_N<N>_M<M>_d<d>_lr<lr>_seed<seed>`.

## Experiment 1: Alphas × retrieval (core)

**Question:** Is VSA failure on MQAR caused by binding capacity or by building the wrong associations?

Each mechanism runs twice: without alphas (it must find keys, values and queries itself) and with the **given alphas** (the true MQAR layout: α_k = even positions < 2M, α_v = odd positions < 2M, α_q = the rest). With alphas, a mixer binds only the true key–value pairs and writes output only at query positions. Projections, width and parameter count are identical, so each pair differs in the alphas alone. No new selector mixers are written.

| Mechanism | No alphas (`noalpha`) | Given alphas (`alpha`) |
|---|---|---|
| Softmax attention | `attention.MHA` | `RestrictedMHA(given_alphas=True)` |
| HRR | `MyHRRFormerMixer(alphas=False)` | `MyHRRFormerMixer(alphas=True)` |
| Octonion | `HRRFormerOctonionMixer(alphas=False)` | `HRRFormerOctonionMixer(alphas=True)` |

Plus one `hrr_original` run (best learning rate, seed 0) as the documented negative.

Implemented in `hrrformer_mqar.py` (`ALPHA_MODES = ["none", "given"]`). Run names contain `alpha` or `noalpha`, and W&B runs are tagged `alpha`/`noalpha` plus the mechanism name. Parameter formulas were checked against instantiated models for all six configs.

**Runs:** 6 cells × 3 learning rates (seed 0) + 6 × 2 more seeds at the best rate + 1 = **31 runs**.

**Reading the result:** within a mechanism, alpha ≫ noalpha means association construction is the bottleneck. Across mechanisms within the alpha column isolates retrieval. The alphas are privileged information, so alpha runs are not fair standalone baselines.

## Experiment 2: Capacity grid `budget × M` (high priority)

**Question:** How does retrieval accuracy depend on model size and association load, and through it on `d/M`, for each binding operation?

- **Models:** the three `alpha` variants, which isolate retrieval.
- **Grid:** `MAX_PARAMETERS ∈ {0.1M, 0.3M, 1M, 3M, 10M}` × `M ∈ {4, 8, 16, 32}`, `N=128`, vocabulary 256 (all cells feasible). For MHA this gives roughly `d ≈ 60, 105, 200, 350, 640`; the VSA mixers (no biases) are about the same width. Use the best learning rate from Experiment 1.
- **Runs:** 3 × 20 cells × 1 seed = 60, plus seeds 1–2 on the 1M column and the `M=8` row (≈ 3 × 8 × 2 = 48). About **108 runs**.
- **Training-free reference:** bind M random (unitary) key–value pairs and decode by nearest neighbour over the vocabulary, for each `(d, M)` covering the widths the budgets produce, with 1000 trials. This is the pure algebraic capacity curve to plot under the trained results; it is a function of `d`, not of a budget. No training is needed.
- **Output:** accuracy heatmaps (budget × `M`) per mechanism, and accuracy versus the resulting `d/M` with all mechanisms on one plot. Both plots are needed: the first is the fair, parameter-matched comparison, the second connects it to VSA capacity theory.

## Experiment 3: Learned selectors (dropped)

Not planned. `RestrictedMHA` with learned alphas remains in the code (1-layer pilot: exact layout found in 2/4 seeds) if it is needed later.

## Experiment 4: Computational scaling (optional, no training)

Only if time remains. Latency is measured at fixed `d` rather than a fixed budget, since this compares mixing operations, not trained models. Isolated mixing, plus full forward if it is cheap to add. `N ∈ {256, …, 16384}`, `d=128` and `512`, batch 1, materialized MHA and PyTorch SDPA. Use CUDA events with 10 warm-up and 50 timed iterations over 3 trials, and record peak memory increments and out-of-memory errors as they happen. Theory for reference: MHA O(N²d), HRR O(Nd log d), octonion O(Nd).

## Execution order and budget

1. Inventory existing W&B runs; build a manifest of reusable runs. Earlier `hrrformer_mqar.py` runs used `N=64`, `M=4`, lr 1e-4, so they are probably not reusable under the new regime.
2. Smoke test every config: finite loss, nonzero supervised positions, and alpha variants reaching high accuracy on an easy setting.
3. Calibrate the regime, then run Experiment 1.
4. Run Experiment 2; run Experiment 4 if time allows.

**Budget:** about 31 + 108 ≈ **139 runs**, most of them small. Estimate wall-clock time from the smoke tests before scheduling.

## Deliverables
- Experiment 1 table (mean ± SD) and learning curves, with the `hrr_original` negative result and its explanation.
- Capacity heatmaps and the accuracy-versus-`d/M` plot, with the training-free reference curve.
- Reproducibility table. Clearly separate historical results, new measurements and theoretical expectations. Do not fabricate missing metrics.
