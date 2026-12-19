# MQAR alpha experiments: how to read and format the runs

This file is a guide for an agent that pulls these runs from W&B and writes them up for a **semester overview**. Keep the write-up short: two tables, at most two figures, and a few sentences of interpretation. Do not schedule or suggest more runs.

## What the study asks

The task is Zoology's MQAR (multi-query associative recall). The sequence starts with `M` key–value pairs, followed by queries. The model has to output the value for each queried key. The study compares three sequence mixers:

- **MHA:** softmax attention.
- **HRR:** circular-convolution binding.
- **Octonion:** blockwise octonion binding.

Each mixer runs in two modes:

| Mode | Tag | Meaning |
|---|---|---|
| No alphas | `noalpha` | The mixer must work out by itself which positions are keys, values and queries, and which key goes with which value. |
| Given alphas | `alpha` | The mixer is told the true layout: keys at even positions `< 2M`, values at odd positions `< 2M`, queries everywhere else. It binds only the true key–value pairs and writes output only at query positions. |

Everything else in a pair (projections, width, parameter count) is identical. A `noalpha`/`alpha` pair therefore differs only in whether the layout is given.

**Main question:** when the VSA mixers fail, is the cause binding capacity (retrieval) or not knowing which positions to bind (association construction)?

**Parameter matching:** a run gets a parameter budget (`max_parameters`), not a fixed width. Each mixer uses the largest `d_model` that fits the budget. Compare mechanisms at equal budget, not equal `d_model`. The alphas add no parameters.

## Where the runs are

- W&B entity `a-h-hamzeh-washington-university-in-st-louis`, project `vsa_attention`, group `alpha_mqar_parammatched`.
- Launch file: `alpha_mqar.py` on branch `alpha-experiments`. Earlier versions of the same file produced the batch A and B runs.
- The W&B run name is the `run_id`.

## Fixed settings (all runs)

`N = 64` sequence length, vocabulary 128, 2 layers, 1 head, batch size 16, 10 epochs, 10,000 training and 1,000 test examples, one pass, no dropout, seed 123 for both model and data.

## The runs

Each batch was launched separately, and run names differ between them.

### Batch A: main comparison, lr 1e-4 (6 runs, done)

- Run name: `{Arch}_{alpha|noalpha}_max10000000_d{d}_lr0.0001`.
- Tags: `[alpha|noalpha, Arch]`.
- Settings: `M = 4`, 10M budget.

### Batch B: learning-rate runs, lr 3e-4 and 1e-3 (12 runs, may exist)

- Run name: same pattern as batch A, with `lr0.0003` or `lr0.001`.
- Settings: same as batch A.

The user may not have launched this batch. Check whether these runs exist before using them.

### Batch C: follow-up runs (8 runs)

- Run name: `{exp}_{Arch}_{alpha|noalpha}_M{M}_max{budget}_d{d}_lr{lr}_seed123`.
- Tags: `[exp, alpha|noalpha, Arch, M{M}]`.

| Experiment | Runs | Settings | Question |
|---|---|---|---|
| `lrcheck` | HRR and Octonion, `noalpha` | 10M budget, `M = 4`, lr 1e-3 | Do the no-alpha VSA mixers still fail at a 10× higher learning rate? |
| `capacity` | MHA, HRR and Octonion, `alpha` | 100k budget, `M ∈ {4, 16}`, lr 1e-3 | With the layout given, do the mechanisms differ once the model is small and holds many pairs? |

The `lrcheck` runs duplicate batch B runs at lr 1e-3, apart from the run name. If both exist, they should agree, which is a useful sanity check. If they disagree, report it and don't average them.

### Expected widths and parameter counts

Use this table to check each run's `d_model` and its logged `num_parameters`:

| Budget | MHA `d` | HRR `d` | Octonion `d` |
|---|---|---|---|
| 10M | 642 (9,992,088) | 642 (9,986,952) | 640 (9,925,120) |
| 100k | 61 (98,820) | 61 (98,332) | 56 (83,552) |

Given-alpha MHA uses `RestrictedMHA(given_alphas=True)`, which has the same parameter count as `MHA`. If a logged count differs from the table, flag it.

## Metrics

| Metric | Meaning |
|---|---|
| `valid/accuracy` | Masked token accuracy on the test set. Only answer positions count; padding is excluded. This is the primary metric. |
| `valid/loss` | Test cross-entropy. |
| `train/loss` | Logged per step. |
| `epoch` | Epoch index. |
| `num_parameters`, `state_size` | Logged once at the start. |

For each run, report:

- **Final** `valid/accuracy` at the last epoch.
- **Best** `valid/accuracy` over the epochs.
- The **first epoch** at which accuracy reaches 99%, if it does.

Chance level is about 1/128 ≈ 0.8%. In practice it is somewhat higher, because predictions only need to land on the value tokens.

## How to interpret

1. **Alpha vs. no-alpha within a mechanism (batch A).** Alpha ≫ noalpha means building the associations is the bottleneck, not binding. In batch A, all three alpha runs reached 100% in epoch 1. No-alpha MHA learned the task; no-alpha HRR and Octonion did not.
2. **Learning rate (batches B and C `lrcheck`).** Suppose no-alpha HRR and Octonion stay near chance at 3e-4 and 1e-3, while no-alpha MHA learns. Then the failure is structural, not a tuning problem. If they learn at a higher rate, say that the lr 1e-4 result was a tuning artifact and revise point 1.
   - **Structural reason:** the no-alpha VSA mixers bind the key and value at the same position. In MQAR, the key and its value are adjacent tokens, so the mixer binds each token to itself unless an earlier layer learns to shift information. MHA can learn that shift across its 2 layers.
3. **Capacity (batch C `capacity`).** At 10M parameters and `M = 4`, everything with alphas is at ceiling, so retrieval can't be compared there. The 100k runs (`d ≈ 56–61`) are the only place retrieval differences can show.
   - Compare mechanisms at `M = 16` and look at the drop from `M = 4` to `M = 16`.
   - HRR capacity theory predicts that accuracy depends on `d/M`. At `d ≈ 60`, `M = 16` gives `d/M ≈ 4`, so some loss for HRR and Octonion would be expected.
   - With only one seed and one budget, describe differences as indicative. Don't call them significant.
4. **Caveats to state:**
   - The alphas are privileged information, so alpha runs are oracle-style diagnostics, not fair baselines against no-alpha MHA.
   - The no-alpha VSA mixers use a global (non-causal) memory. This doesn't leak answers in MQAR, because a query's answer never comes after the query.
   - Each configuration has a single seed.
   - The Octonion width is rounded down to a multiple of 8, so at 100k it has fewer parameters (83.6k vs. about 98k).

## Output format

**Table 1: alphas × mechanism.** `M = 4`, 10M budget, best accuracy per cell.

| Mechanism | `d` | No alphas, lr 1e-4 / 3e-4 / 1e-3 | Given alphas, lr 1e-4 / 3e-4 / 1e-3 |
|---|---|---|---|

- Fill in only the learning rates that exist. Mark a missing one as "—" and don't estimate it.
- Add a column or footnote giving the epoch at which each alpha run reached 99%.

**Table 2: capacity with given alphas.** 100k budget, lr 1e-3.

| Mechanism | `d` | Params | `M = 4` final / best | `M = 16` final / best |
|---|---|---|---|---|

**Figure 1 (optional):** `valid/accuracy` against epoch for the six batch A runs. Use one colour per mechanism, solid lines for alpha and dashed for no-alpha.

**Figure 2 (optional):** for the capacity runs, accuracy against `M`, one line per mechanism.

**Text:** 3–6 sentences answering the main question, plus the caveats above in one short paragraph.

**Rules:**
- Report only values that are in W&B. If a run is missing, crashed or has fewer than 10 epochs, say so in the table rather than dropping it silently.
- Give accuracies as percentages with one decimal place.
- Keep historical results (batch A), new results (batches B and C) and theoretical expectations (the `d/M` argument) clearly separate.

## Not in scope

- Learned alphas (`RestrictedMHA` with learned selectors) are in the code but were not run for this overview. A 1-layer pilot found the exact layout in 2 of 4 seeds; mention it as future work at most.
- The original `HRRFormerMixer` can only rescale each position's own value, so it cannot do cross-position retrieval. It was not run.
- Other sweeps (more seeds, larger budget × `M` grid, latency scaling) are future work.
