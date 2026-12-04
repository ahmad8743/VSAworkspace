# Parameter-matched MHA and associative-HRR MQAR runs

`hrrformer_mqar.py` creates one config for each of two models:

- **MHA:** Zoology's causal multi-head attention.
- **HRR:** `MQARAssociativeHRRMixer`, a task-specific associative memory for
  MQAR's key-value prefix and query suffix.

Both use the same MQAR data, vocabulary, optimizer, number of transformer
layers, MLP state mixer, and parameter cap. `MAX_PARAMETERS` chooses the
largest width each model can use without exceeding the cap. The resulting
width and budget are in the run name/config, and the actual trainable count is
logged to W&B as `num_parameters`.

## What the HRR mixer does

MQAR lays out `num_kv_pairs * num_passes` key/value records at the start of
each input, with each record encoded as two tokens: key then value. It places
queries and distractors in the suffix, and computes loss only at query
positions.

For each layer, HRR:

1. Reads the configured prefix and pairs each even-position key vector with
   its following odd-position value vector.
2. Converts keys to unitary HRR vectors, binds each key/value pair, and sums
   all bindings into one `[batch, d_model]` memory.
3. Unbinds each suffix token from that memory and returns the retrieved vector
   at suffix positions. Loss masking means distractor outputs do not directly
   contribute to the objective.

The mixer has **no learned projections or parameters**. It uses the model's
shared token embeddings as key, value, and query vectors. Positional embeddings
are disabled for both MHA and HRR so a key token and its later query use the
same vector representation. MHA remains causal and sees the same inputs.

This is a deliberately MQAR-specific baseline, not a general-purpose attention
replacement. HRR superposition can introduce crosstalk as the number of stored
pairs increases, which is an important part of the comparison.

## Parameter calculation

The formulas below count the complete discrete-input model. The output head is
tied to the learnable token embedding and is counted only once. There are no
learned position embeddings (`max_position_embeddings=0`). The default MLP has
`hidden_mult=4`.

For width `d`, vocabulary size `V`, and `L` layers:

- Token embedding and final layer norm: `V*d + 2*d`.
- Per layer, MLP: `8*d^2 + 5*d`.
- Per layer, two transformer layer norms: `4*d`.
- MHA mixer: `4*d^2 + 4*d` from biased QKV and output projections.
- HRR mixer: zero learned parameters.

Thus:

```text
MHA: V*d + 2*d + L*(12*d^2 + 13*d)
HRR: V*d + 2*d + L*( 8*d^2 +  9*d)
```

With the script defaults (`V=128`, `L=2`):

```text
MHA: 24*d^2 + 156*d
HRR: 16*d^2 + 148*d
```

At the default 10,000,000 parameter cap, the calculated widths are MHA
`d_model=642` (9,992,088 parameters) and HRR `d_model=785` (9,975,780
parameters). At a shared width of 640, the corresponding full-model counts are
9,930,240 for MHA and 6,648,320 for HRR. This is a substantial reduction at
equal width; the budget-matched runs instead spend the saved parameters on a
wider HRR model. The runtime W&B `num_parameters` metric is the authoritative
count.

## Configuration and launch

Edit the constants near the top of `hrrformer_mqar.py`:

- `MAX_PARAMETERS`: total-model parameter cap shared by the two configs.
- `WANDB_GROUP`: W&B group name for this set of runs.
- `NUM_KV_PAIRS` and `NUM_PASSES`: prefix size, which must match the MQAR
  generator config.
- `LEARNING_RATES`, `BATCH_SIZE`, and the other data constants: shared
  experiment settings.

All configs share the configured W&B group in the project UI (a logical run
group, not a filesystem folder). From the Zoology package directory, launch
using the existing launcher, for example:

```bash
python -m zoology.launch ../hrrformer_mqar.py
```

No environment setup or training run is performed by these repository edits.
