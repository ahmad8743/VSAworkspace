"""MQAR follow-up runs for the semester overview (8 runs).

Already in W&B: MHA / HRR / Octonion x {no alphas, given alphas} at N=64,
M=4, 10M parameters, lr 1e-4. All alpha runs reached 100%; no-alpha HRR and
Octonion failed. These runs answer two follow-up questions:

  lrcheck   Do no-alpha HRR and Octonion still fail at a 10x higher learning
            rate? (Rules out lr 1e-4 as the reason.)
  capacity  With given alphas, do the mechanisms differ once the model is
            small (100k parameters) and has to hold many pairs (M=16)?

Launch from the zoology/ folder:
    python -m zoology.launch ../alpha_mqar.py
"""
from zoology.config import (
    TrainConfig,
    ModelConfig,
    DataConfig,
    ModuleConfig,
    LoggerConfig,
)
from zoology.data.multiquery_ar import MQARConfig


INPUT_SEQ_LEN = 64
VOCAB_SIZE = 128
NUM_PASSES = 1
NUM_LAYERS = 2
WANDB_GROUP = "alpha_mqar_parammatched"
BATCH_SIZE = 16
MAX_EPOCHS = 10

# (experiment, architecture, alpha mode, max parameters, kv pairs, learning rate)
RUNS = [
    # Drop these two if the earlier 3e-4 / 1e-3 runs already answered it.
    ("lrcheck", "HRR", "none", 10_000_000, 4, 1e-3),
    ("lrcheck", "Octonion", "none", 10_000_000, 4, 1e-3),
] + [
    ("capacity", name, "given", 100_000, num_kv_pairs, 1e-3)
    for name in ["MHA", "HRR", "Octonion"]
    for num_kv_pairs in [4, 16]  # 4 * M <= INPUT_SEQ_LEN, so at most 16
]
# Zoology's default seed, which the earlier runs used too. It sets both the
# model and the data seed.
SEED = 123

# "none":  the mixer finds keys, values and queries on its own.
# "given": the mixer is told the true MQAR layout (alpha_k = even positions
#          < 2D, alpha_v = odd positions < 2D, alpha_q = the rest). It binds only
#          the true pairs and writes output only at query positions. Nothing else
#          changes, so a none/given pair differs in the alphas alone.


def _modes(num_kv_pairs: int) -> dict:
    kv = {"num_kv_pairs": num_kv_pairs, "num_passes": NUM_PASSES}
    return {
        "MHA": {
            "none": ("zoology.mixers.attention.MHA", {}),
            "given": (
                "zoology.mixers.restricted_attention.RestrictedMHA",
                {"given_alphas": True, "max_seq_len": INPUT_SEQ_LEN, **kv},
            ),
        },
        "HRR": {
            "none": ("zoology.mixers.hrrformer.MyHRRFormerMixer", {"alphas": False, **kv}),
            "given": ("zoology.mixers.hrrformer.MyHRRFormerMixer", {"alphas": True, **kv}),
        },
        "Octonion": {
            "none": ("zoology.mixers.hrrformer.HRRFormerOctonionMixer", {"alphas": False, **kv}),
            "given": ("zoology.mixers.hrrformer.HRRFormerOctonionMixer", {"alphas": True, **kv}),
        },
    }


ARCHITECTURES = [
    # q/k/v and output projections, with biases
    {"name": "MHA", "width_multiple": 1, "mixer_quadratic_per_layer": 4, "mixer_linear_per_layer": 4},
    # q/k/v and output projections, no biases
    {"name": "HRR", "width_multiple": 1, "mixer_quadratic_per_layer": 4, "mixer_linear_per_layer": 0},
    # blockwise octonion binding needs d % 8 == 0
    {"name": "Octonion", "width_multiple": 8, "mixer_quadratic_per_layer": 4, "mixer_linear_per_layer": 0},
]


def parameter_count(d_model: int, architecture: dict) -> int:
    """Count trainable parameters for this script's tied-embedding model.

    Per layer, everything outside the sequence mixer (MLP and norms) is
    8 d^2 + 9 d; the mixer adds its own projections on top.
    """
    quadratic = 8 + architecture["mixer_quadratic_per_layer"]
    linear = 9 + architecture["mixer_linear_per_layer"]
    return (VOCAB_SIZE + 2) * d_model + NUM_LAYERS * (
        quadratic * d_model**2 + linear * d_model
    )


def largest_width_under_budget(max_parameters: int, architecture: dict) -> int:
    """Choose the largest valid width whose calculated model size fits the cap."""
    if max_parameters <= 0:
        raise ValueError("max_parameters must be a positive integer")
    multiple = architecture["width_multiple"]

    low = 0
    high = max_parameters // multiple + 1
    while low < high:
        middle = (low + high + 1) // 2
        if parameter_count(middle * multiple, architecture) <= max_parameters:
            low = middle
        else:
            high = middle - 1

    if low == 0:
        raise ValueError(
            f"max_parameters={max_parameters:,} is too small for a width "
            f"that is a multiple of {multiple}"
        )
    return low * multiple


def make_config(experiment, architecture, alpha_mode, max_parameters, num_kv_pairs, learning_rate, seed):
    # Alphas add no parameters, so both modes get the same width.
    d_model = largest_width_under_budget(max_parameters, architecture)
    alpha_tag = "alpha" if alpha_mode == "given" else "noalpha"
    module, extra_kwargs = _modes(num_kv_pairs)[architecture["name"]][alpha_mode]
    model_name = (
        f'{experiment}_{architecture["name"]}_{alpha_tag}'
        f"_M{num_kv_pairs}_max{max_parameters}_d{d_model}"
    )
    mqar = dict(
        vocab_size=VOCAB_SIZE,
        input_seq_len=INPUT_SEQ_LEN,
        num_kv_pairs=num_kv_pairs,
        num_passes=NUM_PASSES,
    )
    return TrainConfig(
        run_id=f"{model_name}_lr{learning_rate}_seed{seed}",
        seed=seed,
        max_parameters=max_parameters,
        max_epochs=MAX_EPOCHS,
        learning_rate=learning_rate,
        logger=LoggerConfig(
            project_name="vsa_attention",
            entity="a-h-hamzeh-washington-university-in-st-louis",
            group=WANDB_GROUP,
            tags=[experiment, alpha_tag, architecture["name"], f"M{num_kv_pairs}"],
        ),
        data=DataConfig(
            seed=seed,
            train_configs=[MQARConfig(num_examples=10_000, **mqar)],
            test_configs=[MQARConfig(num_examples=1_000, **mqar)],
            batch_size=BATCH_SIZE,
        ),
        model=ModelConfig(
            name=model_name,
            vocab_size=VOCAB_SIZE,
            d_model=d_model,
            n_layers=NUM_LAYERS,
            max_position_embeddings=0,
            sequence_mixer=ModuleConfig(
                name=module,
                kwargs={"num_heads": 1, "dropout": 0.0, **extra_kwargs},
            ),
        ),
    )


_BY_NAME = {architecture["name"]: architecture for architecture in ARCHITECTURES}

configs = []
for experiment, name, alpha_mode, max_parameters, num_kv_pairs, learning_rate in RUNS:
    assert 4 * num_kv_pairs <= INPUT_SEQ_LEN, "MQAR needs 4 * M <= sequence length"
    configs.append(make_config(
        experiment, _BY_NAME[name], alpha_mode, max_parameters,
        num_kv_pairs, learning_rate, SEED,
    ))
