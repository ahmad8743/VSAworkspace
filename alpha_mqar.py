"""MQAR sweep: MHA / HRR / Octonion, each with and without given alphas.

One launch runs two experiments (see EXPERIMENTS.md):

  main      Current setting (N=64, M=4, 10M parameter budget), all 6
            architecture/alpha configs x 3 learning rates x 3 seeds.
            Runs already finished are skipped (see ALREADY_RUN).
  capacity  Alpha runs only, smaller budgets x more kv pairs, to get off the
            100% ceiling and compare retrieval between mechanisms.

Launch from the zoology/ folder:
    python -m zoology.launch ../alpha_mqar.py        (add -p to run in parallel)
"""
import itertools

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

# --- main: the alpha vs. no-alpha comparison at the current setting ---------
MAIN_MAX_PARAMETERS = 10_000_000
MAIN_NUM_KV_PAIRS = 4
MAIN_LEARNING_RATES = [1e-4, 3e-4, 1e-3]
# Seed 123 is Zoology's default, so it is the seed the earlier runs used.
# Each seed sets both the model and the data seed, so all architectures see
# the same data for a given seed.
MAIN_SEEDS = [123, 124, 125]

# (learning_rate, seed) pairs already in W&B, skipped here.
#   1e-4 / 123:  the first 6 runs.
# If the 3e-4 and 1e-3 runs from the previous launch finished, add
# (3e-4, 123) and (1e-3, 123) so they are not repeated.
ALREADY_RUN = {(1e-4, 123)}

# --- capacity: alpha runs only, budget x kv pairs ----------------------------
CAPACITY_MAX_PARAMETERS = [100_000, 300_000, 1_000_000, 3_000_000]
CAPACITY_NUM_KV_PAIRS = [4, 8, 16]  # 4 * M <= INPUT_SEQ_LEN, so at most 16
CAPACITY_LEARNING_RATES = [1e-4, 1e-3]
CAPACITY_SEEDS = [123]

RUN_EXPERIMENTS = ["main", "capacity"]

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


configs = []

if "main" in RUN_EXPERIMENTS:
    for architecture, alpha_mode, learning_rate, seed in itertools.product(
        ARCHITECTURES, ["none", "given"], MAIN_LEARNING_RATES, MAIN_SEEDS
    ):
        if (learning_rate, seed) in ALREADY_RUN:
            continue
        configs.append(make_config(
            "main", architecture, alpha_mode, MAIN_MAX_PARAMETERS,
            MAIN_NUM_KV_PAIRS, learning_rate, seed,
        ))

if "capacity" in RUN_EXPERIMENTS:
    for architecture, max_parameters, num_kv_pairs, learning_rate, seed in itertools.product(
        ARCHITECTURES, CAPACITY_MAX_PARAMETERS, CAPACITY_NUM_KV_PAIRS,
        CAPACITY_LEARNING_RATES, CAPACITY_SEEDS,
    ):
        assert 4 * num_kv_pairs <= INPUT_SEQ_LEN, "MQAR needs 4 * M <= sequence length"
        configs.append(make_config(
            "capacity", architecture, "given", max_parameters,
            num_kv_pairs, learning_rate, seed,
        ))
