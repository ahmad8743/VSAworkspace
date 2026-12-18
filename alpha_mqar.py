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
NUM_KV_PAIRS = 4
NUM_PASSES = 1
NUM_LAYERS = 2
MAX_PARAMETERS = 10_000_000
WANDB_GROUP = "alpha_mqar_parammatched"
BATCH_SIZE = 16

# 1e-4 already run (6 runs in W&B); these add the other two.
LEARNING_RATES = [3e-4, 1e-3]

# "none":  the mixer finds keys, values and queries on its own.
# "given": the mixer is told the true MQAR layout (alpha_k = even positions
#          < 2D, alpha_v = odd positions < 2D, alpha_q = the rest). It binds only
#          the true pairs and writes output only at query positions. Nothing else
#          changes, so a none/given pair differs in the alphas alone.
ALPHA_MODES = ["none", "given"]

_KV_KWARGS = {"num_kv_pairs": NUM_KV_PAIRS, "num_passes": NUM_PASSES}

ARCHITECTURES = [
    {
        "name": "MHA",
        "width_multiple": 1,
        # q/k/v and output projections, with biases
        "mixer_quadratic_per_layer": 4,
        "mixer_linear_per_layer": 4,
        "modes": {
            "none": ("zoology.mixers.attention.MHA", {}),
            "given": (
                "zoology.mixers.restricted_attention.RestrictedMHA",
                {"given_alphas": True, "max_seq_len": INPUT_SEQ_LEN, **_KV_KWARGS},
            ),
        },
    },
    {
        "name": "HRR",
        "width_multiple": 1,
        # q/k/v and output projections, no biases
        "mixer_quadratic_per_layer": 4,
        "mixer_linear_per_layer": 0,
        "modes": {
            "none": ("zoology.mixers.hrrformer.MyHRRFormerMixer", {"alphas": False, **_KV_KWARGS}),
            "given": ("zoology.mixers.hrrformer.MyHRRFormerMixer", {"alphas": True, **_KV_KWARGS}),
        },
    },
    {
        "name": "Octonion",
        "width_multiple": 8,  # blockwise octonion binding needs d % 8 == 0
        "mixer_quadratic_per_layer": 4,
        "mixer_linear_per_layer": 0,
        "modes": {
            "none": ("zoology.mixers.hrrformer.HRRFormerOctonionMixer", {"alphas": False, **_KV_KWARGS}),
            "given": ("zoology.mixers.hrrformer.HRRFormerOctonionMixer", {"alphas": True, **_KV_KWARGS}),
        },
    },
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
        raise ValueError("MAX_PARAMETERS must be a positive integer")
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
            f"MAX_PARAMETERS={max_parameters:,} is too small for a width "
            f"that is a multiple of {multiple}"
        )
    return low * multiple


configs = []
for architecture, alpha_mode, learning_rate in itertools.product(
    ARCHITECTURES, ALPHA_MODES, LEARNING_RATES
):
    # Alphas add no parameters, so both modes get the same width.
    d_model = largest_width_under_budget(MAX_PARAMETERS, architecture)
    alpha_tag = "alpha" if alpha_mode == "given" else "noalpha"
    module, extra_kwargs = architecture["modes"][alpha_mode]
    model_name = f'{architecture["name"]}_{alpha_tag}_max{MAX_PARAMETERS}_d{d_model}'
    mixer_kwargs = {"num_heads": 1, "dropout": 0.0, **extra_kwargs}

    config = TrainConfig(
        run_id=f"{model_name}_lr{learning_rate}",
        max_parameters=MAX_PARAMETERS,
        max_epochs=10,
        learning_rate=learning_rate,
        logger=LoggerConfig(
            project_name="vsa_attention",
            entity="a-h-hamzeh-washington-university-in-st-louis",
            group=WANDB_GROUP,
            tags=[alpha_tag, architecture["name"]],
        ),
        data=DataConfig(
            train_configs=[
                MQARConfig(
                    num_examples=10_000,
                    vocab_size=VOCAB_SIZE,
                    input_seq_len=INPUT_SEQ_LEN,
                    num_kv_pairs=NUM_KV_PAIRS,
                    num_passes=NUM_PASSES,
                )
            ],
            test_configs=[
                MQARConfig(
                    num_examples=1_000,
                    vocab_size=VOCAB_SIZE,
                    input_seq_len=INPUT_SEQ_LEN,
                    num_kv_pairs=NUM_KV_PAIRS,
                    num_passes=NUM_PASSES,
                )
            ],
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
                kwargs=mixer_kwargs,
            ),
        ),
    )
    configs.append(config)
