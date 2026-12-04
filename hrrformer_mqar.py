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
WANDB_GROUP = "hrrformer_mqar_parammatched"
BATCH_SIZE = 16

LEARNING_RATES = [1e-4]

ARCHITECTURES = [
    {
        "name": "MHA",
        "module": "zoology.mixers.attention.MHA",
        "is_mha": True,
        "width_multiple": 1,
    },
    {
        # Standard MHA with learned positional selectors alpha_q/k/v of exact
        # Hamming weight (|k| = |v| = #kv pairs, |q| = N - 2 * #kv pairs).
        "name": "RestrictedMHA",
        "module": "zoology.mixers.restricted_attention.RestrictedMHA",
        "is_mha": True,
        "width_multiple": 1,
        # learned score vectors s_k and s_v (alpha_q is their complement)
        "extra_parameters_per_layer": 2 * INPUT_SEQ_LEN,
        "mixer_kwargs": {
            "max_seq_len": INPUT_SEQ_LEN,
            "num_kv_pairs": NUM_KV_PAIRS,
            "num_passes": NUM_PASSES,
        },
    },
    {
        "name": "HRR",
        "module": "zoology.mixers.hrrformer.MQARAssociativeHRRMixer",
        "is_mha": False,
        "width_multiple": 1,
    },
]


def parameter_count(
    d_model: int, is_mha: bool, extra_parameters_per_layer: int = 0
) -> int:
    """Count trainable parameters for this script's tied-embedding model."""
    attention_parameters_per_layer = 13 if is_mha else 9
    quadratic_parameters_per_layer = 12 if is_mha else 8
    return (
        (VOCAB_SIZE + 2) * d_model
        + NUM_LAYERS
        * (
            quadratic_parameters_per_layer * d_model**2
            + attention_parameters_per_layer * d_model
            + extra_parameters_per_layer
        )
    )


def largest_width_under_budget(
    max_parameters: int,
    is_mha: bool,
    multiple: int,
    extra_parameters_per_layer: int = 0,
) -> int:
    """Choose the largest valid width whose calculated model size fits the cap."""
    if max_parameters <= 0:
        raise ValueError("MAX_PARAMETERS must be a positive integer")

    low = 0
    high = max_parameters // multiple + 1
    while low < high:
        middle = (low + high + 1) // 2
        width = middle * multiple
        if (
            parameter_count(width, is_mha, extra_parameters_per_layer)
            <= max_parameters
        ):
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
for architecture, learning_rate in itertools.product(
    ARCHITECTURES, LEARNING_RATES
):
    d_model = largest_width_under_budget(
        MAX_PARAMETERS,
        architecture["is_mha"],
        architecture["width_multiple"],
        architecture.get("extra_parameters_per_layer", 0),
    )
    model_name = f'{architecture["name"]}_max{MAX_PARAMETERS}_d{d_model}'
    mixer_kwargs = {
        "num_heads": 1,
        "dropout": 0.0,
    }
    if not architecture["is_mha"]:
        mixer_kwargs.update(
            num_kv_pairs=NUM_KV_PAIRS,
            num_passes=NUM_PASSES,
        )
    mixer_kwargs.update(architecture.get("mixer_kwargs", {}))
    config = TrainConfig(
        run_id=f"{model_name}_lr{learning_rate}",
        max_parameters=MAX_PARAMETERS,
        max_epochs=10,
        learning_rate=learning_rate,
        logger=LoggerConfig(
            project_name="vsa_attention",
            entity="a-h-hamzeh-washington-university-in-st-louis",
            group=WANDB_GROUP,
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
                name=architecture["module"],
                kwargs=mixer_kwargs,
            ),
        ),
    )
    configs.append(config)
