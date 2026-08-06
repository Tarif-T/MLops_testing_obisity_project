"""TensorFlow Transform preprocessing for the obesity classifier."""

from typing import Dict

import tensorflow as tf
import tensorflow_transform as tft


LABEL_KEY = "Obese"
# This seven-class column is the source from which Obese was derived. Feeding it
# to the model would be target leakage, so it is intentionally not transformed.
LEAKAGE_KEY = "NObeyesdad"

NUMERIC_FEATURE_KEYS = [
    "Age",
    "Height",
    "Weight",
    "FCVC",
    "NCP",
    "CH2O",
    "FAF",
    "TUE",
]

CATEGORICAL_FEATURE_KEYS = [
    "Gender",
    "family_history_with_overweight",
    "FAVC",
    "SMOKE",
    "CAEC",
    "SCC",
    "CALC",
    "MTRANS",
]

VOCAB_SIZES = {
    "Gender": 2,
    "family_history_with_overweight": 2,
    "FAVC": 2,
    "SMOKE": 2,
    "CAEC": 4,
    "SCC": 2,
    "CALC": 4,
    "MTRANS": 5,
}


def transformed_name(key: str) -> str:
    """Returns the transformed feature name used by Trainer."""
    return "{}_xf".format(key)


def preprocessing_fn(inputs: Dict[str, tf.Tensor]) -> Dict[str, tf.Tensor]:
    """Scales numeric inputs and vocabulary-encodes categorical inputs.

    Args:
      inputs: Raw feature tensors generated from the inferred TFX schema.

    Returns:
      A dictionary of transformed tensors. `NObeyesdad` is excluded to prevent
      label leakage; `Obese` is retained as a float label.
    """
    outputs = {}

    for key in NUMERIC_FEATURE_KEYS:
        outputs[transformed_name(key)] = tft.scale_to_z_score(inputs[key])

    for key in CATEGORICAL_FEATURE_KEYS:
        outputs[transformed_name(key)] = tft.compute_and_apply_vocabulary(
            inputs[key],
            vocab_filename="{}_vocab".format(key),
            num_oov_buckets=1,
        )

    # CsvExampleGen infers the binary label as int64. Keras binary cross entropy
    # expects a floating label with a final singleton dimension.
    outputs[transformed_name(LABEL_KEY)] = tf.cast(inputs[LABEL_KEY], tf.float32)
    return outputs
