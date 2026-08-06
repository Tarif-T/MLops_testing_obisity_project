"""Keras Trainer module for the TFX obesity pipeline."""

import os
from typing import Dict, List

import tensorflow as tf
import tensorflow_transform as tft
from tfx_bsl.public import tfxio
from tfx.components.trainer.fn_args_utils import FnArgs

from modules import preprocessing


BATCH_SIZE = 32


def _gzip_reader_fn(filenames: List[str]) -> tf.data.TFRecordDataset:
    return tf.data.TFRecordDataset(filenames, compression_type="GZIP")


def _input_fn(
    file_pattern: List[str],
    data_accessor,
    tf_transform_output: tft.TFTransformOutput,
    batch_size: int = BATCH_SIZE,
) -> tf.data.Dataset:
    """Builds a batched dataset from transformed Examples."""
    return data_accessor.tf_dataset_factory(
        file_pattern,
        tfxio.TensorFlowDatasetOptions(
            batch_size=batch_size,
            label_key=preprocessing.transformed_name(preprocessing.LABEL_KEY),
        ),
        schema=tf_transform_output.transformed_metadata.schema,
    ).prefetch(tf.data.AUTOTUNE)


def _build_keras_model(dropout_rate: float = 0.20) -> tf.keras.Model:
    """Creates a small mixed-input binary classifier."""
    inputs: Dict[str, tf.keras.layers.Input] = {}
    encoded = []

    for key in preprocessing.NUMERIC_FEATURE_KEYS:
        name = preprocessing.transformed_name(key)
        tensor = tf.keras.layers.Input(shape=(1,), name=name, dtype=tf.float32)
        inputs[name] = tensor
        encoded.append(tensor)

    for key in preprocessing.CATEGORICAL_FEATURE_KEYS:
        name = preprocessing.transformed_name(key)
        tensor = tf.keras.layers.Input(shape=(1,), name=name, dtype=tf.int64)
        inputs[name] = tensor
        # +1 reserves the final index for the OOV bucket.
        embedding = tf.keras.layers.Embedding(
            input_dim=preprocessing.VOCAB_SIZES[key] + 1,
            output_dim=min(4, preprocessing.VOCAB_SIZES[key] + 1),
            name="{}_embedding".format(key),
        )(tensor)
        encoded.append(tf.keras.layers.Flatten()(embedding))

    x = tf.keras.layers.Concatenate()(encoded)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(dropout_rate)(x)
    x = tf.keras.layers.Dense(32, activation="relu")(x)
    output = tf.keras.layers.Dense(1, activation="sigmoid", name="prediction")(x)

    model = tf.keras.Model(inputs=inputs, outputs=output)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="binary_accuracy"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    return model


def _get_serve_tf_examples_fn(model, tf_transform_output):
    """Returns a serving function accepting serialized raw tf.Examples."""
    model.tft_layer = tf_transform_output.transform_features_layer()
    raw_feature_spec = tf_transform_output.raw_feature_spec()
    raw_feature_spec.pop(preprocessing.LABEL_KEY)
    raw_feature_spec.pop(preprocessing.LEAKAGE_KEY, None)

    @tf.function
    def serve_tf_examples_fn(serialized_tf_examples):
        raw_features = tf.io.parse_example(serialized_tf_examples, raw_feature_spec)
        transformed_features = model.tft_layer(raw_features)
        prediction = model(transformed_features)
        return {"prediction": prediction}

    return serve_tf_examples_fn


def run_fn(fn_args: FnArgs) -> None:
    """Trains, evaluates, logs, and exports the TensorFlow SavedModel."""
    tf.keras.utils.set_random_seed(315)
    custom_config = fn_args.custom_config or {}
    dropout_rate = float(custom_config.get("dropout_rate", 0.20))
    tf_transform_output = tft.TFTransformOutput(fn_args.transform_output)
    train_dataset = _input_fn(
        fn_args.train_files, fn_args.data_accessor, tf_transform_output
    )
    eval_dataset = _input_fn(
        fn_args.eval_files, fn_args.data_accessor, tf_transform_output
    )

    model = _build_keras_model(dropout_rate=dropout_rate)
    callbacks = [
        tf.keras.callbacks.TensorBoard(
            log_dir=fn_args.model_run_dir,
            update_freq="batch",
            profile_batch=0,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_auc", mode="max", patience=3, restore_best_weights=True
        ),
    ]

    model.fit(
        train_dataset,
        validation_data=eval_dataset,
        steps_per_epoch=fn_args.train_steps,
        validation_steps=fn_args.eval_steps,
        epochs=10,
        callbacks=callbacks,
        verbose=2,
    )

    signatures = {
        "serving_default": _get_serve_tf_examples_fn(
            model, tf_transform_output
        ).get_concrete_function(
            tf.TensorSpec(shape=[None], dtype=tf.string, name="examples")
        )
    }
    model.save(fn_args.serving_model_dir, save_format="tf", signatures=signatures)
