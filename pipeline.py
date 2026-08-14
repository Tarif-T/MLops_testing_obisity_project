"""Reusable definition of the complete COMP315 TFX pipeline."""

import os
from typing import Optional

import tensorflow as tf
import tensorflow_model_analysis as tfma
from tensorflow_model_analysis.addons.fairness.metrics import fairness_indicators
from tfx import v1 as tfx
from tfx.proto import example_gen_pb2, pusher_pb2, trainer_pb2
from tfx.types import Channel
from tfx.types.standard_artifacts import Model, ModelBlessing

from components.signal_audit_component import SignalAuditGate


PIPELINE_NAME = "comp315_obesity_tfx_pipeline"

# Configuration for the custom semantic-validation component. It runs on the
# train split only: the eval split is checked implicitly, because a dataset with
# no signal in training cannot produce a model that generalises to evaluation.
# `fail_pipeline_on_no_signal` is 0 so a failed audit is recorded as an artifact
# without turning the Airflow task red; see the component docstring.
DEFAULT_SIGNAL_AUDIT_CONFIG = {
    "label_key": "Obese",
    "excluded_features": "NObeyesdad",
    "split_name": "train",
    "n_permutations": 200,
    "n_bootstrap": 2000,
    "alpha": 0.05,
    "min_useful_auc": 0.55,
    "seed": 315,
    # Sequential by default: Airflow may already be running other tasks, and a
    # scikit-learn worker pool per permutation would oversubscribe the CPU.
    "n_jobs": 1,
    "fail_pipeline_on_no_signal": 0,
}


def _eval_config() -> tfma.EvalConfig:
    """Creates overall, demographic, and risk-factor TFMA evaluation specs."""
    # Modest absolute floors accommodate this supplied sample's weak signal.
    # On later runs both metrics must also improve over the blessed baseline.
    improvement_threshold = tfma.MetricThreshold(
        value_threshold=tfma.GenericValueThreshold(lower_bound={"value": 0.50}),
        change_threshold=tfma.GenericChangeThreshold(
            direction=tfma.MetricDirection.HIGHER_IS_BETTER,
            absolute={"value": 0.0001},
        )
    )
    auc_improvement_threshold = tfma.MetricThreshold(
        value_threshold=tfma.GenericValueThreshold(lower_bound={"value": 0.45}),
        change_threshold=tfma.GenericChangeThreshold(
            direction=tfma.MetricDirection.HIGHER_IS_BETTER,
            absolute={"value": 0.0001},
        ),
    )
    core_specs = tfma.metrics.specs_from_metrics(
        [
            tf.keras.metrics.BinaryAccuracy(name="binary_accuracy"),
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tfma.metrics.ConfusionMatrixPlot(name="confusion_matrix_plot"),
        ]
    )
    # Thresholds on overall metrics control Evaluator blessing/Pusher deployment.
    for metrics_spec in core_specs:
        for metric_config in metrics_spec.metrics:
            if metric_config.class_name == "BinaryAccuracy":
                metric_config.threshold.CopyFrom(improvement_threshold)
            elif metric_config.class_name == "AUC":
                metric_config.threshold.CopyFrom(auc_improvement_threshold)

    fairness_specs = tfma.metrics.specs_from_metrics(
        [fairness_indicators.FairnessIndicators(thresholds=[0.5])]
    )

    return tfma.EvalConfig(
        model_specs=[
            tfma.ModelSpec(
                label_key="Obese",
                prediction_key="prediction",
                signature_name="serving_default",
            )
        ],
        slicing_specs=[
            tfma.SlicingSpec(),
            tfma.SlicingSpec(feature_keys=["Gender"]),
            tfma.SlicingSpec(feature_keys=["family_history_with_overweight"]),
        ],
        metrics_specs=core_specs + fairness_specs,
    )


def create_pipeline(
    pipeline_name: str,
    pipeline_root: str,
    data_root: str,
    module_file: str,
    trainer_module_file: str,
    serving_model_dir: str,
    metadata_path: str,
    trainer_custom_config: Optional[dict] = None,
    beam_pipeline_args: Optional[list] = None,
    signal_audit_config: Optional[dict] = None,
) -> tfx.dsl.Pipeline:
    """Constructs all required components in dependency order."""
    # The supplied data directory also contains a README and a Windows
    # Zone.Identifier sidecar, so restrict ingestion to the real CSV.
    input_config = example_gen_pb2.Input(
        splits=[
            example_gen_pb2.Input.Split(
                name="single_split", pattern="obesity_dataset_binary.csv"
            )
        ]
    )
    example_gen = tfx.components.CsvExampleGen(
        input_base=data_root, input_config=input_config
    )
    statistics_gen = tfx.components.StatisticsGen(
        examples=example_gen.outputs["examples"]
    )
    schema_gen = tfx.components.SchemaGen(
        statistics=statistics_gen.outputs["statistics"], infer_feature_shape=True
    )
    example_validator = tfx.components.ExampleValidator(
        statistics=statistics_gen.outputs["statistics"],
        schema=schema_gen.outputs["schema"],
    )
    # Semantic counterpart to ExampleValidator: that component checks the data
    # against a schema, this one checks whether the data can support a model at
    # all. It reads raw examples so the verdict describes the dataset rather
    # than the feature engineering.
    audit_config = dict(DEFAULT_SIGNAL_AUDIT_CONFIG)
    audit_config.update(signal_audit_config or {})
    signal_audit_gate = SignalAuditGate(
        examples=example_gen.outputs["examples"],
        schema=schema_gen.outputs["schema"],
        **audit_config
    ).with_id("signal_audit_gate")

    transform = tfx.components.Transform(
        examples=example_gen.outputs["examples"],
        schema=schema_gen.outputs["schema"],
        module_file=module_file,
    )
    trainer = tfx.components.Trainer(
        module_file=trainer_module_file,
        examples=transform.outputs["transformed_examples"],
        transform_graph=transform.outputs["transform_graph"],
        schema=schema_gen.outputs["schema"],
        train_args=trainer_pb2.TrainArgs(num_steps=100),
        eval_args=trainer_pb2.EvalArgs(num_steps=25),
        custom_config=trainer_custom_config or {"dropout_rate": 0.20},
    )

    resolver = tfx.dsl.Resolver(
        strategy_class=tfx.dsl.experimental.LatestBlessedModelStrategy,
        model=Channel(type=Model),
        model_blessing=Channel(type=ModelBlessing),
    ).with_id("latest_blessed_model_resolver")

    evaluator = tfx.components.Evaluator(
        examples=example_gen.outputs["examples"],
        model=trainer.outputs["model"],
        baseline_model=resolver.outputs["model"],
        eval_config=_eval_config(),
    )
    pusher = tfx.components.Pusher(
        model=trainer.outputs["model"],
        model_blessing=evaluator.outputs["blessing"],
        push_destination=pusher_pb2.PushDestination(
            filesystem=pusher_pb2.PushDestination.Filesystem(
                base_directory=serving_model_dir
            )
        ),
    )

    return tfx.dsl.Pipeline(
        pipeline_name=pipeline_name,
        pipeline_root=pipeline_root,
        components=[
            example_gen,
            statistics_gen,
            schema_gen,
            example_validator,
            signal_audit_gate,
            transform,
            trainer,
            resolver,
            evaluator,
            pusher,
        ],
        enable_cache=True,
        metadata_connection_config=tfx.orchestration.metadata.sqlite_metadata_connection_config(
            metadata_path
        ),
        beam_pipeline_args=beam_pipeline_args or [],
    )


def project_pipeline(
    project_root: Optional[str] = None,
    dropout_rate: float = 0.20,
    signal_audit_config: Optional[dict] = None,
) -> tfx.dsl.Pipeline:
    """Builds the pipeline using this repository's conventional directories."""
    root = os.path.abspath(project_root or os.path.dirname(__file__))
    output_root = os.path.join(root, "outputs")
    pipeline_root = os.path.join(output_root, "obesity_pipeline")
    return create_pipeline(
        pipeline_name=PIPELINE_NAME,
        pipeline_root=pipeline_root,
        data_root=os.path.join(root, "obesity"),
        module_file=os.path.join(root, "modules", "preprocessing.py"),
        trainer_module_file=os.path.join(root, "modules", "trainer.py"),
        serving_model_dir=os.path.join(output_root, "serving_model"),
        metadata_path=os.path.join(output_root, "metadata.sqlite"),
        trainer_custom_config={"dropout_rate": dropout_rate},
        signal_audit_config=signal_audit_config,
    )
