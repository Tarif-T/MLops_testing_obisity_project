"""Custom TFX component that gates the pipeline on evidence of learnable signal.

Why this component exists
-------------------------
The stock pipeline can report complete success on a dataset whose label is
independent of every feature:

* StatisticsGen/SchemaGen describe the data without judging it.
* ExampleValidator compares data against a schema inferred *from that same
  data*, so a self-consistent nonsense table raises no anomaly.
* Evaluator compares a candidate against fixed thresholds and against the
  previous blessed model. Neither comparison asks whether the candidate beats
  chance, and on a 57/43 split a model that always predicts the majority class
  scores 0.57 accuracy, clearing any threshold set below that.

The result is a green DAG, a blessed model, and a pushed artifact for a model
that has learned nothing. This component adds the missing question and records
the answer in ML Metadata alongside every other artifact.

It reads raw ExampleGen output rather than transformed examples, because the
question is about the dataset, not about the feature engineering applied to it.

Blocking behaviour
------------------
`fail_pipeline_on_no_signal` defaults to False. A failed audit is published as
an artifact and as component outputs, but does not turn the task red. That is
deliberate: the audit is advisory evidence for a human reviewer, and an
automatically red DAG would hide the far more interesting fact that every other
component reports success. In a production deployment this would be set to True
so that a broken upstream feed cannot reach the Trainer.
"""

import collections
import os

import numpy as np
import pandas as pd
import tensorflow as tf
from absl import logging
from tensorflow_transform.tf_metadata import schema_utils
from tfx import v1 as tfx
from tfx.types import artifact as tfx_artifact
from tfx.types import artifact_utils, standard_artifacts
from tfx.utils import io_utils

from modules import signal_audit


class SignalAuditReport(tfx_artifact.Artifact):
    """Artifact holding the JSON and Markdown rendering of an audit."""

    TYPE_NAME = "SignalAuditReport"


def _split_to_dataframe(split_uri: str, feature_spec: dict) -> pd.DataFrame:
    """Materialises one ExampleGen split as a pandas DataFrame.

    Each batch contributes one numpy array per feature and the arrays are
    concatenated once at the end, so no per-value Python loop runs: byte
    decoding is vectorised in `signal_audit.decode_bytes_column`.

    The datasets in this course are small enough to hold in memory. That is the
    real scaling limit here, not the decoding: a production version would sample
    or push the whole computation into Beam rather than materialising a frame.
    """
    files = tf.io.gfile.glob(os.path.join(split_uri, "*"))
    if not files:
        raise FileNotFoundError("No TFRecord files under {}".format(split_uri))
    chunks = collections.defaultdict(list)
    dataset = tf.data.TFRecordDataset(files, compression_type="GZIP").batch(1024)
    for batch in dataset:
        parsed = tf.io.parse_example(batch, feature_spec)
        for key, tensor in parsed.items():
            if isinstance(tensor, tf.sparse.SparseTensor):
                # A VarLenFeature yields one row per example; every feature in
                # this dataset is single-valued, so densifying is lossless.
                tensor = tf.sparse.to_dense(
                    tensor,
                    default_value=b"" if tensor.dtype == tf.string else 0,
                )
            values = tensor.numpy()
            if values.ndim > 1:
                values = values[:, 0]
            chunks[key].append(signal_audit.decode_bytes_column(values))
    return pd.DataFrame(
        {key: np.concatenate(parts) for key, parts in chunks.items()}
    )


@tfx.dsl.components.component
def SignalAuditGate(
    examples: tfx.dsl.components.InputArtifact[standard_artifacts.Examples],
    schema: tfx.dsl.components.InputArtifact[standard_artifacts.Schema],
    report: tfx.dsl.components.OutputArtifact[SignalAuditReport],
    label_key: tfx.dsl.components.Parameter[str],
    excluded_features: tfx.dsl.components.Parameter[str],
    split_name: tfx.dsl.components.Parameter[str],
    n_permutations: tfx.dsl.components.Parameter[int],
    n_bootstrap: tfx.dsl.components.Parameter[int],
    alpha: tfx.dsl.components.Parameter[float],
    min_useful_auc: tfx.dsl.components.Parameter[float],
    seed: tfx.dsl.components.Parameter[int],
    n_jobs: tfx.dsl.components.Parameter[int],
    fail_pipeline_on_no_signal: tfx.dsl.components.Parameter[int],
) -> tfx.dsl.components.OutputDict(
    passed=int, permutation_p_value=float, observed_auc=float, verdict=str
):
    """Audits one ExampleGen split and publishes the verdict as an artifact.

    Args:
      examples: Raw examples from ExampleGen.
      schema: Schema inferred by SchemaGen, used to parse the TFRecords.
      report: Output artifact receiving `signal_audit.json` and `.md`.
      label_key: Name of the binary label column.
      excluded_features: Comma-separated columns to drop before auditing, for
        leakage or identifier columns.
      split_name: Which ExampleGen split to audit.
      n_permutations: Label permutations used to build the null distribution.
      n_bootstrap: Bootstrap resamples used for the AUC confidence interval.
      alpha: Significance level for both the permutation test and the interval.
      min_useful_auc: Practical AUC floor a dataset must clear to pass.
      seed: Random seed, so the verdict is reproducible across runs.
      n_jobs: scikit-learn parallelism for the permutation loop. Defaults to 1
        because Airflow may already be running several tasks concurrently;
        it changes scheduling only, never the verdict.
      fail_pipeline_on_no_signal: Non-zero raises on failure, turning the task
        red. Zero records the failure without blocking downstream components.
    """
    schema_proto = io_utils.SchemaReader().read(
        io_utils.get_only_uri_in_dir(schema.uri)
    )
    feature_spec = schema_utils.schema_as_feature_spec(schema_proto).feature_spec
    split_uri = artifact_utils.get_split_uri([examples], split_name)
    frame = _split_to_dataframe(split_uri, feature_spec)

    excluded = {
        name.strip() for name in excluded_features.split(",") if name.strip()
    }
    feature_keys = [
        column
        for column in frame.columns
        if column != label_key and column not in excluded
    ]

    result = signal_audit.audit(
        frame,
        label_key=label_key,
        feature_keys=feature_keys,
        n_permutations=n_permutations,
        n_bootstrap=n_bootstrap,
        alpha=alpha,
        min_useful_auc=min_useful_auc,
        seed=seed,
        n_jobs=n_jobs,
    )

    tf.io.gfile.makedirs(report.uri)
    with tf.io.gfile.GFile(os.path.join(report.uri, "signal_audit.json"), "w") as f:
        f.write(result.to_json())
    with tf.io.gfile.GFile(os.path.join(report.uri, "signal_audit.md"), "w") as f:
        f.write(result.to_markdown())

    verdict = "SIGNAL_DETECTED" if result.passed else "NO_SIGNAL_DETECTED"
    # Custom properties make the verdict queryable in ML Metadata without
    # opening the payload, which is how a downstream approval step would read it.
    report.set_string_custom_property("verdict", verdict)
    report.set_string_custom_property("split", split_name)
    report.set_int_custom_property("passed", int(result.passed))
    report.set_float_custom_property("permutation_p_value", result.permutation_p_value)
    report.set_float_custom_property("observed_auc", result.observed_auc)
    report.set_float_custom_property(
        "accuracy_lift_over_majority", result.accuracy_lift_over_majority
    )

    # Log a compact summary rather than the full Markdown report: this lands in
    # the Airflow task log, which is read in a browser and is not the right
    # place for a multi-page document. The complete report is in the artifact.
    logging.info(
        "Signal audit [%s] split=%s verdict=%s | AUC=%.4f (95%% CI %.4f-%.4f) "
        "permutation p=%.4f over %d permutations | accuracy=%.4f vs majority "
        "baseline %.4f (lift %+.4f) | informative features %d/%d",
        report.uri,
        split_name,
        verdict,
        result.observed_auc,
        result.auc_ci_low,
        result.auc_ci_high,
        result.permutation_p_value,
        result.n_permutations,
        result.observed_accuracy,
        result.majority_baseline_accuracy,
        result.accuracy_lift_over_majority,
        len(result.informative_features),
        result.n_features,
    )
    if result.bmi_coherence_tier:
        logging.info(
            "Signal audit domain check: BMI coherence tier=%s (BMI AUC %.4f)",
            result.bmi_coherence_tier,
            result.domain_checks.get("bmi_auc", float("nan")),
        )
    if not result.passed:
        # The individual findings are short lines and are the actionable part of
        # a failure, so they are worth logging even though the report is not.
        for reason in result.reasons:
            logging.warning("Signal audit finding: %s", reason)

    if fail_pipeline_on_no_signal and not result.passed:
        raise ValueError(
            "Signal audit failed on split '{}': permutation p={:.4f}, AUC={:.4f}. "
            "Set fail_pipeline_on_no_signal=0 to record this without blocking.".format(
                split_name, result.permutation_p_value, result.observed_auc
            )
        )

    return {
        "passed": int(result.passed),
        "permutation_p_value": float(result.permutation_p_value),
        "observed_auc": float(result.observed_auc),
        "verdict": verdict,
    }
