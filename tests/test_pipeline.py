"""Fast checks for the pipeline graph and leakage controls."""

import unittest
from unittest import mock
import tensorflow as tf

import pipeline
from airflow_exec_task_runner import ExecTaskRunner
from airflow.task.task_runner.standard_task_runner import StandardTaskRunner
from modules import preprocessing, trainer


class PipelineTest(unittest.TestCase):
    def test_airflow_runner_forces_fresh_interpreter(self):
        self.assertTrue(issubclass(ExecTaskRunner, StandardTaskRunner))
        runner = object.__new__(ExecTaskRunner)
        process = object()
        runner._start_by_exec = mock.Mock(return_value=process)

        runner.start()

        runner._start_by_exec.assert_called_once_with()
        self.assertIs(runner.process, process)

    def test_all_required_components_are_present(self):
        graph = pipeline.project_pipeline()
        ids = {component.id for component in graph.components}
        self.assertEqual(
            {
                "CsvExampleGen",
                "StatisticsGen",
                "SchemaGen",
                "ExampleValidator",
                "signal_audit_gate",
                "Transform",
                "Trainer",
                "latest_blessed_model_resolver",
                "Evaluator",
                "Pusher",
            },
            ids,
        )

    def test_signal_audit_gate_reads_raw_examples_and_does_not_block(self):
        gate = _signal_audit_gate()
        # The audit must describe the dataset, so it consumes ExampleGen output
        # rather than Transform output.
        self.assertIn("examples", gate.inputs)
        self.assertIn("schema", gate.inputs)
        # A failed audit must not turn the DAG red in the classroom pipeline;
        # the demonstration depends on every other component still passing.
        self.assertEqual(0, gate.exec_properties["fail_pipeline_on_no_signal"])
        self.assertEqual("NObeyesdad", gate.exec_properties["excluded_features"])


def _signal_audit_gate(**overrides):
    """Builds the pipeline through its public API and returns the audit gate.

    Configuration is exercised through `project_pipeline`, the same entry point
    the Airflow DAG and the local runner use, rather than by calling the
    component constructor directly.
    """
    graph = pipeline.project_pipeline(signal_audit_config=overrides or None)
    return next(c for c in graph.components if c.id == "signal_audit_gate")


class SignalAuditConfigurationTest(unittest.TestCase):
    """Custom `signal_audit_config` values must reach the component."""

    def test_default_split_is_the_train_split(self):
        self.assertEqual("train", _signal_audit_gate().exec_properties["split_name"])

    def test_defaults_reach_exec_properties_unchanged(self):
        gate = _signal_audit_gate()
        for key, expected in pipeline.DEFAULT_SIGNAL_AUDIT_CONFIG.items():
            self.assertEqual(
                expected,
                gate.exec_properties[key],
                msg="default for '{}' did not reach the component".format(key),
            )

    def test_default_parallelism_is_sequential(self):
        # Airflow may already be running tasks concurrently, so the audit must
        # not spawn a worker pool per permutation unless asked to.
        self.assertEqual(1, _signal_audit_gate().exec_properties["n_jobs"])

    def test_split_name_can_be_overridden(self):
        gate = _signal_audit_gate(split_name="eval")
        self.assertEqual("eval", gate.exec_properties["split_name"])

    def test_n_permutations_can_be_overridden(self):
        gate = _signal_audit_gate(n_permutations=25)
        self.assertEqual(25, gate.exec_properties["n_permutations"])

    def test_fail_pipeline_on_no_signal_can_be_overridden(self):
        # This is the switch a production deployment would flip.
        gate = _signal_audit_gate(fail_pipeline_on_no_signal=1)
        self.assertEqual(1, gate.exec_properties["fail_pipeline_on_no_signal"])

    def test_n_jobs_can_be_overridden(self):
        self.assertEqual(-1, _signal_audit_gate(n_jobs=-1).exec_properties["n_jobs"])

    def test_multiple_overrides_apply_together(self):
        gate = _signal_audit_gate(
            split_name="eval",
            n_permutations=10,
            alpha=0.01,
            min_useful_auc=0.70,
            fail_pipeline_on_no_signal=1,
        )
        self.assertEqual("eval", gate.exec_properties["split_name"])
        self.assertEqual(10, gate.exec_properties["n_permutations"])
        self.assertAlmostEqual(0.01, gate.exec_properties["alpha"])
        self.assertAlmostEqual(0.70, gate.exec_properties["min_useful_auc"])
        self.assertEqual(1, gate.exec_properties["fail_pipeline_on_no_signal"])

    def test_partial_override_leaves_other_defaults_intact(self):
        # create_pipeline merges the override onto the defaults rather than
        # replacing them, so an unrelated key must survive.
        gate = _signal_audit_gate(n_permutations=10)
        self.assertEqual(10, gate.exec_properties["n_permutations"])
        self.assertEqual(
            pipeline.DEFAULT_SIGNAL_AUDIT_CONFIG["seed"],
            gate.exec_properties["seed"],
        )
        self.assertEqual("NObeyesdad", gate.exec_properties["excluded_features"])

    def test_overrides_do_not_mutate_the_module_level_defaults(self):
        before = dict(pipeline.DEFAULT_SIGNAL_AUDIT_CONFIG)
        _signal_audit_gate(split_name="eval", n_permutations=1)
        self.assertEqual(before, pipeline.DEFAULT_SIGNAL_AUDIT_CONFIG)


    def test_eval_config_has_overall_and_two_feature_slices(self):
        config = pipeline._eval_config()
        keys = [tuple(spec.feature_keys) for spec in config.slicing_specs]
        self.assertIn((), keys)
        self.assertIn(("Gender",), keys)
        self.assertIn(("family_history_with_overweight",), keys)


    def test_derived_multiclass_target_is_not_a_model_input(self):
        all_features = preprocessing.NUMERIC_FEATURE_KEYS + preprocessing.CATEGORICAL_FEATURE_KEYS
        self.assertNotIn(preprocessing.LEAKAGE_KEY, all_features)
        self.assertNotIn(preprocessing.LABEL_KEY, all_features)


    def test_keras_model_accepts_all_transformed_predictors(self):
        model = trainer._build_keras_model(dropout_rate=0.10)
        batch = {}
        for key in preprocessing.NUMERIC_FEATURE_KEYS:
            batch[preprocessing.transformed_name(key)] = tf.zeros((2, 1), tf.float32)
        for key in preprocessing.CATEGORICAL_FEATURE_KEYS:
            batch[preprocessing.transformed_name(key)] = tf.zeros((2, 1), tf.int64)
        output = model(batch)
        self.assertEqual(output.shape, (2, 1))


if __name__ == "__main__":
    unittest.main()
