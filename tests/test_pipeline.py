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
                "Transform",
                "Trainer",
                "latest_blessed_model_resolver",
                "Evaluator",
                "Pusher",
            },
            ids,
        )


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
