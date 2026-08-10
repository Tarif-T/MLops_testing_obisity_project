"""Fast checks for the pipeline graph and leakage controls."""

import unittest
import tensorflow as tf

import pipeline
from modules import preprocessing, trainer


class PipelineTest(unittest.TestCase):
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
        graph = pipeline.project_pipeline()
        gate = next(c for c in graph.components if c.id == "signal_audit_gate")
        # The audit must describe the dataset, so it consumes ExampleGen output
        # rather than Transform output.
        self.assertIn("examples", gate.inputs)
        self.assertIn("schema", gate.inputs)
        # A failed audit must not turn the DAG red in the classroom pipeline;
        # the demonstration depends on every other component still passing.
        self.assertEqual(0, gate.exec_properties["fail_pipeline_on_no_signal"])
        self.assertEqual("NObeyesdad", gate.exec_properties["excluded_features"])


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
