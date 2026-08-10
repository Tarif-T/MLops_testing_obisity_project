"""Tests for the signal audit.

These deliberately import only `modules.signal_audit`, never TensorFlow or TFX,
so the statistical core stays verifiable in a plain Python environment. The
audit is validated against two synthetic datasets with known answers: one where
the label is pure noise (the gate must fail) and one where a feature genuinely
predicts the label (the gate must pass). A checker that cannot detect real
signal would be useless, so both directions are asserted.
"""

import unittest

import numpy as np
import pandas as pd

from modules import signal_audit


# Kept small so the suite stays fast; the permutation test dominates runtime.
FAST = dict(n_permutations=30, n_bootstrap=200)


def _noise_frame(n=400, seed=0):
    """Well-formed data whose label is independent of every feature."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "Height": rng.uniform(1.45, 1.98, n),
            "Weight": rng.uniform(39.0, 173.0, n),
            "Gender": rng.choice(["Male", "Female"], n),
            "CAEC": rng.choice(["no", "Sometimes", "Frequently", "Always"], n),
            "Obese": rng.integers(0, 2, n),
        }
    )


def _signal_frame(n=400, seed=0):
    """Same shape, but Weight actually separates the classes."""
    rng = np.random.default_rng(seed)
    label = rng.integers(0, 2, n)
    return pd.DataFrame(
        {
            "Height": rng.uniform(1.45, 1.98, n),
            # A clear but noisy shift, so the task is learnable without being
            # trivially separable.
            "Weight": np.where(label == 1, 110.0, 70.0) + rng.normal(0, 12.0, n),
            "Gender": rng.choice(["Male", "Female"], n),
            "CAEC": rng.choice(["no", "Sometimes", "Frequently", "Always"], n),
            "Obese": label,
        }
    )


FEATURES = ["Height", "Weight", "Gender", "CAEC"]


class EncodingTest(unittest.TestCase):
    def test_string_columns_are_encoded_and_marked_discrete(self):
        frame = _noise_frame()
        matrix, discrete = signal_audit.encode_features(frame, FEATURES)
        self.assertEqual(matrix.shape, (len(frame), len(FEATURES)))
        self.assertTrue(np.isfinite(matrix).all())
        # Gender and CAEC are text; Height and Weight are continuous.
        self.assertFalse(discrete[FEATURES.index("Height")])
        self.assertTrue(discrete[FEATURES.index("Gender")])
        self.assertTrue(discrete[FEATURES.index("CAEC")])

    def test_low_cardinality_floats_are_treated_as_discrete(self):
        # FCVC-style columns are stored as 1.0/2.0/3.0 but are categorical.
        frame = pd.DataFrame({"FCVC": [1.0, 2.0, 3.0] * 10})
        _, discrete = signal_audit.encode_features(frame, ["FCVC"])
        self.assertTrue(discrete[0])


class BaselineTest(unittest.TestCase):
    def test_majority_baseline_uses_the_larger_class(self):
        y = np.array([0] * 57 + [1] * 43)
        self.assertAlmostEqual(signal_audit.majority_baseline_accuracy(y), 0.57)

    def test_poisson_tail_matches_closed_form(self):
        # P(X >= 1) for lambda = 0.8 is 1 - exp(-0.8).
        self.assertAlmostEqual(
            signal_audit._poisson_tail(1, 0.8), 1.0 - np.exp(-0.8), places=10
        )
        self.assertAlmostEqual(signal_audit._poisson_tail(0, 0.8), 1.0)


class BootstrapTest(unittest.TestCase):
    def test_interval_brackets_a_perfect_ranking(self):
        y = np.array([0] * 50 + [1] * 50)
        scores = np.concatenate([np.zeros(50), np.ones(50)])
        low, high = signal_audit.bootstrap_auc_interval(y, scores, n_bootstrap=200)
        self.assertGreater(low, 0.9)
        self.assertLessEqual(high, 1.0)

    def test_interval_contains_chance_for_random_scores(self):
        rng = np.random.default_rng(1)
        y = rng.integers(0, 2, 300)
        low, high = signal_audit.bootstrap_auc_interval(
            y, rng.random(300), n_bootstrap=300
        )
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.5)


class GateTest(unittest.TestCase):
    def test_gate_fails_on_a_dataset_with_no_signal(self):
        result = signal_audit.audit(
            _noise_frame(), label_key="Obese", feature_keys=FEATURES, **FAST
        )
        self.assertFalse(result.passed)
        self.assertGreater(result.permutation_p_value, result.alpha)
        self.assertFalse(result.ci_excludes_chance)

    def test_gate_passes_on_a_dataset_with_real_signal(self):
        result = signal_audit.audit(
            _signal_frame(), label_key="Obese", feature_keys=FEATURES, **FAST
        )
        self.assertTrue(result.passed)
        self.assertLessEqual(result.permutation_p_value, result.alpha)
        self.assertGreater(result.observed_auc, result.min_useful_auc)
        self.assertIn("Weight", result.informative_features)

    def test_permuted_labels_centre_the_null_on_chance(self):
        result = signal_audit.audit(
            _noise_frame(), label_key="Obese", feature_keys=FEATURES, **FAST
        )
        # The null distribution must sit at 0.5; if it does not, the permutation
        # scheme is leaking information and every p-value is untrustworthy.
        self.assertAlmostEqual(result.permutation_null_mean_auc, 0.5, delta=0.05)

    def test_single_class_label_is_rejected(self):
        frame = _noise_frame()
        frame["Obese"] = 0
        with self.assertRaises(ValueError):
            signal_audit.audit(
                frame, label_key="Obese", feature_keys=FEATURES, **FAST
            )

    def test_result_serialises_to_json_and_markdown(self):
        result = signal_audit.audit(
            _noise_frame(), label_key="Obese", feature_keys=FEATURES, **FAST
        )
        import json

        payload = json.loads(result.to_json())
        self.assertEqual(payload["label_key"], "Obese")
        self.assertIn("passed", payload)
        self.assertIn("NO SIGNAL DETECTED", result.to_markdown())


class DomainCheckTest(unittest.TestCase):
    def test_bmi_check_detects_a_coherent_obesity_label(self):
        rng = np.random.default_rng(2)
        height = rng.uniform(1.5, 1.9, 300)
        weight = rng.uniform(45, 150, 300)
        bmi = weight / height ** 2
        # A faithful label: obesity defined from BMI, as in clinical practice.
        y = (bmi >= 30).astype(int)
        frame = pd.DataFrame({"Height": height, "Weight": weight})
        checks = signal_audit.bmi_coherence(frame, y)
        self.assertGreater(checks["bmi_auc"], 0.99)
        self.assertGreater(checks["bmi_who_threshold_accuracy"], 0.99)

    def test_bmi_check_is_skipped_when_columns_are_absent(self):
        frame = pd.DataFrame({"Age": [20, 30, 40]})
        self.assertEqual(signal_audit.bmi_coherence(frame, np.array([0, 1, 0])), {})


if __name__ == "__main__":
    unittest.main()
