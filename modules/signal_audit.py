"""Statistical audit that decides whether a dataset carries learnable signal.

ExampleValidator answers a *structural* question: do the values match the
declared types, domains, presence, and distribution expectations? It cannot
answer the *semantic* question this module targets: are the features related to
the label at all? A table of well-formed, in-domain, non-missing values whose
label is statistically independent of every feature passes every schema check
and still cannot support a useful model. That failure mode is invisible to
StatisticsGen, SchemaGen, and ExampleValidator, and it is not caught by the
Evaluator either, because TFMA compares a candidate against fixed thresholds and
against the previous blessed model -- never against the question "is this better
than guessing?".

The audit therefore asks three questions the rest of the pipeline never asks:

1. Does a reference model beat the majority-class baseline?
2. Is its cross-validated AUC distinguishable from the AUC it obtains after the
   labels are randomly permuted? (A permutation test of the null hypothesis
   "features and label are independent".)
3. Does the AUC confidence interval exclude 0.5?

This module depends only on numpy/pandas/scikit-learn so it can run outside a
TensorFlow environment -- in unit tests, in CI, or on a laptop before the
pipeline is ever installed. `components/signal_audit_component.py` wraps it as a
TFX component that emits the result as a tracked ML Metadata artifact.
"""

import json
import math
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.preprocessing import OrdinalEncoder


DEFAULT_SEED = 315
# A permutation test resolves p-values no finer than 1/(n+1); 200 permutations
# gives a smallest attainable p of 0.005, which is ample for an alpha of 0.05.
DEFAULT_PERMUTATIONS = 200
DEFAULT_BOOTSTRAPS = 2000
DEFAULT_ALPHA = 0.05
# A model can be statistically distinguishable from random and still be useless.
# This is the practical floor a candidate must clear to be worth deploying.
DEFAULT_MIN_USEFUL_AUC = 0.55
# scikit-learn already parallelises internally, and the permutation loop refits
# the estimator hundreds of times. Spawning a worker pool per iteration
# oversubscribes the CPU on a laptop or a shared CI runner, so the default is
# sequential and callers opt in to parallelism explicitly.
DEFAULT_N_JOBS = 1

# Tier boundaries for interpreting how well BMI alone separates the classes.
# Obesity is clinically defined from BMI, so these thresholds describe how
# closely a label tracks that definition.
BMI_COHERENT_AUC = 0.9
BMI_MODERATE_AUC = 0.7


@dataclass
class AuditResult:
    """Outcome of a signal audit, safe to serialise into an artifact."""

    n_examples: int
    n_features: int
    label_key: str
    positive_rate: float
    majority_baseline_accuracy: float
    observed_auc: float
    observed_accuracy: float
    accuracy_lift_over_majority: float
    permutation_null_mean_auc: float
    permutation_null_p95_auc: float
    permutation_p_value: float
    n_permutations: int
    auc_ci_low: float
    auc_ci_high: float
    ci_excludes_chance: bool
    alpha: float
    min_useful_auc: float
    passed: bool
    reasons: List[str] = field(default_factory=list)
    feature_mutual_information: Dict[str, float] = field(default_factory=dict)
    mutual_information_null_p95: float = 0.0
    informative_features: List[str] = field(default_factory=list)
    domain_checks: Dict[str, float] = field(default_factory=dict)
    # One of "coherent", "moderate", "incoherent", or "" when no domain check ran.
    bmi_coherence_tier: str = ""
    n_jobs: int = DEFAULT_N_JOBS

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def to_markdown(self) -> str:
        """Renders a reviewer-facing summary for the report appendix."""
        verdict = "SIGNAL DETECTED" if self.passed else "NO SIGNAL DETECTED"
        lines = [
            "# Signal audit",
            "",
            "**Verdict: {}**".format(verdict),
            "",
            "| Check | Value |",
            "|---|---:|",
            "| Examples | {} |".format(self.n_examples),
            "| Features | {} |".format(self.n_features),
            "| Positive rate | {:.4f} |".format(self.positive_rate),
            "| Majority-class accuracy | {:.4f} |".format(
                self.majority_baseline_accuracy
            ),
            "| Reference model accuracy | {:.4f} |".format(self.observed_accuracy),
            "| Accuracy lift over majority | {:+.4f} |".format(
                self.accuracy_lift_over_majority
            ),
            "| Reference model AUC | {:.4f} |".format(self.observed_auc),
            "| AUC 95% CI | [{:.4f}, {:.4f}] |".format(
                self.auc_ci_low, self.auc_ci_high
            ),
            "| Permuted-label mean AUC | {:.4f} |".format(
                self.permutation_null_mean_auc
            ),
            "| Permuted-label 95th pct AUC | {:.4f} |".format(
                self.permutation_null_p95_auc
            ),
            "| Permutation p-value ({} permutations) | {:.4f} |".format(
                self.n_permutations, self.permutation_p_value
            ),
            "| Features above MI noise floor | {} |".format(
                len(self.informative_features)
            ),
            "",
        ]
        if self.domain_checks:
            lines.append("## Domain coherence")
            lines.append("")
            lines.append("| Check | Value |")
            lines.append("|---|---:|")
            for key in sorted(self.domain_checks):
                lines.append("| {} | {:.4f} |".format(key, self.domain_checks[key]))
            lines.append("| bmi_coherence_tier | {} |".format(self.bmi_coherence_tier))
            lines.append("")
        lines.append("## Findings")
        lines.append("")
        for reason in self.reasons:
            lines.append("- {}".format(reason))
        lines.append("")
        return "\n".join(lines)


def _poisson_tail(k: int, lam: float) -> float:
    """P(X >= k) for X ~ Poisson(lam), computed without a SciPy dependency.

    Used to judge whether a count of "significant" features is larger than the
    number multiple comparisons would produce from noise alone.
    """
    if lam <= 0.0:
        return 0.0 if k > 0 else 1.0
    cumulative = 0.0
    term = math.exp(-lam)
    for i in range(k):
        cumulative += term
        term *= lam / (i + 1)
    return max(0.0, min(1.0, 1.0 - cumulative))


def _default_estimator(seed: int) -> HistGradientBoostingClassifier:
    """A flexible, low-tuning reference learner.

    Gradient boosting is used rather than a linear model so that a negative
    result cannot be dismissed as "the model was not expressive enough": it
    captures non-linearities and interactions without feature engineering.
    """
    return HistGradientBoostingClassifier(max_iter=100, random_state=seed)


def encode_features(
    frame: pd.DataFrame, feature_keys: Sequence[str]
) -> "tuple[np.ndarray, np.ndarray]":
    """Ordinal-encodes object columns and returns a dense matrix.

    Returns:
      The encoded matrix and a boolean mask marking discrete columns, which
      `mutual_info_classif` needs to choose the right estimator per feature.
    """
    subset = frame.loc[:, list(feature_keys)]
    discrete_mask = np.zeros(len(feature_keys), dtype=bool)
    columns = []
    for position, key in enumerate(feature_keys):
        column = subset[key]
        # `is_numeric_dtype` rather than a comparison against `object`, because
        # pandas 3 stores text in an Arrow-backed string dtype, not object.
        if not pd.api.types.is_numeric_dtype(column):
            encoded = OrdinalEncoder().fit_transform(
                column.astype(str).to_numpy().reshape(-1, 1)
            )
            columns.append(encoded.reshape(-1))
            discrete_mask[position] = True
        else:
            values = column.to_numpy(dtype=float)
            columns.append(values)
            # Few distinct values means the column is effectively categorical
            # even when it is stored as a float (e.g. FCVC is 1.0/2.0/3.0).
            discrete_mask[position] = np.unique(values).size <= 10
    return np.column_stack(columns), discrete_mask


def decode_bytes_column(values: np.ndarray) -> np.ndarray:
    """Decodes a parsed tf.Example column to text without a Python-level loop.

    `tf.io.parse_example` returns string features as numpy arrays of `bytes`.
    Decoding those one element at a time is the obvious approach and is what
    this replaced; `np.char.decode` does the same work in one vectorised call.

    Non-byte columns are returned untouched, so numeric features skip the
    conversion entirely. Note that `values.astype(str)` is *not* a valid
    shortcut here: on an object array of bytes it produces the literal text
    ``b'Male'`` rather than ``Male``.

    This lives in the TensorFlow-free module so it can be unit tested without a
    TFX install; `components/signal_audit_component.py` is its only caller.
    """
    if values.dtype.kind == "S":
        return np.char.decode(values, "utf-8")
    if values.dtype == object:
        # Object arrays hold bytes when they come from a tf.string tensor, but
        # may already hold str if a caller passes plain Python data.
        if values.size and isinstance(values.flat[0], bytes):
            return np.char.decode(values.astype("S"), "utf-8")
    return values


def majority_baseline_accuracy(y: np.ndarray) -> float:
    """Accuracy of always predicting the most frequent class."""
    positive_rate = float(np.mean(y))
    return max(positive_rate, 1.0 - positive_rate)


def bootstrap_auc_interval(
    y: np.ndarray,
    scores: np.ndarray,
    n_bootstrap: int = DEFAULT_BOOTSTRAPS,
    alpha: float = DEFAULT_ALPHA,
    seed: int = DEFAULT_SEED,
) -> "tuple[float, float]":
    """Percentile bootstrap confidence interval for AUC.

    Resamples with replacement over examples. Draws that lose a class entirely
    are skipped because AUC is undefined for them.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    values = []
    for _ in range(n_bootstrap):
        index = rng.integers(0, n, size=n)
        resampled = y[index]
        if resampled.min() == resampled.max():
            continue
        values.append(roc_auc_score(resampled, scores[index]))
    if not values:
        return (float("nan"), float("nan"))
    low = float(np.percentile(values, 100 * alpha / 2.0))
    high = float(np.percentile(values, 100 * (1.0 - alpha / 2.0)))
    return (low, high)


def permutation_test(
    X: np.ndarray,
    y: np.ndarray,
    estimator=None,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    n_splits: int = 5,
    seed: int = DEFAULT_SEED,
    n_jobs: int = DEFAULT_N_JOBS,
) -> "tuple[float, np.ndarray, float]":
    """Tests the null hypothesis that features and label are independent.

    The observed statistic is cross-validated AUC. The null distribution is
    built by refitting the same estimator with the same folds on randomly
    permuted labels, which destroys any feature-label relationship while leaving
    the marginal distributions and class balance untouched.

    `n_jobs` is passed to every `cross_val_score` call, including the observed
    one, so the observed statistic and the null distribution are computed under
    identical conditions. It affects scheduling only, never the arithmetic: the
    folds are fixed by `seed` and the permutations are drawn from a single
    seeded generator in a fixed order, so the result is identical for any
    `n_jobs`. The default is sequential because this loop refits the estimator
    `n_permutations * n_splits` times and scikit-learn's own backend already
    uses multiple threads; a worker pool per iteration oversubscribes the CPU.

    Returns:
      Observed AUC, the null AUC distribution, and the one-sided p-value.
    """
    estimator = estimator or _default_estimator(seed)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    observed = float(
        np.mean(
            cross_val_score(
                clone(estimator), X, y, cv=cv, scoring="roc_auc", n_jobs=n_jobs
            )
        )
    )

    rng = np.random.default_rng(seed)
    null = np.empty(n_permutations, dtype=float)
    for i in range(n_permutations):
        permuted = rng.permutation(y)
        null[i] = np.mean(
            cross_val_score(
                clone(estimator), X, permuted, cv=cv, scoring="roc_auc", n_jobs=n_jobs
            )
        )
    # The +1 correction keeps the p-value strictly positive: an observed value
    # never seen in the null is reported as 1/(n+1), not as an impossible 0.
    p_value = float((1 + np.sum(null >= observed)) / (n_permutations + 1))
    return observed, null, p_value


def mutual_information_with_noise_floor(
    X: np.ndarray,
    y: np.ndarray,
    feature_keys: Sequence[str],
    discrete_mask: np.ndarray,
    n_shuffles: int = 20,
    seed: int = DEFAULT_SEED,
) -> "tuple[Dict[str, float], float]":
    """Per-feature mutual information compared against a permuted-label floor.

    Mutual information estimated from a finite sample is biased upward, and the
    bias grows with cardinality, so a raw MI above zero proves nothing. The
    floor is the 95th percentile of MI computed on shuffled labels, i.e. the
    largest value this estimator routinely produces from pure noise.
    """
    scores = mutual_info_classif(
        X, y, discrete_features=discrete_mask, random_state=seed
    )
    information = {key: float(value) for key, value in zip(feature_keys, scores)}

    rng = np.random.default_rng(seed)
    null_values = []
    for _ in range(n_shuffles):
        permuted = rng.permutation(y)
        null_values.extend(
            mutual_info_classif(
                X, permuted, discrete_features=discrete_mask, random_state=seed
            ).tolist()
        )
    floor = float(np.percentile(null_values, 95)) if null_values else 0.0
    return information, floor


def bmi_coherence(
    frame: pd.DataFrame,
    y: np.ndarray,
    height_key: str = "Height",
    weight_key: str = "Weight",
) -> Dict[str, float]:
    """Domain sanity check specific to an obesity label.

    Obesity is clinically defined from BMI, so on any faithful obesity dataset
    BMI alone must separate the classes almost perfectly. An AUC near 0.5 here
    is direct evidence that the label was not generated from the body
    measurements in the same rows.
    """
    if height_key not in frame.columns or weight_key not in frame.columns:
        return {}
    height = frame[height_key].to_numpy(dtype=float)
    weight = frame[weight_key].to_numpy(dtype=float)
    bmi = weight / np.square(height)
    who_threshold_prediction = (bmi >= 30.0).astype(int)
    return {
        "bmi_auc": float(roc_auc_score(y, bmi)),
        "bmi_who_threshold_accuracy": float(np.mean(who_threshold_prediction == y)),
        "bmi_mean_positive": float(np.mean(bmi[y == 1])),
        "bmi_mean_negative": float(np.mean(bmi[y == 0])),
    }


def describe_bmi_coherence(bmi_auc: float) -> "tuple[str, str]":
    """Interprets a measured BMI AUC, without presuming the conclusion.

    An earlier version of this function stated that the label "was not derived
    from the body measurements" regardless of the value it was given, which is
    only true at the low end. The interpretation now follows the measurement:

    * >= 0.9  the label tracks BMI closely, as a faithful obesity label should;
    * >= 0.7  BMI is clearly predictive but does not fully determine the label;
    * <  0.7  weaker than a BMI-derived label would produce, which is a
              data-coherence concern rather than a statement about noise.

    Returns:
      A ``(tier, explanation)`` pair. The tier is one of ``coherent``,
      ``moderate``, or ``incoherent`` and is stable enough to assert on.
    """
    if bmi_auc >= BMI_COHERENT_AUC:
        return (
            "coherent",
            "BMI alone scores AUC {:.4f} against the label. Obesity is clinically "
            "defined from BMI, and a relationship this strong is what a faithful "
            "obesity label looks like: the label is coherent with the body "
            "measurements recorded in the same row.".format(bmi_auc),
        )
    if bmi_auc >= BMI_MODERATE_AUC:
        return (
            "moderate",
            "BMI alone scores AUC {:.4f} against the label. BMI is clearly "
            "predictive, but it does not fully determine the label, so additional "
            "factors, label noise, or thresholds differing from the standard BMI "
            "cut-offs also influence how the label was assigned.".format(bmi_auc),
        )

    explanation = (
        "BMI alone scores AUC {:.4f} against the label. Obesity is clinically "
        "defined from BMI, so a faithful obesity label would normally show a much "
        "stronger relationship than this; the weak association is a semantic "
        "data-coherence concern about how the label was generated.".format(bmi_auc)
    )
    if bmi_auc < 0.5:
        # Worth separating: an inverted relationship is stronger evidence of
        # incoherence than a merely weak one, and it cannot be explained by a
        # noisy-but-real BMI effect.
        explanation += (
            " The association is in fact inverted (AUC below 0.5): rows with higher "
            "BMI are less likely to carry the positive label, which cannot be "
            "explained by a weak but genuine BMI effect."
        )
    return ("incoherent", explanation)


def audit(
    frame: pd.DataFrame,
    label_key: str,
    feature_keys: Sequence[str],
    estimator=None,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    n_bootstrap: int = DEFAULT_BOOTSTRAPS,
    alpha: float = DEFAULT_ALPHA,
    min_useful_auc: float = DEFAULT_MIN_USEFUL_AUC,
    seed: int = DEFAULT_SEED,
    run_domain_checks: bool = True,
    n_jobs: int = DEFAULT_N_JOBS,
) -> AuditResult:
    """Runs every check and returns a single pass/fail decision.

    The gate passes only when the dataset shows a feature-label relationship
    that is both statistically detectable and practically large enough to be
    worth deploying.

    `n_jobs` controls scikit-learn parallelism only and does not affect the
    verdict; see `permutation_test` for why it defaults to sequential.
    """
    y = frame[label_key].to_numpy(dtype=int)
    if np.unique(y).size < 2:
        raise ValueError("Label '{}' has fewer than two classes.".format(label_key))
    X, discrete_mask = encode_features(frame, feature_keys)

    estimator = estimator or _default_estimator(seed)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    out_of_fold = cross_val_predict(
        clone(estimator), X, y, cv=cv, method="predict_proba", n_jobs=n_jobs
    )[:, 1]
    observed_accuracy = float(np.mean((out_of_fold >= 0.5).astype(int) == y))
    baseline_accuracy = majority_baseline_accuracy(y)

    observed_auc, null, p_value = permutation_test(
        X,
        y,
        estimator=estimator,
        n_permutations=n_permutations,
        seed=seed,
        n_jobs=n_jobs,
    )
    ci_low, ci_high = bootstrap_auc_interval(
        y, out_of_fold, n_bootstrap=n_bootstrap, alpha=alpha, seed=seed
    )
    information, mi_floor = mutual_information_with_noise_floor(
        X, y, feature_keys, discrete_mask, seed=seed
    )
    informative = sorted(
        (key for key, value in information.items() if value > mi_floor),
        key=lambda key: information[key],
        reverse=True,
    )
    domain = (
        bmi_coherence(frame, y) if run_domain_checks else {}
    )

    ci_excludes_chance = bool(ci_low > 0.5 or ci_high < 0.5)
    detectable = p_value <= alpha
    useful = observed_auc >= min_useful_auc
    passed = bool(detectable and useful and ci_excludes_chance)

    reasons = []
    if detectable:
        reasons.append(
            "Permutation test rejects independence (p={:.4f} <= alpha={:.2f}): the "
            "features carry information about the label.".format(p_value, alpha)
        )
    else:
        reasons.append(
            "Permutation test cannot reject independence (p={:.4f} > alpha={:.2f}): "
            "cross-validated AUC {:.4f} is indistinguishable from the {:.4f} the same "
            "model reaches on randomly shuffled labels.".format(
                p_value, alpha, observed_auc, float(np.mean(null))
            )
        )
    if ci_excludes_chance:
        reasons.append(
            "The 95% AUC confidence interval [{:.4f}, {:.4f}] excludes 0.5.".format(
                ci_low, ci_high
            )
        )
    else:
        reasons.append(
            "The 95% AUC confidence interval [{:.4f}, {:.4f}] contains 0.5, so random "
            "ranking is a statistically compatible explanation of this model.".format(
                ci_low, ci_high
            )
        )
    if not useful:
        reasons.append(
            "AUC {:.4f} is below the practical floor of {:.2f}; even a real effect this "
            "small would not justify deployment.".format(observed_auc, min_useful_auc)
        )
    reasons.append(
        "Reference model accuracy {:.4f} versus majority-class baseline {:.4f} "
        "(lift {:+.4f}).".format(
            observed_accuracy, baseline_accuracy, observed_accuracy - baseline_accuracy
        )
    )
    if informative:
        # A 95th-percentile floor is exceeded by 5% of pure-noise features by
        # construction, so a raw count means nothing on its own. Compare it
        # against the Poisson tail: how often would noise alone produce at least
        # this many exceedances across this many features?
        expected_false_positives = 0.05 * len(feature_keys)
        tail = _poisson_tail(len(informative), expected_false_positives)
        reasons.append(
            "{} feature(s) exceed the mutual-information noise floor of {:.4f}: {}. "
            "Across {} features, {:.1f} exceedances are expected by chance alone and "
            "noise produces at least {} of them {:.0%} of the time, so this is {} "
            "evidence of a real association.".format(
                len(informative),
                mi_floor,
                ", ".join(informative),
                len(feature_keys),
                expected_false_positives,
                len(informative),
                tail,
                "not" if tail > alpha else "weak but non-trivial",
            )
        )
    else:
        reasons.append(
            "No feature exceeds the mutual-information noise floor of {:.4f}; every "
            "per-feature association is within what this estimator produces from "
            "shuffled labels.".format(mi_floor)
        )
    bmi_tier = ""
    if domain:
        bmi_tier, bmi_explanation = describe_bmi_coherence(domain["bmi_auc"])
        reasons.append(bmi_explanation)

    return AuditResult(
        n_examples=int(len(frame)),
        n_features=len(feature_keys),
        label_key=label_key,
        positive_rate=float(np.mean(y)),
        majority_baseline_accuracy=baseline_accuracy,
        observed_auc=observed_auc,
        observed_accuracy=observed_accuracy,
        accuracy_lift_over_majority=observed_accuracy - baseline_accuracy,
        permutation_null_mean_auc=float(np.mean(null)),
        permutation_null_p95_auc=float(np.percentile(null, 95)),
        permutation_p_value=p_value,
        n_permutations=n_permutations,
        auc_ci_low=ci_low,
        auc_ci_high=ci_high,
        ci_excludes_chance=ci_excludes_chance,
        alpha=alpha,
        min_useful_auc=min_useful_auc,
        passed=passed,
        reasons=reasons,
        feature_mutual_information=information,
        mutual_information_null_p95=mi_floor,
        informative_features=informative,
        domain_checks=domain,
        bmi_coherence_tier=bmi_tier,
        n_jobs=n_jobs,
    )
