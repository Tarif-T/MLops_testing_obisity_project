# Signal audit — semantic validation beyond the schema

**Author:** Aboud Abdalla (301488460)
**Component:** `signal_audit_gate` (`components/signal_audit_component.py`)
**Reproduce:** `python run_signal_audit.py` (no TensorFlow required, ~18 minutes;
add `--n-jobs -1` for ~9 minutes and identical numbers)

## 1. The problem this addresses

Our pipeline can report complete success on a dataset that cannot support a
model. Each stage is individually correct and collectively blind:

| Stage | What it checks | What it cannot see |
|---|---|---|
| StatisticsGen | Distributions, missingness | Whether features relate to the label |
| SchemaGen | Types, domains, presence | Same |
| ExampleValidator | Data vs. a schema **inferred from that same data** | A self-consistent nonsense table raises no anomaly |
| Evaluator (TFMA) | Fixed thresholds; candidate vs. previous blessed model | Whether the candidate beats *chance* |

The Evaluator gap is the sharpest. On our 57/43 class split, a model that always
predicts "not obese" scores 0.57 accuracy. Any absolute threshold below that is
cleared by a model that has learned nothing at all. Because the pipeline blesses
and pushes on that basis, the end state is a green DAG, a blessed model, and a
deployed artifact — all for a model with no predictive content.

This component asks the question no other stage asks: **is there any signal
here, and is it larger than chance?**

## 2. Method

Four independent checks, run on raw ExampleGen output so the verdict describes
the dataset rather than our feature engineering.

**Permutation test (primary).** The observed statistic is 5-fold cross-validated
AUC from a gradient-boosted reference model. Gradient boosting is used
deliberately: a negative result cannot then be dismissed as "the model was not
expressive enough." The null distribution is built by refitting the same model
on 200 randomly permuted label vectors, which destroys any feature–label
relationship while leaving marginal distributions and class balance untouched.
The p-value uses the standard +1 correction, so the smallest attainable value is
1/201.

**Bootstrap confidence interval.** 2,000 percentile bootstrap resamples over the
out-of-fold predictions give a 95% CI for AUC. If that interval contains 0.5,
random ranking remains a statistically compatible explanation of the model.

**Mutual information against a noise floor.** MI estimated from a finite sample
is biased upward, and the bias grows with cardinality, so a raw MI above zero
proves nothing. The floor is the 95th percentile of MI computed on shuffled
labels. Counts above the floor are then judged against a Poisson tail, because a
95th-percentile floor is exceeded by 5% of pure-noise features by construction.

**Domain coherence.** Obesity is clinically *defined* from BMI, so on any
faithful obesity dataset BMI alone must separate the classes almost perfectly.
This is a dataset-specific check, and the most direct one available.

## 3. Results

Run on all 2,111 rows, 16 features, `NObeyesdad` excluded as leakage, seed 315.

| Check | Value | Reading |
|---|---:|---|
| Majority-class accuracy | 0.5703 | The bar to beat |
| Reference model accuracy | 0.5277 | **Below** the majority baseline |
| Accuracy lift over majority | −0.0426 | Worse than a constant predictor |
| Reference model AUC | 0.5068 | |
| AUC 95% CI | [0.4798, 0.5310] | **Contains 0.5** |
| Permuted-label mean AUC | 0.5000 | Null centred exactly on chance |
| Permuted-label 95th pct AUC | 0.5272 | |
| **Permutation p-value** (200 perms) | **0.3483** | Cannot reject independence |
| Features above MI noise floor | 1 of 16 | 0.8 expected by chance |

**Domain coherence**

| Check | Value | Expected on a faithful dataset |
|---|---:|---|
| BMI alone, AUC vs. label | 0.4722 | ≥ 0.9 (the "coherent" tier) |
| WHO threshold (BMI ≥ 30) accuracy | 0.4619 | ≈ 1.0 |
| Mean BMI, obese rows | 36.08 | Should far exceed the negative class |
| Mean BMI, non-obese rows | 37.53 | **Higher than the obese class** |
| Coherence tier | `incoherent` | `coherent` |

The audit grades BMI coherence on the measured AUC rather than assuming a
verdict: ≥ 0.9 is `coherent`, ≥ 0.7 is `moderate` (predictive but not
determinative), and below 0.7 is `incoherent`. Values below 0.5 are reported
separately as an *inverted* relationship, which is what this dataset shows and
which cannot be explained by a weak-but-genuine BMI effect.

## 4. Interpretation

**The dataset contains no learnable signal.** A cross-validated AUC of 0.5068 is
indistinguishable from the 0.5000 the same model achieves on randomly shuffled
labels (p = 0.3483). The reference model's accuracy is *below* the majority-class
baseline, meaning it is actively worse than a constant predictor. The confidence
interval contains 0.5. All three tests agree.

**The BMI result is conclusive.** Obesity is defined from BMI. On this data, BMI
alone scores AUC 0.4722 against the label, the WHO threshold classifies at 0.4619
— worse than always guessing the majority class — and the *non-obese* rows have a
higher mean BMI (37.53) than the obese rows (36.08). The label was not derived
from the body measurements in the same row. The dataset README explains why: this
is a synthetic sample "with the same structure as" UCI 544, and the generator
appears to have drawn features independently of the label.

**Nothing else in the pipeline detects this.** ExampleValidator reports HEALTHY on
both splits, and it is right to: every value is well-formed, in-domain, and
present. Schema validation is a structural contract, not a semantic one. This is
the concrete answer to the reflection question "what did ExampleValidator catch
that you would have missed?" — for this dataset, the honest answer is *nothing
that mattered*, and knowing precisely where that boundary lies is the point.

**Consequence for our reported metrics.** The team's reported 0.5753 accuracy is
the majority-class rate (0.5703) plus noise, not evidence of learning. Any
slice-level "fairness gap" we report is sampling variation around chance, and
should be described that way rather than as a demographic disparity. Our
Evaluator floors of 0.50 accuracy / 0.45 AUC are below the majority baseline, so
they cannot reject a constant predictor — the audit exists precisely because a
threshold set that low is not a real gate.

## 5. Design decisions

**The gate does not fail the pipeline by default.**
`fail_pipeline_on_no_signal` is 0, so a failed audit is published as an artifact
and as component outputs without turning the Airflow task red. This is
deliberate. An automatically red DAG would obscure the far more interesting
demonstration: every other component reports success. In production this would be
set to 1 so a broken upstream feed cannot reach the Trainer.

**It runs on raw examples, not transformed ones.** The question is about the
dataset. Auditing after Transform would conflate a bad dataset with bad feature
engineering.

**Verdicts are written to ML Metadata as custom properties** (`verdict`,
`passed`, `permutation_p_value`, `observed_auc`, `accuracy_lift_over_majority`),
so a downstream approval step can query the decision without opening the payload.

**The statistical core has no TensorFlow dependency.** `modules/signal_audit.py`
imports only numpy/pandas/scikit-learn, so it is testable in CI and reproducible
by a reviewer who has not installed TFX. `scikit-learn` is pinned in
`requirements.txt` because TFX does not pull it in transitively.

**Parallelism is opt-in.** The permutation loop refits the estimator
`n_permutations * n_splits` times, so requesting a worker pool per permutation
oversubscribes an Airflow worker or a CI runner. `n_jobs` defaults to 1 and is
configurable. It changes scheduling only: re-running the full audit sequentially
reproduced every statistic above to 16 significant figures.

**The component logs a one-line summary, not the report.** The full Markdown and
JSON stay in the artifact; the Airflow task log gets the verdict and headline
metrics, plus each finding at warning level when the gate fails.

## 6. Validation of the checker itself

A detector that always says "no signal" would produce the result above and be
worthless. `tests/test_signal_audit.py` therefore asserts **both** directions
against synthetic data with known answers:

- `test_gate_fails_on_a_dataset_with_no_signal` — independent label ⇒ gate fails.
- `test_gate_passes_on_a_dataset_with_real_signal` — `Weight` genuinely separates
  the classes ⇒ gate passes, p ≤ α, and `Weight` is identified as informative.
- `test_permuted_labels_centre_the_null_on_chance` — the null must sit at 0.5;
  if it did not, the permutation scheme would be leaking and every p-value
  untrustworthy.
- `test_bmi_check_detects_a_coherent_obesity_label` — on a synthetic dataset
  where obesity *is* defined from BMI, the domain check returns AUC > 0.99,
  confirming the 0.4722 measured on real data is a property of the data and not
  a bug in the check.

30 tests, all passing.

## 7. Production recommendations

1. Set `fail_pipeline_on_no_signal=1` in any non-teaching deployment.
2. Set the Evaluator's absolute accuracy floor **above** the majority-class rate,
   never below it. A threshold under the base rate cannot reject a constant model.
3. Track the audit verdict as a monitored metric across runs; a drop toward
   chance is an early signal of a broken feature pipeline or a join failure
   upstream, and appears here well before it appears in business metrics.
4. Run the audit against incoming production batches, not only training data.
