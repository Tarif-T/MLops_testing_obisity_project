# COMP315 AI Software Test & MLOps — Term Project

**Project:** Automated obesity classification with TFX and Apache Airflow  
**Section:** [SECTION NUMBER]  
**Team:** [TEAM NUMBER]  
**Members:** [NAMES AND STUDENT NUMBERS]  
**Date:** [SUBMISSION DATE]

## Table of contents

1. Rationale and scope
2. Dataset and assumptions
3. Design
4. Data validation results
5. Model training and TensorBoard
6. TFMA performance and fairness
7. What-If analysis
8. Reflection and production recommendations
9. Conclusion
10. References
11. Appendices

## 1. Rationale and scope

The goal is to predict the supplied binary `Obese` outcome from eating habits,
physical characteristics, and lifestyle attributes. The main learning objective
is not merely to fit a classifier: it is to implement a repeatable, inspectable,
and deployment-gated ML workflow. TFX represents data, schema, validation,
transformation, model, evaluation, blessing, and pushed model outputs as tracked
artifacts. Apache Airflow schedules and monitors the components. TFMA evaluates
both aggregate quality and performance across meaningful subgroups.

The prototype covers ingestion, validation, feature engineering, training,
baseline resolution, sliced evaluation, fairness indicators, and conditional
deployment. It does not diagnose obesity, recommend treatment, or establish
causal relationships. Any real clinical use would require clinical validation,
privacy and safety reviews, substantially stronger representativeness evidence,
and continuous monitoring.

## 2. Dataset and assumptions

The supplied CSV contains 2,111 examples. The binary class distribution is
1,204 not-obese records (57.0%) and 907 obese records (43.0%), so extreme class
imbalance is not present. There are eight numeric features (`Age`, `Height`,
`Weight`, `FCVC`, `NCP`, `CH2O`, `FAF`, and `TUE`) and eight categorical
features (`Gender`, family history, `FAVC`, `SMOKE`, `CAEC`, `SCC`, `CALC`, and
`MTRANS`). The source README reports no missing values, observations from
Mexico, Peru, and Colombia, and a mixture of 23% real and 77% synthetically
generated records.

The CSV also contains `NObeyesdad`, the original seven-class weight-status
target. The binary `Obese` label was directly derived from this value. We assume
`NObeyesdad` would not be available independently at prediction time and exclude
it as target leakage. We retain `Weight` and `Height` because they are legitimate
measured inputs, while recognizing that they make the task close to learning a
BMI boundary and may dominate lifestyle signals.

Other assumptions are that the supplied row order is suitable for ExampleGen's
deterministic 2:1 span split, category spelling remains consistent, and a 0.5
decision threshold is acceptable for the classroom prototype. These assumptions
must be revisited for a real deployment.

## 3. Design

The pipeline contains the following directed flow:

```text
CsvExampleGen → StatisticsGen → SchemaGen → ExampleValidator
       │                               │
       └──────────────→ Transform → Trainer ───────────┐
                                                       ↓
LatestBlessedModel Resolver ─────────────────────→ Evaluator → Pusher
```

`CsvExampleGen` reads the data directory, creates a default 2:1 training/eval
split, and writes compressed TFRecords. `StatisticsGen` computes feature
distributions and missingness. `SchemaGen` infers types, domains, and shapes.
`ExampleValidator` compares each split to that schema. `Transform` applies the
same learned transformations during training and serving: z-score scaling for
numeric values and vocabulary lookup with an out-of-vocabulary bucket for
categorical values.

The Keras network embeds each categorical input, concatenates the embeddings
with scaled numeric inputs, and uses dense layers of 64 and 32 units with 20%
dropout. It optimizes binary cross entropy with Adam and logs loss, binary
accuracy, and AUC to TensorBoard. Early stopping monitors validation AUC.
The exported SavedModel accepts serialized raw `tf.Example` values and includes
the Transform graph, which prevents training-serving skew.

TFMA evaluates the overall dataset and slices by `Gender` and
`family_history_with_overweight`. Gender is a sensitive demographic feature;
family history is an interesting risk-factor grouping. Metrics include example
count, binary accuracy, AUC, precision, recall, a confusion matrix plot, and
Fairness Indicators at threshold 0.5. Candidates must reach the prototype floors
of 0.50 accuracy and 0.45 AUC. Later candidates must also improve both by at
least 0.0001 over the latest blessed model. These deliberately low floors let
the assignment demonstrate gated deployment on the supplied weak sample and do
not imply production readiness. Pusher copies only a blessed candidate.

## 4. Data validation results

Run `python inspect_artifacts.py` and paste the relevant console output and
schema excerpt here.

**Artifact URIs:** ExampleGen wrote artifact 2 with 1,381 training and 730
evaluation examples. StatisticsGen wrote artifact 4, SchemaGen artifact 5, and
ExampleValidator artifact 6 under `outputs/obesity_pipeline/`. The complete
absolute paths and feature summaries are saved in
`outputs/artifact_inspection.txt`.

**Observed result:** Both train and eval splits were HEALTHY with no anomalies.
All 18 columns were present with zero missing values. For example, training Age
ranged from 14 to 61 (mean 37.35), Weight from 39.0 to 172.9 kg (mean 105.6),
and the binary target mean was 0.4352. The eval target mean was 0.4192.

The expected schema contains 18 columns: 16 legitimate predictors, one original
seven-class target, and one binary label. String domains should list the known
categories, numeric columns should have the inferred numeric type and shape, and
the binary label should have values 0 and 1. A no-anomaly result does not prove
semantic correctness; it means the eval split conforms to a schema inferred
from the training statistics. Leakage, incorrect labels, duplicate rows, and
unrepresentative sampling can all pass schema validation.

**What validation caught or could catch:** Compared with visually scanning raw
CSV rows, the automated stage checks every value across both splits for type,
presence, domain, and distribution consistency. In future batches it would make
new categories, missing required inputs, numeric/type changes, or strong skew
visible before training. The important issue found during design—not by the
automatic schema check—was target leakage through `NObeyesdad`; this shows why
automated validation and domain review are complementary.

## 5. Model training and TensorBoard

Insert the TensorBoard Scalars screenshot here. In the controlled 0.20-dropout
run, early stopping ended after epoch 4 and restored the epoch-1 weights.

- Epoch-4 training loss was 0.6645; validation loss was 0.6932.
- Epoch-4 training accuracy was 0.6028; validation accuracy was 0.5625.
- Epoch-4 training AUC was 0.6204; validation AUC was 0.4904. The best
  validation AUC was 0.4930 at epoch 1.
- Fit diagnosis: training AUC rose while validation AUC remained near 0.50 and
  validation loss increased. This is mild overfitting on data with very weak
  usable signal, not evidence that a larger network is needed.

Overfitting would appear as continued training improvement while validation loss
rises or validation AUC declines. Underfitting would appear as weak and similar
training/validation performance. Early stopping limits unnecessary epochs but
does not replace validation on genuinely independent data.

## 6. TFMA performance and fairness

Execute `notebooks/tfma_analysis.ipynb`, capture each rendered view, and fill the
table from the actual run.

| Slice | Count | Accuracy | AUC | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Overall | 730 | 0.5753 | 0.4892 | 0.4474 | 0.0556 |
| Gender=Female | 362 | 0.6077 | 0.4483 | 0.3529 | 0.0438 |
| Gender=Male | 368 | 0.5435 | 0.5274 | 0.5238 | 0.0651 |
| family history=no | 383 | 0.5953 | 0.5261 | 0.4444 | 0.0789 |
| family history=yes | 347 | 0.5533 | 0.4516 | 0.4545 | 0.0325 |

**Interpretation:** The Female slice had the lowest AUC, 0.4483, which is 0.0409
below the already weak overall AUC. The Male slice had the lowest accuracy,
0.5435, which is 0.0318 below overall. Family-history=yes had recall of only
0.0325. All recalls were extremely low because the fitted scores rarely crossed
0.5; therefore, the apparently moderate accuracy mostly reflects predicting the
majority negative class and is not adequate evidence of usefulness.
Overall accuracy alone averages errors across groups and can hide differences in
false positives, false negatives, or ranking quality. For a health-related
classifier, false negatives and false positives have different consequences,
so accuracy and AUC must be read alongside recall, precision, and the confusion
matrix. A disparity is evidence for investigation, not proof that gender or
family history causes the outcome.

Potential causes of slice gaps include unequal real-data representation,
different feature distributions, unmeasured variables, and artifacts introduced
by synthetic oversampling. Responses include collecting consented,
representative data for underrepresented and intersectional groups; auditing
synthetic generation; checking label quality; calibrating thresholds with a
clearly stated objective; and monitoring slice metrics after release.

**Two-run comparison:** With the seed and every other setting fixed, dropout
0.10 produced accuracy 0.5685 and AUC 0.4869. Dropout 0.20 produced accuracy
0.5753 (+0.0068) and AUC 0.4892 (+0.0023). Female AUC moved only from 0.4477 to
0.4483. Both candidates were rejected against the earlier blessed baseline,
whose accuracy/AUC were 0.5521/0.4983: the candidates improved accuracy but
degraded AUC. The Resolver/Evaluator/Pusher gate therefore behaved correctly,
and neither hyperparameter result justifies deployment as an effective model.

## 7. What-If analysis

Run `python counterfactual_analysis.py`, use its near-threshold record in the
What-If UI, and insert three counterfactual screenshots plus the Performance &
Fairness threshold screenshot.

1. **Weight change:** For the selected near-threshold case, increasing Weight by
   20 kg to 155.5 changed predicted probability from 0.49998 to 0.47227.
   Interpret whether the direction is plausible and note that this is a model
   response, not proof that changing weight causes a particular clinical state.
2. **Physical activity change:** Setting `FAF` to 3 left the displayed
   probability unchanged at 0.49998 for this case.
   State whether the model reacts strongly or weakly and what that suggests
   about reliance on lifestyle variables relative to anthropometric variables.
3. **Family-history change:** Flipping family history to `no` changed probability
   from 0.49998 to 0.50205 and crossed the 0.5 class threshold. Explain
   whether a non-actionable inherited attribute materially changes the decision
   and whether that behavior is appropriate for the intended use.

**Threshold analysis:** On all 2,111 examples at threshold 0.5, the Female group
had TPR 0.2023 and FPR 0.1137; the Male group had TPR 0.2264 and FPR 0.1407.
At 0.4 the predicted-positive rates rose to 72.5% and 71.0%, while at 0.6 they
fell below 1.5%. This shows strong threshold sensitivity around a compressed,
poorly separated score distribution. Threshold selection trades false positives for
false negatives; it should be based on a defined use case and costs, never chosen
only to make one dashboard metric look equal.

**Partial dependence:** Screenshot `outputs/what_if/partial_dependence.html`.
The largest fitted trend was counterintuitive: mean predicted probability fell
from about 0.501 at the minimum Weight grid point to 0.383 at the maximum. FCVC,
FAF, and TUE trended upward modestly. These patterns reinforce that the sample
does not preserve a credible obesity relationship. Partial dependence averages predictions over combinations
that may not all be realistic and should not be read causally.

## 8. Reflection and production recommendations

**What ExampleValidator added.** It turns assumptions about data contracts into
repeatable checks and records results in MLMD. It can detect anomalies scattered
across thousands of rows that manual inspection would miss. It did not detect
the semantic leakage column, reinforcing the need for domain-informed review.

**What slicing added.** Aggregate performance answers how the model behaves on
average. Slicing reveals whether that average masks a weaker group and whether a
hyperparameter improvement is shared across groups. Fill in the concrete result
from Section 6 rather than making a generic fairness claim.

**What What-If added.** Counterfactuals expose local sensitivity: which changes
move an individual prediction and which barely matter. They can reveal unstable
decisions near 0.5 and excessive reliance on weight/height. They do not represent
real interventions unless the changed input is feasible and causal assumptions
are justified.

For production we would use time- or site-based train/validation/test splits;
add schema environments for training versus serving; validate drift and skew;
version data and code; tune and calibrate on an independent set; test the serving
signature; add model cards and approval ownership; protect health-related data;
monitor latency, input drift, calibration, and sliced outcomes; define rollback
and retraining policies; and use canary deployment rather than direct promotion.

The largest limitations are that 77% of records are reported as synthetic, the
population covers only three countries, the split is not an external clinical
validation cohort, and the target largely follows weight status. Gender is
binary in this dataset, excluding other identities. Country and socioeconomic
context are absent. The model therefore has limited external validity and must
not be described as a medical diagnostic system.

## 9. Conclusion

This project demonstrates a complete, auditable TFX workflow orchestrated by
Airflow. It validates data, applies reusable transformations, trains and logs a
Keras model, evaluates overall and sliced quality, compares against the latest
blessed baseline, and gates deployment. Its most important engineering lesson is
that pipeline success and high aggregate accuracy are necessary but insufficient:
semantic leakage review, slice analysis, counterfactual inspection, and honest
limitations are required to judge whether an ML system is trustworthy.

## 10. References

1. Palechor, F. M., & de la Hoz Manotas, A. (2019). *Estimation of Obesity
   Levels Based On Eating Habits and Physical Condition*. UCI Machine Learning
   Repository. https://doi.org/10.24432/C5H31Z
2. TensorFlow. *TFX User Guide*. https://www.tensorflow.org/tfx/guide
3. TensorFlow. *TensorFlow Data Validation*. https://www.tensorflow.org/tfx/data_validation/get_started
4. TensorFlow. *TensorFlow Transform*. https://www.tensorflow.org/tfx/transform/get_started
5. TensorFlow. *TensorFlow Model Analysis*. https://www.tensorflow.org/tfx/model_analysis/get_started
6. Apache Software Foundation. *Apache Airflow Documentation*. https://airflow.apache.org/docs/

## 11. Appendices

- Appendix 1: `MEETING_REGISTER.md`, completed with actual meetings.
- Appendix 2: Airflow run and task-log screenshots.
- Appendix 3: TensorBoard screenshots.
- Appendix 4: TFMA and What-If screenshots.
- Appendix 5: source-code listing or repository link and team peer evaluation.
