# Production-Oriented Obesity Classification with TFX and Airflow

COMP315 Term Project Final Report

- Section: [TEAM TO COMPLETE]
- Team: [TEAM TO COMPLETE]
- Members and student numbers: [TEAM TO COMPLETE]
- Submission date: [TEAM TO COMPLETE]
- Repository branch: `agent/fix-airflow-tfx-deadlock`

## Table of Contents

Generated automatically in the DOCX and PDF versions.

## Executive Summary

This project implements a complete binary obesity-classification workflow with TensorFlow Extended (TFX), Apache Airflow, TensorFlow Transform, TensorFlow Model Analysis (TFMA), TensorBoard, ML Metadata (MLMD), and a filesystem Pusher. The pipeline ingests 2,111 observations, validates and transforms 18 schema fields, trains a mixed-input Keras neural network, evaluates overall and sliced performance, compares the candidate with the latest blessed baseline, and pushes only a blessed model.

The primary operational defect was not a Transform or ExampleValidator algorithm error. Airflow 2.2.5 forked a scheduler/task process after TFX DAG parsing had already initialized TensorFlow native threads. The Transform child could then wait indefinitely on a lock whose owning thread no longer existed. A custom ExecTaskRunner now starts each raw task command in a clean interpreter. The verified Airflow run debug_exec_runner_20260809T1608 completed all nine tasks successfully; Transform returned code 0 and ExampleValidator produced zero anomalies for both train and eval splits.

The model is a valid course prototype, not a production-ready clinical classifier. Candidate accuracy is 0.5753 and AUC is 0.4892 on 730 evaluation examples. Training AUC rises while validation AUC stays around 0.49, showing weak generalization. Gender and family-history slices expose material differences hidden by the overall score, while threshold analysis shows that operational behavior changes sharply between 0.4 and 0.6. These results motivate better features, stronger baselines, repeated validation, calibrated thresholds, and monitoring before deployment.

## 1. Deliverables Audit

The attached assignment was treated as the source of truth. The matrix distinguishes evidence completed from repository artifacts from items that cannot be truthfully invented without team input.

| Requirement | Status | Evidence / remaining action |
| --- | --- | --- |
| Source code and requirements | Complete | Pipeline, modules, Airflow DAG, tests, requirements.txt |
| Full all-green Airflow DAG | Complete | Embedded real UI screenshot from successful run |
| Individual task success log | Complete | Embedded Transform log ending with return code 0 |
| One-page ExampleValidator summary | Complete | Embedded summary; train/eval anomaly count = 0 |
| TFMA overall, slices, fairness, two runs | Notebook wired for native interactive widgets; execution evidence pending | `notebooks/tfma_analysis.ipynb` now renders the required TFMA slicing and fairness widgets, but it must be executed in the course TFX environment and saved with its outputs. |
| TensorBoard train/validation loss, accuracy, AUC | Complete | Real TensorBoard Scalars screenshots and interpretation |
| Three counterfactuals + fairness threshold | Supporting analysis complete; native UI evidence pending | Three reproducible experiments and threshold table are available. Native What-If Tool screenshots still need to be captured and labelled separately. |
| Feature distributions / PDPs | Complete | Four partial-dependence plots embedded |
| Two-to-three-page reflection | Complete | Section 10 answers all five required questions |
| Cover, TOC, rationale, research, design, conclusion, assumptions, references | Complete | Included in this report |
| Meeting register | Blocked on team records | Template included; replace placeholders with actual meetings and assignments |
| Presentation ≤ 8 slides | Partial | report/PRESENTATION_OUTLINE.md exists; final slide deck not found |
| Peer evaluation, ZIP naming, final submission | Not verifiable | Complete outside the repository using the course submission instructions |

Submission warning: do not label the generated counterfactual plots as native What-If Tool screenshots. Open the trained SavedModel in WIT, reproduce the same three changes, and capture the Performance & Fairness threshold view. Likewise, execute and save the updated TFMA notebook so the native interactive slicing and fairness widgets are present before packaging the final ZIP.

## 2. Rationale and Scope

The goal is to demonstrate a production-shaped ML lifecycle rather than only train a notebook model. TFX supplies typed artifacts, lineage, component boundaries, caching, and promotion decisions. Airflow supplies scheduling and task-level observability. This separation makes data validation, transformation, training, evaluation, and deployment independently inspectable.

The supplied CSV contains the original seven-class label NObeyesdad and the derived binary label Obese. NObeyesdad is deliberately excluded from training because using it would leak the answer. The model uses eight numeric predictors and eight categorical predictors. It predicts whether a record belongs to an obesity class under the assignment's binary definition; it must not be interpreted as a diagnosis or medical recommendation.

- In scope: repeatable ingestion, validation, transformation, Keras training, TensorBoard logging, TFMA slices and fairness metrics, baseline comparison, blessing, pushing, counterfactual analysis, and Airflow orchestration.
- Out of scope: clinical validation, causal inference, external population generalization, protected-attribute policy approval, online serving infrastructure, and automated drift monitoring.
- Primary success criterion: a fully traceable pipeline run plus honest analysis of model quality and limitations, not a high headline accuracy alone.

## 3. System and Pipeline Design

### 3.1 Component flow

```text
CsvExampleGen → StatisticsGen → SchemaGen → ExampleValidator
                           └→ Transform → Trainer → Evaluator → Pusher
                                         Resolver ────────┘
All artifacts and executions → MLMD SQLite
```

| Component | Responsibility | Key output |
| --- | --- | --- |
| CsvExampleGen | Reads only obesity_dataset_binary.csv and creates the default 2:1 train/eval split | TFRecord Examples |
| StatisticsGen | Computes per-feature distributions and descriptive statistics | ExampleStatistics |
| SchemaGen | Infers types, domains, presence, and shapes | Schema |
| ExampleValidator | Compares each split with the schema | Anomalies |
| Transform | Fits z-score and vocabulary transforms and applies them consistently | TransformGraph + transformed examples |
| Trainer | Builds, fits, evaluates, logs, and exports Keras SavedModel | Model + TensorBoard logs |
| Resolver | Finds the latest model carrying a blessing | Baseline Model and ModelBlessing |
| Evaluator | Runs TFMA overall and sliced metrics; compares candidate and baseline | Evaluation + blessing |
| Pusher | Copies only a blessed model to the serving directory | PushedModel |

### 3.2 Code and function map

| File / function | Explanation |
| --- | --- |
| pipeline.py::_eval_config | Defines overall, Gender, and family-history slices; accuracy/AUC/precision/recall/confusion matrix/fairness metrics; blessing thresholds. |
| pipeline.py::create_pipeline | Plain reusable constructor for all TFX components, SQLite MLMD, caching, and Beam arguments. |
| pipeline.py::project_pipeline | Resolves repository paths and injects dropout_rate into Trainer custom_config. |
| modules/preprocessing.py::preprocessing_fn | Z-score scales numeric inputs, vocabulary-encodes categorical inputs with an OOV bucket, casts the label, and excludes the leakage column. |
| modules/trainer.py::_input_fn | Creates batched prefetched datasets from transformed Examples using the TFX data accessor. |
| modules/trainer.py::_build_keras_model | Combines numeric tensors with categorical embeddings, then Dense(64) → Dropout → Dense(32) → sigmoid. |
| modules/trainer.py::_get_serve_tf_examples_fn | Builds a serving signature that accepts serialized raw tf.Example records and applies the saved transform graph. |
| modules/trainer.py::run_fn | Sets a seed, reads custom configuration, trains with TensorBoard and EarlyStopping, and exports the SavedModel. |
| airflow_exec_task_runner.py::ExecTaskRunner.start | Uses Airflow's subprocess/exec path instead of forking an initialized TensorFlow process. |
| counterfactual_analysis.py | Loads the latest SavedModel, changes selected features, computes grouped rates over thresholds, and generates PDP data. |

### 3.3 Training controls

TrainArgs(num_steps=100) means each training epoch consumes exactly 100 dataset batches. EvalArgs(num_steps=25) means each validation pass consumes 25 batches. With batch size 32, one epoch processes up to 3,200 training examples with repetition managed by the input pipeline, and each validation pass evaluates up to 800 example occurrences. These values control steps, not the number of source rows or epochs. model.fit allows up to 10 epochs, while EarlyStopping can stop earlier when val_auc fails to improve for three epochs.

Dropout(0.20) randomly zeros 20% of the 64-unit hidden representation during training and rescales the remaining activations. The intent is regularization: it prevents the network from depending on a small set of co-adapted hidden units. Twenty percent is a moderate starting point, not a proven optimum. The required second run uses 0.10 to make one controlled comparison. Results show that 0.20 slightly improved accuracy over 0.10 but did not solve the near-random validation AUC, so the core limitation is weak generalization rather than insufficient dropout alone.

## 4. Debugging Investigation and Fixes

### 4.1 Why Transform appeared to hang

Airflow 2.2.5 StandardTaskRunner uses os.fork on Linux. Importing the TFX DAG imports TensorFlow, which starts native threads before the task is forked. After a multithreaded process forks, only the calling thread survives in the child; mutexes held by vanished threads may remain locked. Transform performs Beam/TensorFlow Transform work and was the first component to exercise the affected native runtime heavily, so it waited indefinitely without producing a normal Python exception.

The fix is deliberately small: ExecTaskRunner subclasses StandardTaskRunner and selects its existing _start_by_exec implementation. Each task therefore starts in a fresh interpreter. The Airflow environment sets AIRFLOW__CORE__TASK_RUNNER=airflow_exec_task_runner.ExecTaskRunner and keeps the repository on PYTHONPATH. This removes the unsafe inherited TensorFlow state without changing TFX business logic.

```text
class ExecTaskRunner(StandardTaskRunner):
    def start(self):
        self.process = self._start_by_exec()
```

### 4.2 Why ExampleValidator looked unsuccessful

ExampleValidator was not failing validation logic. It depends on StatisticsGen and SchemaGen, and its state was obscured while the run was affected by task-process behavior and scheduling. Once the executor issue was corrected, it completed normally. The latest anomaly artifacts contain zero anomaly_info entries for both train and eval. A zero-anomaly result is a successful health check, not missing output: the artifact still stores the baseline schema and split result.

### 4.3 Additional issues prevented

- CSV ingestion is restricted to obesity_dataset_binary.csv because the data directory also contains non-data files; broad globbing could cause parsing failures.
- The original NObeyesdad target is excluded to prevent direct target leakage into the binary Obese prediction.
- dropout_rate is passed through Trainer custom_config so TFX records it as an execution property and does not incorrectly reuse a cached model across comparison runs.
- The serving signature accepts raw serialized tf.Example inputs and applies the Transform layer, avoiding training/serving preprocessing skew.
- The project pins the legacy course stack (Python 3.7, TFX 1.12, TensorFlow 2.11, Airflow 2.2.5); running it under current Python without isolation is unsupported.

### 4.4 Verification

![Figure 1. Actual Airflow graph for debug_exec_runner_20260809T1608: all nine component tasks are green/successful.](evidence/airflow_all_green_dag.png)

*Figure 1. Actual Airflow graph for debug_exec_runner_20260809T1608: all nine component tasks are green/successful.*

![Figure 2. Actual Airflow Transform log ending with task exit return code 0.](evidence/airflow_transform_success_log.png)

*Figure 2. Actual Airflow Transform log ending with task exit return code 0.*

Run timing: CsvExampleGen 16:08:09–16:08:14 UTC; Resolver 16:08:20–16:08:25; StatisticsGen 16:08:31–16:08:36; SchemaGen 16:08:49–16:08:55; Transform 16:09:03–16:09:45; ExampleValidator 16:09:55–16:10:00; Trainer 16:10:14–16:10:33; Evaluator 16:10:42–16:11:18; Pusher 16:11:34–16:11:39.

## 5. ExampleValidator Data-Health Summary

![Figure 3. ExampleValidator summary generated from artifact 61.](evidence/example_validator_summary.png)

*Figure 3. ExampleValidator summary generated from artifact 61.*

Both splits conform to the inferred schema. No missing required features, incompatible types, unexpected categorical domains, shape violations, or train/eval schema differences were recorded. The schema defines 18 fields: eight numeric inputs, eight categorical inputs, the binary Obese label, and NObeyesdad. All features have minimum presence fraction 1.0 and a one-value shape. Categorical domains enumerate the values observed in the source data.

Interpretation: this result confirms structural consistency, not semantic correctness or absence of bias. ExampleValidator cannot determine whether a recorded weight is medically plausible, whether labels were derived fairly, or whether the sample represents the deployment population unless explicit domain/range/skew constraints are added. A production schema should add numeric ranges, environment-specific skew checks, drift thresholds, and alert ownership.

## 6. TensorBoard Training Diagnostics

![Figure 4. Actual TensorBoard Scalars view for Trainer model_run/80: train and validation AUC and binary accuracy.](evidence/tensorboard_scalars_latest_run.png)

*Figure 4. Actual TensorBoard Scalars view for Trainer model_run/80: train and validation AUC and binary accuracy.*

![Figure 5. Actual TensorBoard Scalars view with the loss series expanded.](evidence/tensorboard_loss_latest_run.png)

*Figure 5. Actual TensorBoard Scalars view with the loss series expanded.*

Training AUC increases from roughly 0.52 to 0.59 while validation AUC remains around 0.49. Training accuracy also rises while validation accuracy stays around 0.56–0.57. This widening gap is mild overfitting to weak training patterns, combined with general underperformance: validation ranking is approximately random. The curves do not support the claim that more epochs alone will improve the model. EarlyStopping correctly monitors val_auc, but a larger/repeated validation design, simpler baselines, feature review, class-aware diagnostics, and hyperparameter search are higher-value next steps.

## 7. TFMA Evaluation, Slicing, and Fairness

### 7.1 Overall and slice metrics

![Figure 6. Supporting summary of TFMA candidate metrics for overall, Gender, and family-history slices from evaluation artifact 81. The authoritative interactive output is rendered in notebooks/tfma_analysis.ipynb.](evidence/tfma_slice_metrics.png)

*Figure 6. Supporting summary of TFMA candidate metrics for overall, Gender, and family-history slices from evaluation artifact 81. The authoritative interactive output is rendered in `notebooks/tfma_analysis.ipynb`.*

| Slice | Count | Accuracy | AUC | Precision | Recall |
| --- | --- | --- | --- | --- | --- |
| Overall | 730 | 0.5753 | 0.4892 | 0.4474 | 0.0556 |
| Gender = Female | 362 | 0.6077 | 0.4483 | 0.3529 | 0.0438 |
| Gender = Male | 368 | 0.5435 | 0.5274 | 0.5238 | 0.0651 |
| Family history = no | 383 | 0.5953 | 0.5261 | 0.4444 | 0.0789 |
| Family history = yes | 347 | 0.5533 | 0.4516 | 0.4545 | 0.0325 |

Overall accuracy alone is misleading. Female accuracy is higher than male accuracy, yet female AUC and recall are lower. This is consistent with a thresholded classifier benefiting from the negative-class distribution while ranking positive cases poorly. The family-history=yes slice has the lowest recall (0.0325), meaning the model misses nearly all positives in that clinically relevant group at threshold 0.5. Slice counts are reasonably balanced, so these gaps are not explained solely by a tiny subgroup.

### 7.2 Candidate-versus-baseline and two-run comparison

![Figure 7. Controlled model comparison using recorded evaluation results.](evidence/tfma_model_comparison.png)

*Figure 7. Controlled model comparison using recorded evaluation results.*

Changing dropout from 0.10 to 0.20 raises accuracy from 0.5685 to 0.5753 and AUC from 0.4869 to 0.4892, but both AUC values remain below 0.50. Relative to the earlier blessed result, accuracy improves but AUC falls. This illustrates why promotion rules should require multiple metrics and confidence-aware thresholds. A model can increase accuracy by shifting threshold behavior while becoming no better—or worse—at ranking positives.

### 7.3 Fairness indicators

![Figure 8. Gender TPR/FPR response across thresholds; the red line marks 0.50.](evidence/fairness_threshold_analysis.png)

*Figure 8. Gender TPR/FPR response across thresholds; the red line marks 0.50.*

At threshold 0.5, Female TPR is 0.2023 and FPR is 0.1137 in the full-dataset counterfactual analysis; Male TPR is 0.2264 and FPR is 0.1407. Male records therefore receive both slightly more true positives and more false positives. Threshold choice dominates behavior: at 0.4, positive-prediction rates are approximately 72.5% for Female and 71.0% for Male; at 0.6 they fall below 1.5% for both. A fairness decision cannot be reduced to selecting 0.5 by convention. It requires an explicit harm model, calibration review, subgroup uncertainty, and stakeholder-approved trade-offs.

## 8. Counterfactual and Partial-Dependence Analysis

![Figure 9. Counterfactual 1: increasing Weight by 20 kg lowers the predicted probability from 0.5000 to 0.4723.](evidence/counterfactual_weight.png)

*Figure 9. Counterfactual 1: increasing Weight by 20 kg lowers the predicted probability from 0.5000 to 0.4723.*

Interpretation: the direction is counterintuitive for an obesity classifier. It indicates that the neural model learned correlations among standardized features and categorical context rather than a reliable monotonic weight relationship. This is a warning against treating an individual feature change as a causal intervention.

![Figure 10. Counterfactual 2: setting physical activity (FAF) to its maximum leaves the displayed prediction effectively unchanged.](evidence/counterfactual_activity.png)

*Figure 10. Counterfactual 2: setting physical activity (FAF) to its maximum leaves the displayed prediction effectively unchanged.*

Interpretation: for this record, FAF contributes little locally or its effect is cancelled by other learned weights. The model therefore lacks the sensitivity that a domain reviewer might expect. More representative data, feature interactions, and a stronger baseline are needed before interpreting this response.

![Figure 11. Counterfactual 3: flipping family history from yes to no changes 0.5000 to 0.5021 and crosses the 0.50 class threshold.](evidence/counterfactual_family_history.png)

*Figure 11. Counterfactual 3: flipping family history from yes to no changes 0.5000 to 0.5021 and crosses the 0.50 class threshold.*

Interpretation: a very small probability change flips the displayed class because the baseline sits almost exactly at the threshold. This is an instability issue: operational decisions near 0.5 should expose probability and uncertainty rather than only a hard class.

![Figure 12. Partial-dependence diagnostics for Weight, vegetable consumption (FCVC), activity (FAF), and technology-use time (TUE).](evidence/partial_dependence.png)

*Figure 12. Partial-dependence diagnostics for Weight, vegetable consumption (FCVC), activity (FAF), and technology-use time (TUE).*

The Weight curve trends downward over much of its range, reinforcing the counterintuitive local result. FCVC, FAF, and TUE have comparatively modest effects. PDPs average over synthetic feature combinations and correlated inputs, so they are descriptive diagnostics rather than causal evidence. The findings point toward target/data review and interpretable baseline comparison, not post-hoc storytelling around the neural model.

## 9. Research Results and Production Assessment

- Operational result: the corrected Airflow execution completes every TFX component, including Transform and ExampleValidator, with a pushed model artifact.
- Data result: structural validation passes on both splits, but the inferred schema alone is too permissive for production data-quality governance.
- Model result: 0.5753 accuracy coexists with 0.4892 AUC and 0.0556 recall; the model is not suitable for decision-making in its current form.
- Slice result: Female and family-history=yes AUC/recall are materially worse than their comparison slices, which overall accuracy conceals.
- Training result: growing training metrics without validation AUC improvement suggests overfitting to weak signal.
- Interpretability result: counterintuitive Weight behavior and threshold-sensitive class flips demonstrate that individual predictions are fragile.

The most important research conclusion is methodological: a technically successful pipeline can still produce an unsuitable model. TFX, TFMA, TensorBoard, and counterfactual analysis supply complementary gates. Airflow success establishes execution reliability; ExampleValidator establishes structural data consistency; TensorBoard describes optimization behavior; TFMA evaluates population and slices; counterfactual analysis tests local sensitivity. None of these alone is sufficient.

## 10. Final Reflection

### 10.1 What did ExampleValidator catch that raw-data inspection would miss?

In this run, ExampleValidator did not catch a defect; it proved that both generated splits conformed to the same machine-readable contract. That is still valuable. A person opening the CSV might notice obvious missing cells or strange strings, but would not systematically confirm every feature's inferred type, required presence, one-value shape, and categorical domain across both pipeline splits. The artifact also makes the result repeatable and linkable in MLMD. The key lesson is that validation is not a one-time visual review. It is an executable contract at the pipeline boundary. However, our zero-anomaly result also exposed a limitation: an inferred schema mostly describes what already exists. In production I would curate numeric ranges, forbidden values, skew/drift tolerances, and business rules so the validator can catch semantically wrong but structurally valid records.

### 10.2 What did TFMA slicing reveal beyond overall accuracy?

The overall accuracy of 0.5753 initially looks better than chance, but slicing changes the interpretation. Female accuracy is 0.6077—higher than the male value of 0.5435—while Female AUC is only 0.4483 and recall is 0.0438. Male AUC is 0.5274 and recall is 0.0651. The family-history=yes group is similarly weak, with recall 0.0325 versus 0.0789 for family-history=no. Accuracy is therefore being influenced by class proportions and the model's tendency to predict the negative class, not by dependable discrimination. TFMA showed that a single overall number could hide both subgroup performance gaps and near-total failure to find positive cases. It also showed why deployment blessing should not rely on accuracy alone.

### 10.3 What did counterfactual analysis reveal about individual predictions?

The experiments revealed instability and unintuitive sensitivity. Increasing Weight by 20 kg reduced the predicted obesity probability, maximizing activity had almost no visible effect, and flipping family history changed the score by only about 0.002 but crossed the 0.5 threshold. Those outcomes prevent a simplistic explanation such as 'higher weight causes a higher model score.' The network combines standardized numeric features and learned categorical embeddings, so local changes interact with an observational correlation structure. The result taught us to distinguish prediction from causation and probability from decision. A hard label hides how close the example is to the threshold. For high-impact use, the interface should show calibrated probability, uncertainty, and the fact that small perturbations can change the decision.

### 10.4 What would change for production deployment?

First, I would replace the permissive inferred schema with a reviewed data contract, add drift/skew checks, and validate data provenance. Second, I would build reproducible train/validation/test partitions or cross-validation instead of relying on a single split and short fixed-step run. Third, I would benchmark logistic regression, calibrated tree models, and class-aware objectives before expanding the neural network. Fourth, promotion would require confidence intervals and minimum AUC/recall by critical slice, not the current modest course thresholds. Fifth, the system would include model registry controls, containerized immutable environments, CI tests, security scanning, canary deployment, rollback, prediction/data monitoring, alert ownership, and periodic fairness review. Sensitive attributes would be governed explicitly: they may be necessary for auditing but should not be used casually as predictors. Finally, subject-matter experts would define the costs of false negatives and false positives and approve the operating threshold.

### 10.5 What are the limitations of the model and data?

The dataset is small, observational, and may not represent the population where a model would be deployed. The binary label is derived from a seven-class obesity category, and the original label had to be excluded to avoid leakage. Features may reflect self-report, synthetic generation, or correlated lifestyle patterns; they do not establish causal relationships. The current model has weak validation discrimination, extremely low recall at 0.5, subgroup differences, and counterintuitive sensitivity. The comparison uses only a few runs, so metric differences can be sampling or optimization noise. The pipeline does not yet quantify confidence intervals, calibration, intersectional slices, temporal drift, or external validity. Therefore the project demonstrates MLOps mechanics and diagnostic reasoning, not a clinically safe obesity assessment tool.

## 11. Conclusion

The project now satisfies the core technical narrative: a reusable TFX pipeline, traceable artifacts, Airflow orchestration, a verified fix for Transform process deadlock, successful ExampleValidator output, TensorBoard training evidence, TFMA slice/fairness analysis, controlled model comparison, and reproducible counterfactual diagnostics. The updated notebook follows the Module 11 lab by rendering native interactive TFMA slicing and fairness widgets. The debugging result is clear: Transform was blocked by an Airflow/TensorFlow process-model incompatibility, while ExampleValidator was healthy once tasks executed normally.

The evaluation result is equally important: execution success did not imply model readiness. Low AUC and recall, slice gaps, and unstable counterfactual behavior rule out production use. The remaining submission tasks are procedural or require authentic team evidence: execute/save the updated TFMA notebook, capture native WIT UI screenshots, fill the cover and meeting register, finalize the ≤8-slide presentation, complete peer evaluation, and package the ZIP/PDF with the required naming convention.

## 12. Assumptions

- The assignment document attached in the repository is the authoritative deliverables list.
- Obese is the binary target and NObeyesdad is excluded because it is the source label from which Obese was derived.
- The existing output artifacts and successful Airflow run are representative evidence for this report.
- Threshold and comparison metrics are prototype diagnostics and are not clinical acceptance criteria.
- No team names, student numbers, meeting dates, peer evaluations, or final submission naming details were available; placeholders are intentionally not fabricated.
- Generated plots are clearly distinguished from screenshots of actual Airflow and TensorBoard interfaces.

## 13. References

- COMP315 Term Project. Course assignment document supplied as COMP315 Term Project.docx.
- TensorFlow. TensorFlow Extended (TFX) documentation. https://www.tensorflow.org/tfx
- TensorFlow. TensorFlow Model Analysis documentation. https://www.tensorflow.org/tfx/guide/tfma
- TensorFlow. TensorBoard Scalars dashboard documentation. https://www.tensorflow.org/tensorboard/scalars_and_keras
- Apache Software Foundation. Apache Airflow documentation. https://airflow.apache.org/docs/
- Palechor, F. M., and de la Hoz Manotas, A. Dataset for estimation of obesity levels based on eating habits and physical condition. Data in Brief 25 (2019): 104344.
- Project source code and runtime artifacts in this repository, branch agent/fix-airflow-tfx-deadlock.

## Appendix 1. Meeting Register

Replace the rows below with the team's real records. Do not submit invented meetings.

| Date and time | Attendees | Subjects discussed | Assignments / owner |
| --- | --- | --- | --- |
| [TEAM TO COMPLETE] | [TEAM TO COMPLETE] | [TEAM TO COMPLETE] | [TEAM TO COMPLETE] |
| [TEAM TO COMPLETE] | [TEAM TO COMPLETE] | [TEAM TO COMPLETE] | [TEAM TO COMPLETE] |
| [TEAM TO COMPLETE] | [TEAM TO COMPLETE] | [TEAM TO COMPLETE] | [TEAM TO COMPLETE] |

## Appendix 2. Evidence Provenance

| Evidence | Type | Source |
| --- | --- | --- |
| Airflow DAG and Transform log | Actual browser screenshots | Airflow 2.2.5 UI; successful run debug_exec_runner_20260809T1608 |
| TensorBoard scalars | Actual browser screenshots | TensorBoard at outputs/obesity_pipeline; Trainer/model_run/80 |
| ExampleValidator summary | Generated visualization | Binary Anomalies protos in artifact 61; anomaly_info count = 0 |
| TFMA slice graph | Generated visualization | Evaluator artifact 81 metrics |
| Model comparison | Generated visualization | Recorded evaluation results for blessed/0.10/0.20 runs |
| Counterfactual, threshold, PDP plots | Generated visualization | outputs/what_if/*.csv created by counterfactual_analysis.py |

Reproduction commands:

```text
python report/generate_evidence.py
python inspect_artifacts.py
python counterfactual_analysis.py
tensorboard --logdir outputs/obesity_pipeline
python -m unittest discover -s tests
```
