# COMP315 Obesity Classification MLOps Project

This repository implements the assignment in `COMP315 Term Project.docx`: a
binary obesity-classification pipeline built with TensorFlow Extended (TFX),
TensorFlow Transform, TensorFlow Model Analysis (TFMA), ML Metadata, and Apache
Airflow.

The supplied CSV has 2,111 rows, 16 predictor columns, the original seven-class
target (`NObeyesdad`), and the binary assignment target (`Obese`). The original
target is deliberately excluded from training because it was used to derive
`Obese` and would leak the answer.

## Repository layout

```text
airflow/dags/obesity_pipeline_dag.py  Airflow DAG
components/signal_audit_component.py  Custom TFX component: semantic data gate
modules/preprocessing.py              TensorFlow Transform feature engineering
modules/signal_audit.py               Permutation/bootstrap/MI audit (no TF needed)
modules/trainer.py                    Keras model, TensorBoard, SavedModel export
notebooks/tfma_analysis.ipynb         TFMA slicing/fairness/two-run analysis
pipeline.py                           Reusable create_pipeline function
run_local.py                          LocalDagRunner entry point
run_signal_audit.py                   Standalone signal audit against the CSV
inspect_artifacts.py                  Prints split URIs, schema, stats, anomalies
counterfactual_analysis.py            Reproducible What-If-style experiments/PDPs
report/                               Submission-ready report and evidence checklist
tests/                                Unit/configuration tests.
```

## Signal audit

`signal_audit_gate` is a custom TFX component added to answer a question no
stock component asks: does the dataset carry any learnable signal? ExampleValidator
checks data against a schema inferred from that same data, so a self-consistent
but meaningless table raises no anomaly; the Evaluator compares a candidate
against fixed thresholds and the previous blessed model, never against chance.

The component runs a label-permutation test, a bootstrap AUC confidence
interval, mutual information against a shuffled-label noise floor, and a
BMI coherence check, then publishes the verdict as an ML Metadata artifact.

On the supplied dataset the verdict is **NO SIGNAL DETECTED** (permutation
p = 0.3483; AUC 0.5068 with 95% CI [0.4798, 0.5310]; BMI alone scores AUC 0.4722
against an obesity label). See `report/SIGNAL_AUDIT.md` for the full analysis.

The statistical core has no TensorFlow dependency, so it can be reproduced
without installing TFX:

```bash
python run_signal_audit.py                     # ~18 min at 200 permutations
python run_signal_audit.py --permutations 50   # faster, coarser p-value
python run_signal_audit.py --n-jobs -1         # ~9 min, identical numbers
python -m unittest tests.test_signal_audit     # 30 tests, 3-8 min by machine load
```

`--n-jobs` defaults to `1`. The permutation loop refits the estimator
`n_permutations * n_splits` times and scikit-learn's backend is already
threaded, so a worker pool per permutation oversubscribes the CPU on a laptop,
a shared CI runner, or an Airflow worker running other tasks. It is a
scheduling choice only: the folds are seeded and the permutations are drawn
from a single seeded generator in a fixed order, so every statistic is
identical for any `n_jobs` value (verified to 16 significant figures, and
asserted in `tests/test_signal_audit.py`).

`fail_pipeline_on_no_signal` defaults to `0`, so a failed audit is recorded
without turning the Airflow task red — the point of the demonstration is that
every *other* component reports success. Set it to `1` for production use.

## Quick start

The project was written for the course environment (Python 3.7, TFX 1.12,
TensorFlow 2.11, Airflow 2.2.5). Using a dedicated Conda environment is strongly
recommended because these versions are old and have strict dependency pins.

```bash
conda create -n comp315-tfx python=3.7 -y
conda activate comp315-tfx
pip install -r requirements.txt
python run_local.py
python inspect_artifacts.py
python -m unittest discover -s tests
tensorboard --logdir outputs/obesity_pipeline
```

For the required second model run, change one controlled hyperparameter:

```bash
python run_local.py --dropout 0.10
```

The Trainer `custom_config` records this value as an execution property, so TFX
does not incorrectly reuse the cached 0.20-dropout model.

The local runner is the fastest reproducibility check. The same pipeline is
exposed as an Airflow DAG:

## Module 11 evidence workflow

The Module 11 lab requires the interactive TensorFlow Model Analysis widgets,
not replacement charts built with Matplotlib. After two successful evaluator
runs, open `notebooks/tfma_analysis.ipynb` in the course `tfx-env` and execute
the cells in order. The notebook renders:

- `tfma.view.render_slicing_metrics` for overall, `Gender`, and
  `family_history_with_overweight` slices;
- `widget_view.render_fairness_indicator` for both slice columns, with TPR,
  FPR, and FNR at the configured threshold;
- the two-run comparison using the earlier and latest evaluator artifacts.

Save the rendered notebook and screenshots under `report/screenshots/`. The
PNG files in `report/evidence/` are supporting summaries only and must not be
presented as the native TFMA interactive output.

For the What-If and partial-dependence requirements, run:

```bash
python counterfactual_analysis.py
```

Use the generated tables and `outputs/what_if/partial_dependence.html` to
choose examples, then reproduce Weight, FAF, and family-history changes in the
native What-If Tool and capture its Performance & Fairness threshold view.
Do not label the generated CSV/HTML/PNG summaries as native What-If screenshots.

```bash
export AIRFLOW_HOME="$PWD/.airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/airflow/dags"
# Keep the repository's custom task runner importable.
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
# TFX/TensorFlow starts native threads while Airflow parses this DAG. Airflow
# 2.2's StandardTaskRunner forks after that import, which can deadlock Transform.
# Use the included runner to execute every raw task in a fresh interpreter.
export AIRFLOW__CORE__TASK_RUNNER=airflow_exec_task_runner.ExecTaskRunner
export AIRFLOW__CORE__EXECUTE_TASKS_NEW_PYTHON_INTERPRETER=True
airflow db init
airflow users create --username admin --firstname COMP --lastname 315 \
  --role Admin --email admin@example.com --password admin
airflow webserver --port 8080
# In another terminal:
airflow scheduler
```

Trigger `comp315_obesity_tfx_pipeline` in the UI and capture the screenshots
listed in `report/EVIDENCE_CHECKLIST.md`. Runtime outputs are written beneath
`outputs/` and are intentionally ignored by Git.

## Design choices

- Default ExampleGen train/eval split is 2:1.
- Numeric inputs are z-score scaled.
- String categorical inputs use TFX vocabularies with out-of-vocabulary buckets.
- `Gender` and `family_history_with_overweight` are evaluation slices. The
  first is a sensitive demographic attribute; the second is a clinically
  interesting risk factor.
- TFMA computes accuracy, AUC, precision, recall, example counts, a confusion
  matrix plot, and Fairness Indicators at a 0.5 threshold.
- Candidates must exceed the deliberately modest prototype floors of 0.50
  accuracy and 0.45 AUC. Later models must also improve both metrics by at least
  0.0001 over the latest blessed baseline. These low floors reflect the supplied
  sample's weak predictor/label relationship, not production readiness.

See `report/FINAL_REPORT.md` for the complete rationale, limitations, artifact
interpretation, and submission guidance.
