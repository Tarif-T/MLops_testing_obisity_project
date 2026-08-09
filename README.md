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
modules/preprocessing.py              TensorFlow Transform feature engineering
modules/trainer.py                    Keras model, TensorBoard, SavedModel export
notebooks/tfma_analysis.ipynb         TFMA slicing/fairness/two-run analysis
pipeline.py                           Reusable create_pipeline function
run_local.py                          LocalDagRunner entry point
inspect_artifacts.py                  Prints split URIs, schema, stats, anomalies
counterfactual_analysis.py            Reproducible What-If-style experiments/PDPs
report/                               Submission-ready report and evidence checklist
tests/                                Unit/configuration tests
```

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
