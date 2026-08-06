"""Airflow DAG that orchestrates the reusable TFX pipeline."""

import os
import sys

from tfx.orchestration.airflow.airflow_dag_runner import (
    AirflowDagRunner,
    AirflowPipelineConfig,
)


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from pipeline import project_pipeline  # noqa: E402


_AIRFLOW_CONFIG = AirflowPipelineConfig(
    airflow_dag_config={
        "schedule_interval": None,
        "start_date": __import__("datetime").datetime(2024, 1, 1),
        "catchup": False,
        "max_active_runs": 1,
    }
)

DAG = AirflowDagRunner(config=_AIRFLOW_CONFIG).run(
    project_pipeline(PROJECT_ROOT)
)
