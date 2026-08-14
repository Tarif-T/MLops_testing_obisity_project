"""Airflow task runner that avoids forking an initialized TensorFlow process.

Airflow 2.2's StandardTaskRunner always uses ``os.fork`` on Linux.  TFX DAG
parsing imports TensorFlow, which starts native threads; forking that process
can leave the Transform child waiting forever on a lock owned by a vanished
thread.  StandardTaskRunner already provides a subprocess/exec implementation,
so this runner selects that safe path unconditionally.
"""

from airflow.task.task_runner.standard_task_runner import StandardTaskRunner


class ExecTaskRunner(StandardTaskRunner):
    """Run the raw task command in a clean Python interpreter."""

    def start(self):
        self.process = self._start_by_exec()
