"""Runs the exact production pipeline locally for development and grading."""

import os
import argparse

# Keep CPU use predictable on lab computers.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from tfx import v1 as tfx  # noqa: E402

from pipeline import project_pipeline  # noqa: E402


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.20,
        help="Trainer dropout rate; use 0.10 for the required comparison run.",
    )
    args = parser.parse_args()
    tfx.orchestration.LocalDagRunner().run(
        project_pipeline(dropout_rate=args.dropout)
    )
