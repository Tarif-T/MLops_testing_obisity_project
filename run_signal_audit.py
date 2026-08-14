"""Runs the signal audit directly against the source CSV.

This entry point deliberately avoids importing TensorFlow, TFX, or
`modules.preprocessing`, so the audit can be run and reviewed before the heavy
pipeline environment exists -- on a laptop, in CI, or by a grader who only wants
to reproduce the statistical claim. The same logic runs inside the pipeline via
`components/signal_audit_component.py`.

Usage:
    python run_signal_audit.py
    python run_signal_audit.py --permutations 500 --strict
"""

import argparse
import json
import os
import sys

import pandas as pd

from modules import signal_audit


DEFAULT_LABEL = "Obese"
# NObeyesdad is the seven-class column the binary label was derived from. It is
# excluded here for the same reason the Transform excludes it: auditing with it
# present would measure the leak, not the data.
DEFAULT_EXCLUDED = ("NObeyesdad",)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="obesity/obesity_dataset_binary.csv")
    parser.add_argument("--label", default=DEFAULT_LABEL)
    parser.add_argument(
        "--exclude",
        nargs="*",
        default=list(DEFAULT_EXCLUDED),
        help="Columns to drop before auditing (leakage or identifier columns).",
    )
    parser.add_argument("--output-dir", default="outputs/signal_audit")
    parser.add_argument(
        "--permutations", type=int, default=signal_audit.DEFAULT_PERMUTATIONS
    )
    parser.add_argument(
        "--bootstraps", type=int, default=signal_audit.DEFAULT_BOOTSTRAPS
    )
    parser.add_argument("--alpha", type=float, default=signal_audit.DEFAULT_ALPHA)
    parser.add_argument(
        "--min-useful-auc", type=float, default=signal_audit.DEFAULT_MIN_USEFUL_AUC
    )
    parser.add_argument("--seed", type=int, default=signal_audit.DEFAULT_SEED)
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=signal_audit.DEFAULT_N_JOBS,
        help=(
            "scikit-learn parallelism. Sequential by default to avoid CPU "
            "oversubscription; -1 uses all cores. Does not change the result."
        ),
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero when the gate fails, for use in CI.",
    )
    args = parser.parse_args()

    frame = pd.read_csv(args.data)
    feature_keys = [
        column
        for column in frame.columns
        if column != args.label and column not in set(args.exclude)
    ]
    print(
        "Auditing {} rows x {} features against label '{}'.".format(
            len(frame), len(feature_keys), args.label
        )
    )
    print("Excluded columns: {}".format(", ".join(args.exclude) or "(none)"))
    print(
        "Running {} label permutations and {} bootstrap resamples...".format(
            args.permutations, args.bootstraps
        )
    )

    result = signal_audit.audit(
        frame,
        label_key=args.label,
        feature_keys=feature_keys,
        n_permutations=args.permutations,
        n_bootstrap=args.bootstraps,
        alpha=args.alpha,
        min_useful_auc=args.min_useful_auc,
        seed=args.seed,
        n_jobs=args.n_jobs,
    )

    os.makedirs(args.output_dir, exist_ok=True)
    json_path = os.path.join(args.output_dir, "signal_audit.json")
    markdown_path = os.path.join(args.output_dir, "signal_audit.md")
    with open(json_path, "w", encoding="utf-8") as handle:
        handle.write(result.to_json())
    with open(markdown_path, "w", encoding="utf-8") as handle:
        handle.write(result.to_markdown())

    print()
    print(result.to_markdown())
    print("Wrote {}".format(os.path.abspath(json_path)))
    print("Wrote {}".format(os.path.abspath(markdown_path)))

    if args.strict and not result.passed:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
