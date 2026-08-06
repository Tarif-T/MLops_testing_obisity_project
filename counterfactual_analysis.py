"""Repeatable What-If-style counterfactual, threshold, and PDP analysis.

The browser What-If Tool is still required for assignment screenshots. This
script makes the underlying experiments auditable and saves tables/plots that
can be used to choose meaningful examples in the UI.
"""

import argparse
import csv
import glob
import os

import numpy as np
import pandas as pd
import tensorflow as tf

from modules.preprocessing import CATEGORICAL_FEATURE_KEYS, NUMERIC_FEATURE_KEYS


def _latest_model(model_root):
    candidates = [
        path
        for path in glob.glob(os.path.join(model_root, "**", "saved_model.pb"), recursive=True)
    ]
    if not candidates:
        raise FileNotFoundError("No SavedModel under {}. Run the pipeline first.".format(model_root))
    return os.path.dirname(max(candidates, key=os.path.getmtime))


def _serialize(row):
    feature = {}
    for key in NUMERIC_FEATURE_KEYS:
        if key == "Age":
            feature[key] = tf.train.Feature(
                int64_list=tf.train.Int64List(value=[int(row[key])])
            )
        else:
            feature[key] = tf.train.Feature(
                float_list=tf.train.FloatList(value=[float(row[key])])
            )
    for key in CATEGORICAL_FEATURE_KEYS:
        feature[key] = tf.train.Feature(
            bytes_list=tf.train.BytesList(value=[str(row[key]).encode("utf-8")])
        )
    return tf.train.Example(features=tf.train.Features(feature=feature)).SerializeToString()


def _predict(signature, frame):
    serialized = [_serialize(row) for _, row in frame.iterrows()]
    result = signature(examples=tf.constant(serialized))
    return np.asarray(result["prediction"]).reshape(-1)


def _group_rates(frame, threshold):
    rows = []
    pred = frame["prediction"] >= threshold
    label = frame["Obese"].astype(int) == 1
    for value, index in frame.groupby("Gender").groups.items():
        p, y = pred.loc[index], label.loc[index]
        rows.append(
            {
                "threshold": threshold,
                "Gender": value,
                "count": len(index),
                "positive_prediction_rate": p.mean(),
                "accuracy": (p == y).mean(),
                "true_positive_rate": ((p & y).sum() / max(y.sum(), 1)),
                "false_positive_rate": ((p & ~y).sum() / max((~y).sum(), 1)),
            }
        )
    return rows


def _write_pdp_html(series_by_feature, output_path):
    """Writes a dependency-free, self-contained SVG dashboard."""
    panels = []
    width, height = 360, 240
    for panel_index, (key, points) in enumerate(series_by_feature.items()):
        xs = np.asarray([point[0] for point in points], dtype=float)
        ys = np.asarray([point[1] for point in points], dtype=float)
        x_scaled = 45 + (xs - xs.min()) / max(xs.max() - xs.min(), 1e-9) * 285
        y_scaled = 195 - (ys - ys.min()) / max(ys.max() - ys.min(), 1e-9) * 145
        polyline = " ".join("{:.1f},{:.1f}".format(x, y) for x, y in zip(x_scaled, y_scaled))
        left = (panel_index % 4) * width
        top = (panel_index // 4) * height
        panels.append(
            '<g transform="translate({},{})">'
            '<rect x="1" y="1" width="358" height="238" fill="white" stroke="#ddd"/>'
            '<text x="18" y="25" font-size="17" font-weight="bold">{}</text>'
            '<line x1="45" y1="195" x2="330" y2="195" stroke="#555"/>'
            '<line x1="45" y1="50" x2="45" y2="195" stroke="#555"/>'
            '<polyline fill="none" stroke="#2563eb" stroke-width="3" points="{}"/>'
            '<text x="45" y="218" font-size="11">{:.3g}</text>'
            '<text x="300" y="218" font-size="11">{:.3g}</text>'
            '<text x="48" y="45" font-size="11">P range {:.3f}–{:.3f}</text>'
            '</g>'.format(left, top, key, polyline, xs.min(), xs.max(), ys.min(), ys.max())
        )
    html = (
        '<!doctype html><meta charset="utf-8"><title>Partial dependence</title>'
        '<style>body{{font-family:Arial;margin:24px;background:#f7f7f7}}</style>'
        '<h1>Partial dependence plots</h1>'
        '<p>All other features are averaged over a fixed 250-row sample. '
        'These associations are not causal.</p>'
        '<svg width="1440" height="480" viewBox="0 0 1440 480" '
        'xmlns="http://www.w3.org/2000/svg">{}</svg>'.format("".join(panels))
    )
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="obesity/obesity_dataset_binary.csv")
    parser.add_argument("--model-root", default="outputs/serving_model")
    parser.add_argument("--output-dir", default="outputs/what_if")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    frame = pd.read_csv(args.data)
    model_path = _latest_model(args.model_root)
    signature = tf.saved_model.load(model_path).signatures["serving_default"]
    frame["prediction"] = _predict(signature, frame)

    # Select a near-threshold case so feature changes can reveal a decision flip.
    base_index = (frame["prediction"] - 0.5).abs().idxmin()
    base = frame.loc[base_index].copy()
    experiments = [
        ("baseline", {}),
        ("weight_plus_20kg", {"Weight": min(float(base["Weight"]) + 20.0, 173.0)}),
        ("activity_to_max", {"FAF": 3.0}),
        (
            "flip_family_history",
            {"family_history_with_overweight": "no" if base["family_history_with_overweight"] == "yes" else "yes"},
        ),
    ]
    counterfactual_rows = []
    for name, changes in experiments:
        changed = base.copy()
        for key, value in changes.items():
            changed[key] = value
        probability = float(_predict(signature, pd.DataFrame([changed]))[0])
        counterfactual_rows.append(
            {
                "experiment": name,
                "changed_values": str(changes),
                "obesity_probability": probability,
                "predicted_class_at_0.5": int(probability >= 0.5),
            }
        )
    pd.DataFrame(counterfactual_rows).to_csv(
        os.path.join(args.output_dir, "counterfactuals.csv"), index=False
    )

    threshold_rows = []
    for threshold in np.arange(0.1, 1.0, 0.1):
        threshold_rows.extend(_group_rates(frame, float(threshold)))
    pd.DataFrame(threshold_rows).to_csv(
        os.path.join(args.output_dir, "fairness_thresholds.csv"), index=False
    )

    # Partial dependence: vary one feature while holding a 250-row sample's
    # remaining values fixed, then average predicted probabilities.
    sample = frame.sample(n=min(250, len(frame)), random_state=315).copy()
    pdp_series = {}
    pdp_rows = []
    for key in NUMERIC_FEATURE_KEYS:
        grid = np.linspace(frame[key].min(), frame[key].max(), 20)
        means = []
        for value in grid:
            varied = sample.copy()
            varied[key] = value
            means.append(_predict(signature, varied).mean())
        pdp_series[key] = list(zip(grid, means))
        pdp_rows.extend(
            {"feature": key, "value": value, "mean_prediction": mean}
            for value, mean in zip(grid, means)
        )
    pd.DataFrame(pdp_rows).to_csv(
        os.path.join(args.output_dir, "partial_dependence.csv"), index=False
    )
    _write_pdp_html(
        pdp_series, os.path.join(args.output_dir, "partial_dependence.html")
    )
    print("Model: {}".format(model_path))
    print("Wrote analysis to {}".format(os.path.abspath(args.output_dir)))


if __name__ == "__main__":
    main()
