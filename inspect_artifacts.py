"""Prints the TFX artifacts explicitly requested in assignment Steps 1-4."""

import argparse
import glob
import os

import tensorflow_data_validation as tfdv
from google.protobuf import text_format
from tensorflow_metadata.proto.v0 import anomalies_pb2
from tensorflow_metadata.proto.v0 import schema_pb2


def _latest_file(pattern):
    matches = glob.glob(pattern, recursive=True)
    if not matches:
        return None
    return max(matches, key=os.path.getmtime)


def _print_examples(pipeline_root):
    print("\n=== ExampleGen split artifact URIs ===")
    for split in ("train", "eval"):
        pattern = os.path.join(
            pipeline_root, "CsvExampleGen", "examples", "*", "Split-{}".format(split), "*"
        )
        files = glob.glob(pattern)
        if files:
            print("{}: {}".format(split, os.path.dirname(files[0])))
            print("  records: {}".format(", ".join(os.path.basename(x) for x in files)))
        else:
            print("{}: not found (run the pipeline first)".format(split))


def _print_statistics(pipeline_root):
    print("\n=== StatisticsGen artifacts ===")
    for split in ("train", "eval"):
        path = _latest_file(
            os.path.join(
                pipeline_root,
                "StatisticsGen",
                "statistics",
                "*",
                "Split-{}".format(split),
                "FeatureStats.pb",
            )
        )
        if not path:
            print("{}: not found".format(split))
            continue
        stats = tfdv.load_stats_binary(path)
        dataset = stats.datasets[0]
        print("{} URI: {}".format(split, os.path.dirname(path)))
        print("examples: {}".format(dataset.num_examples))
        for feature in sorted(dataset.features, key=lambda item: item.path.step[0]):
            name = feature.path.step[0]
            if feature.HasField("num_stats"):
                values = feature.num_stats
                missing = dataset.num_examples - values.common_stats.num_non_missing
                print(
                    "  {}: numeric min={:.4g} max={:.4g} mean={:.4g} missing={}".format(
                        name, values.min, values.max, values.mean, missing
                    )
                )
            elif feature.HasField("string_stats"):
                values = feature.string_stats
                missing = dataset.num_examples - values.common_stats.num_non_missing
                top = ", ".join(
                    "{}:{}".format(item.value, int(item.frequency))
                    for item in values.top_values[:5]
                )
                print(
                    "  {}: categorical unique={} missing={} top=[{}]".format(
                        name, values.unique, missing, top
                    )
                )


def _print_schema(pipeline_root):
    print("\n=== SchemaGen artifact ===")
    path = _latest_file(
        os.path.join(pipeline_root, "SchemaGen", "schema", "*", "schema.pbtxt")
    )
    if not path:
        print("not found")
        return
    schema = schema_pb2.Schema()
    with open(path, "r") as f:
        text_format.Parse(f.read(), schema)
    print("URI: {}".format(os.path.dirname(path)))
    print(text_format.MessageToString(schema))


def _print_anomalies(pipeline_root):
    print("\n=== ExampleValidator anomaly artifacts ===")
    found = False
    for split in ("train", "eval"):
        path = _latest_file(
            os.path.join(
                pipeline_root,
                "ExampleValidator",
                "anomalies",
                "*",
                "Split-{}".format(split),
                "SchemaDiff.pb",
            )
        )
        if not path:
            continue
        found = True
        anomalies = anomalies_pb2.Anomalies()
        with open(path, "rb") as f:
            anomalies.ParseFromString(f.read())
        healthy = not bool(anomalies.anomaly_info)
        print("{} URI: {}".format(split, os.path.dirname(path)))
        if healthy:
            print("No anomalies detected.")
        else:
            print(text_format.MessageToString(anomalies))
        print("{} pipeline health: {}".format(split, "HEALTHY" if healthy else "UNHEALTHY"))
    if not found:
        print("not found (run the pipeline first)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pipeline-root",
        default=os.path.join(os.path.dirname(__file__), "outputs", "obesity_pipeline"),
    )
    args = parser.parse_args()
    pipeline_root = os.path.abspath(args.pipeline_root)
    print("Inspecting {}".format(pipeline_root))
    _print_examples(pipeline_root)
    _print_statistics(pipeline_root)
    _print_schema(pipeline_root)
    _print_anomalies(pipeline_root)


if __name__ == "__main__":
    main()
