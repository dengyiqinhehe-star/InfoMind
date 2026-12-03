from __future__ import absolute_import, division, print_function

import argparse
import json
import pathlib
import sys
import tempfile

import numpy as np
import torch
import torch.nn as nn


PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.artifacts import (
    METRIC_KEYS,
    aggregate_metric_records,
    append_jsonl,
    initialize_run,
    save_checkpoint,
    save_json,
    save_predictions,
    save_summary_csv,
)


def metric_record(offset):
    return {key: float(index + offset) / 10.0 for index, key in enumerate(METRIC_KEYS)}


def main():
    with tempfile.TemporaryDirectory() as temp_dir:
        args = argparse.Namespace(
            output_dir=temp_dir,
            run_name="artifact_test",
            dataset="mosi",
            gpu_id=-1,
        )
        run_dir, config = initialize_run(args, [11, 22], PROJECT_ROOT)
        append_jsonl(run_dir / "seed_11" / "history.jsonl", {"epoch": 1, "loss": 0.5})
        save_predictions(
            run_dir / "seed_11" / "test_predictions.npz",
            predictions=[0.1, 0.2],
            labels=[0.0, 1.0],
        )

        model = nn.Linear(3, 1)
        checkpoint_path = run_dir / "seed_11" / "best_model.pt"
        save_checkpoint(
            checkpoint_path,
            model,
            seed=11,
            epoch=3,
            selection_score=1.2,
            dev_metrics=metric_record(1),
            config=config,
        )
        with checkpoint_path.open("rb") as handle:
            checkpoint = torch.load(handle, map_location="cpu")
        assert checkpoint["format"] == "COMIB model checkpoint v1"
        assert checkpoint["seed"] == 11

        records = [
            {
                "seed": 11,
                "best_epoch": 3,
                "selection_score": 1.2,
                "dev_metrics": metric_record(1),
                "test_metrics": metric_record(2),
            },
            {
                "seed": 22,
                "best_epoch": 4,
                "selection_score": 1.3,
                "dev_metrics": metric_record(3),
                "test_metrics": metric_record(4),
            },
        ]
        aggregate = aggregate_metric_records(records)
        save_json(run_dir / "summary.json", {"records": records, "aggregate": aggregate})
        save_summary_csv(run_dir / "summary.csv", records, aggregate)

        assert (run_dir / "config.json").is_file()
        assert (run_dir / "environment.json").is_file()
        assert (run_dir / "seed_11" / "history.jsonl").is_file()
        assert (run_dir / "seed_11" / "test_predictions.npz").is_file()
        assert (run_dir / "summary.csv").is_file()
        with (run_dir / "summary.json").open("r", encoding="utf-8") as handle:
            summary = json.load(handle)
        expected_mean = np.mean([metric_record(2)["ACC7"], metric_record(4)["ACC7"]])
        assert abs(summary["aggregate"]["test_metrics"]["ACC7"]["mean"] - expected_mean) < 1e-9

    print("Artifact persistence test passed.")


if __name__ == "__main__":
    main()
