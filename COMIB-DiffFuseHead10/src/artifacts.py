from __future__ import absolute_import, division, print_function

import csv
import hashlib
import json
import os
import platform
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch


METRIC_KEYS = (
    "loss",
    "mae",
    "corr",
    "accNon0",
    "f_scoreNon0",
    "accAll",
    "f_scoreAll",
    "ACC7",
)


def _json_value(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if torch.is_tensor(value):
        if value.numel() == 1:
            return value.detach().cpu().item()
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def save_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(_json_value(payload), handle, ensure_ascii=True, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(str(tmp_path), str(path))


def append_jsonl(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_json_value(payload), ensure_ascii=True, sort_keys=True))
        handle.write("\n")


def save_predictions(path, predictions, labels):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("wb") as handle:
        np.savez_compressed(
            handle,
            predictions=np.asarray(predictions, dtype=np.float32),
            labels=np.asarray(labels, dtype=np.float32),
            indices=np.arange(len(labels), dtype=np.int64),
        )
    os.replace(str(tmp_path), str(path))


def save_checkpoint(path, model, seed, epoch, selection_score, dev_metrics, config):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    payload = {
        "format": "COMIB model checkpoint v1",
        "seed": int(seed),
        "epoch": int(epoch),
        "selection_score": float(selection_score),
        "dev_metrics": _json_value(dev_metrics),
        "config": _json_value(config),
        "model_state_dict": model.state_dict(),
    }
    with tmp_path.open("wb") as handle:
        torch.save(payload, handle)
    os.replace(str(tmp_path), str(path))


def aggregate_metric_records(seed_records):
    aggregate = {}
    for split in ("dev_metrics", "test_metrics"):
        split_summary = {}
        for key in METRIC_KEYS:
            values = np.asarray(
                [record[split][key] for record in seed_records],
                dtype=np.float64,
            )
            split_summary[key] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "values": values.tolist(),
            }
        aggregate[split] = split_summary
    return aggregate


def save_summary_csv(path, seed_records, aggregate):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["row", "seed", "best_epoch", "selection_score"]
    for split_name in ("dev", "test"):
        fieldnames.extend("{}_{}".format(split_name, key) for key in METRIC_KEYS)

    rows = []
    for record in seed_records:
        row = {
            "row": "seed",
            "seed": record["seed"],
            "best_epoch": record["best_epoch"],
            "selection_score": record["selection_score"],
        }
        for split_name, record_key in (("dev", "dev_metrics"), ("test", "test_metrics")):
            for key in METRIC_KEYS:
                row["{}_{}".format(split_name, key)] = record[record_key][key]
        rows.append(row)

    for statistic in ("mean", "std"):
        row = {"row": statistic, "seed": "", "best_epoch": "", "selection_score": ""}
        for split_name, record_key in (("dev", "dev_metrics"), ("test", "test_metrics")):
            for key in METRIC_KEYS:
                row["{}_{}".format(split_name, key)] = aggregate[record_key][key][statistic]
        rows.append(row)

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(str(tmp_path), str(path))


def _safe_run_name(run_name):
    if not run_name or not re.match(r"^[A-Za-z0-9][A-Za-z0-9._-]*$", run_name):
        raise ValueError(
            "--run_name must start with an alphanumeric character and contain only letters, digits, '.', '_' or '-'."
        )
    return run_name


def initialize_run(args, seeds, project_root):
    output_root = Path(args.output_dir).expanduser()
    if not output_root.is_absolute():
        output_root = Path(project_root) / output_root
    run_name = args.run_name
    if run_name is None:
        run_name = "{}_{}".format(args.dataset, datetime.now().strftime("%Y%m%d_%H%M%S"))
    run_name = _safe_run_name(run_name)
    run_dir = output_root.resolve() / run_name
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(
            "Run directory is not empty: {}. Choose a different --run_name.".format(run_dir)
        )
    run_dir.mkdir(parents=True, exist_ok=True)

    config = dict(vars(args))
    config["resolved_seeds"] = list(seeds)
    config["run_dir"] = str(run_dir)
    save_json(run_dir / "config.json", config)
    save_json(
        run_dir / "environment.json",
        {
            "created_at": datetime.now().isoformat(),
            "command": [sys.executable] + sys.argv,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(args.gpu_id)
            if torch.cuda.is_available() and args.gpu_id >= 0
            else None,
        },
    )
    return run_dir, config


def snapshot_sources(run_dir, project_root):
    project_root = Path(project_root)
    snapshot_root = Path(run_dir) / "source_snapshot"
    for relative_root in ("src", "dfmodules"):
        source_root = project_root / relative_root
        for source_path in source_root.rglob("*.py"):
            relative_path = source_path.relative_to(project_root)
            destination = snapshot_root / relative_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(source_path), str(destination))
    readme = project_root / "README.md"
    if readme.exists():
        shutil.copy2(str(readme), str(snapshot_root / "README.md"))

    hashes = {}
    for source_path in snapshot_root.rglob("*"):
        if source_path.is_file():
            digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
            hashes[str(source_path.relative_to(snapshot_root)).replace("\\", "/")] = digest
    save_json(snapshot_root / "sha256.json", hashes)
