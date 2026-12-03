from __future__ import absolute_import, division, print_function

import argparse
import csv
import json
import os
import pickle
from pathlib import Path

import numpy as np


SPLIT_NAMES = {
    "train": "train",
    "valid": "dev",
    "test": "test",
}


def build_parser():
    project_root = Path(__file__).resolve().parents[1]
    workspace_root = project_root.parent
    parser = argparse.ArgumentParser(
        description="Convert downloaded UniMSE feature bundles into DiffuFuse datasets."
    )
    parser.add_argument("--source_root", type=Path, default=workspace_root)
    parser.add_argument("--output_dir", type=Path, default=project_root / "datasets")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=("mosi", "mosei"),
        default=("mosi", "mosei"),
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def read_tsv(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def normalize_value(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def validate_identity(dataset, feature_id, text_row, row_index):
    feature_values = tuple(normalize_value(value) for value in feature_id)
    if dataset == "mosi":
        text_values = (text_row["id"], text_row["start"], text_row["stop"])
        if feature_values != text_values:
            raise ValueError(
                "MOSI identity mismatch at row {}: feature={} text={}".format(
                    row_index, feature_values, text_values
                )
            )
    else:
        text_values = (text_row["vid"], text_row["start"], text_row["stop"])
        same_video = feature_values[0] == text_values[0]
        same_times = np.allclose(
            np.asarray(feature_values[1:], dtype=np.float64),
            np.asarray(text_values[1:], dtype=np.float64),
            atol=1e-3,
            rtol=0.0,
        )
        if not same_video or not same_times:
            raise ValueError(
                "MOSEI identity mismatch at row {}: feature={} text={}".format(
                    row_index, feature_values, text_values
                )
            )
    return "|".join(feature_values)


def nonzero_length(sequence):
    nonzero_rows = np.any(sequence != 0, axis=1)
    indices = np.flatnonzero(nonzero_rows)
    return int(indices[-1] + 1) if indices.size else 1


def convert_split(dataset, split_name, feature_split, text_rows):
    required_keys = {"vision", "audio", "labels", "id"}
    missing = required_keys.difference(feature_split)
    if missing:
        raise ValueError(
            "{} {} is missing feature keys: {}".format(
                dataset, split_name, sorted(missing)
            )
        )

    vision = feature_split["vision"]
    audio = feature_split["audio"]
    labels = np.asarray(feature_split["labels"]).reshape(-1)
    feature_ids = feature_split["id"]
    sample_count = len(labels)
    lengths = {
        "vision": len(vision),
        "audio": len(audio),
        "id": len(feature_ids),
        "text": len(text_rows),
    }
    if any(length != sample_count for length in lengths.values()):
        raise ValueError(
            "{} {} length mismatch: labels={}, {}".format(
                dataset, split_name, sample_count, lengths
            )
        )

    text_labels = np.asarray([float(row["label"]) for row in text_rows])
    if not np.allclose(labels.astype(np.float64), text_labels, atol=1e-5, rtol=0.0):
        raise ValueError("{} {} labels do not match the TSV file".format(dataset, split_name))

    converted = []
    for index, (visual_item, acoustic_item, label, feature_id, text_row) in enumerate(
        zip(vision, audio, labels, feature_ids, text_rows)
    ):
        segment_id = validate_identity(dataset, feature_id, text_row, index)
        raw_text = text_row["text"].strip()
        if not raw_text:
            raise ValueError(
                "{} {} has empty text at row {}".format(dataset, split_name, index)
            )

        visual_item = np.asarray(visual_item, dtype=np.float32)
        acoustic_item = np.asarray(acoustic_item, dtype=np.float32)
        fields = (
            None,
            visual_item,
            acoustic_item,
            raw_text,
            nonzero_length(visual_item),
            nonzero_length(acoustic_item),
        )
        converted.append((fields, float(label), segment_id))
    return converted


def atomic_pickle_dump(value, output_path):
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary_path.open("wb") as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(str(temporary_path), str(output_path))


def prepare_dataset(dataset, source_root, output_dir, overwrite):
    feature_path = source_root / "{}_data_0610.pkl".format(dataset)
    text_dir = source_root / "texts" / dataset
    if not feature_path.is_file():
        raise FileNotFoundError(str(feature_path))
    if not text_dir.is_dir():
        raise FileNotFoundError(str(text_dir))

    print("Loading {}".format(feature_path), flush=True)
    with feature_path.open("rb") as handle:
        feature_data = pickle.load(handle)

    manifest_splits = {}
    for source_split, output_split in SPLIT_NAMES.items():
        output_path = output_dir / "{}_{}.pkl".format(dataset, output_split)
        if output_path.exists() and not overwrite:
            raise FileExistsError(
                "{} already exists; pass --overwrite to replace it".format(output_path)
            )
        text_path = text_dir / "{}.tsv".format(source_split)
        if source_split not in feature_data:
            raise KeyError("{} has no {} split".format(feature_path, source_split))
        if not text_path.is_file():
            raise FileNotFoundError(str(text_path))

        print("Converting {} {}".format(dataset, source_split), flush=True)
        text_rows = read_tsv(text_path)
        converted = convert_split(
            dataset, source_split, feature_data[source_split], text_rows
        )
        atomic_pickle_dump(converted, output_path)
        manifest_splits[output_split] = {
            "file": output_path.name,
            "samples": len(converted),
            "bytes": output_path.stat().st_size,
            "source_split": source_split,
        }
        print(
            "Wrote {} samples to {}".format(len(converted), output_path),
            flush=True,
        )
        del converted

    return {
        "feature_source": str(feature_path.resolve()),
        "text_source": str(text_dir.resolve()),
        "splits": manifest_splits,
    }


def validate_output(output_dir, datasets):
    for dataset in datasets:
        for output_split in ("train", "dev", "test"):
            path = output_dir / "{}_{}.pkl".format(dataset, output_split)
            print("Validating {}".format(path), flush=True)
            with path.open("rb") as handle:
                data = pickle.load(handle)
            if not data:
                raise ValueError("{} contains no samples".format(path))
            fields, label, segment = data[0]
            if not isinstance(fields[3], str):
                raise TypeError("{} does not contain raw text".format(path))
            if np.asarray(fields[1]).ndim != 2 or np.asarray(fields[2]).ndim != 2:
                raise ValueError("{} contains invalid modality shapes".format(path))
            float(label)
            if not isinstance(segment, str):
                raise TypeError("{} contains an invalid segment id".format(path))
            del data


def main():
    args = build_parser().parse_args()
    source_root = args.source_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "format": "DiffuFuse multimodal pickle v1",
        "datasets": {},
    }
    for dataset in args.datasets:
        manifest["datasets"][dataset] = prepare_dataset(
            dataset, source_root, output_dir, args.overwrite
        )

    validate_output(output_dir, args.datasets)
    manifest_path = output_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=True)
        handle.write("\n")
    print("Dataset preparation complete: {}".format(manifest_path), flush=True)


if __name__ == "__main__":
    main()
