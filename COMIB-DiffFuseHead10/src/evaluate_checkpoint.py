from __future__ import absolute_import, division, print_function

import argparse
import os
import sys
from pathlib import Path

import torch

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if __package__ is None or __package__ == "":
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

from dfmodules.backbone import (
    configure_huggingface_endpoint,
    patch_backbone_xsoftmax_for_torch,
    prepare_backbone_files,
)
from src.artifacts import save_json, save_predictions
from src.common import setup_device, str2bool
from src.data import build_data_loaders
from src.train import build_model
from src.utils.evaluation import evaluate, format_metrics, validate_class7_thresholds


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--local_files_only", type=str2bool, default=True)
    parser.add_argument("--batch_progress", type=str2bool, default=True)
    parser.add_argument("--output_dir", type=str, default=None)
    return parser


def load_checkpoint(path):
    with Path(path).open("rb") as handle:
        try:
            return torch.load(handle, map_location="cpu", weights_only=False)
        except TypeError:
            handle.seek(0)
            return torch.load(handle, map_location="cpu")


def main():
    cli = build_parser().parse_args()
    checkpoint_path = Path(cli.checkpoint).expanduser().resolve()
    checkpoint = load_checkpoint(str(checkpoint_path))
    if checkpoint.get("format") != "COMIB model checkpoint v1":
        raise ValueError("Unsupported checkpoint format: {}".format(checkpoint.get("format")))

    args = argparse.Namespace(**checkpoint["config"])
    if cli.data_dir is not None:
        args.data_dir = cli.data_dir
    if cli.cache_dir is not None:
        args.cache_dir = cli.cache_dir
    args.gpu_id = cli.gpu_id
    args.local_files_only = cli.local_files_only
    args.batch_progress = cli.batch_progress
    args.hf_endpoint = getattr(args, "hf_endpoint", "https://hf-mirror.com")
    args.class7_thresholds = validate_class7_thresholds(
        getattr(args, "class7_thresholds", [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5])
    ).tolist()

    configure_huggingface_endpoint(args)
    args.backbone_path = prepare_backbone_files(args)
    device = setup_device(args)
    train_loader, dev_loader, test_loader, visual_dim, acoustic_dim = build_data_loaders(args)
    _ = train_loader
    if visual_dim != checkpoint["config"]["visual_dim"]:
        raise ValueError("Visual feature dimension does not match checkpoint.")
    if acoustic_dim != checkpoint["config"]["acoustic_dim"]:
        raise ValueError("Acoustic feature dimension does not match checkpoint.")

    model = build_model(args, visual_dim, acoustic_dim)
    patch_backbone_xsoftmax_for_torch()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    data_loader = dev_loader if cli.split == "dev" else test_loader
    metrics, outputs = evaluate(
        model,
        data_loader,
        device,
        desc="Checkpoint {}".format(cli.split),
        show_progress=cli.batch_progress,
        return_outputs=True,
        class7_thresholds=args.class7_thresholds,
    )

    output_dir = Path(cli.output_dir).expanduser().resolve() if cli.output_dir else checkpoint_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    output_prefix = "reevaluation_{}".format(cli.split)
    save_predictions(
        output_dir / "{}_predictions.npz".format(output_prefix),
        outputs["predictions"],
        outputs["labels"],
    )
    save_json(
        output_dir / "{}_metrics.json".format(output_prefix),
        {
            "checkpoint": str(checkpoint_path),
            "seed": checkpoint["seed"],
            "epoch": checkpoint["epoch"],
            "split": cli.split,
            "metrics": metrics,
        },
    )
    print(format_metrics("{}_{}".format(args.dataset, cli.split), metrics))


if __name__ == "__main__":
    main()
