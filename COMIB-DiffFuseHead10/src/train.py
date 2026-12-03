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
from dfmodules.model import DiffFuseRegression
from src.artifacts import (
    METRIC_KEYS,
    aggregate_metric_records,
    append_jsonl,
    initialize_run,
    save_checkpoint,
    save_json,
    save_predictions,
    save_summary_csv,
    snapshot_sources,
)
from src.common import build_seed_list, progress_bar, set_random_seed, setup_device, str2bool
from src.data import build_data_loaders
from src.training import (
    build_optimizer_and_scheduler,
    train_epoch,
)
from src.utils.evaluation import (
    DEFAULT_CLASS7_THRESHOLDS,
    compute_selection_score,
    evaluate,
    format_metrics,
    validate_class7_thresholds,
)


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="datasets")
    parser.add_argument("--dataset", type=str, default="mosei", choices=["mosi", "mosei"])
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--manual_mirror_download", type=str2bool, default=True)
    parser.add_argument("--max_seq_length", type=int, default=50)
    parser.add_argument("--train_batch_size", type=int, default=64)
    parser.add_argument("--dev_batch_size", type=int, default=64)
    parser.add_argument("--test_batch_size", type=int, default=64)
    parser.add_argument("--n_epochs", type=int, default=50)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--warmup_proportion", type=float, default=0.1)
    parser.add_argument("--gradient_accumulation_step", type=int, default=1)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--dropout_prob", type=float, default=0.2)
    parser.add_argument("--diffusion_steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=5217)
    parser.add_argument("--seeds", type=str, default=None)
    parser.add_argument("--seed_min", type=int, default=1000)
    parser.add_argument("--seed_max", type=int, default=10000)
    parser.add_argument("--num_random_seeds", type=int, default=5)
    parser.add_argument("--seed_sampler_seed", type=int, default=5217)
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--text_index", type=int, default=3)
    parser.add_argument("--visual_index", type=int, default=1)
    parser.add_argument("--acoustic_index", type=int, default=2)
    parser.add_argument("--av_lstm_hidden_size", type=int, default=256)
    parser.add_argument("--av_lstm_num_layers", type=int, default=1)
    parser.add_argument("--cam_num_heads", type=int, default=4)
    parser.add_argument("--diffusion_beta_start", type=float, default=1e-5)
    parser.add_argument("--diffusion_beta_end", type=float, default=0.02)
    parser.add_argument("--diffusion_loss_weight", type=float, default=0.1)
    parser.add_argument(
        "--ib_loss_weight",
        type=float,
        default=0.0,
        help="Compatibility switch: values > 0 enable the IB path; the three IB terms use their own weights below.",
    )
    parser.add_argument("--ib_bottleneck_dim", type=int, default=128)
    parser.add_argument("--ib_shared_kl_weight", type=float, default=1e-3)
    parser.add_argument(
        "--ib_conditional_hsic_ridge",
        type=float,
        default=1e-3,
        help="Ridge stabilizer for the label-kernel residual maker used by conditional HSIC.",
    )
    parser.add_argument(
        "--ib_private_weight",
        type=float,
        default=0.1,
        help="Weight for private/shared redundancy; kept modest so the task loss leads early training.",
    )
    parser.add_argument("--comib_enabled", type=str2bool, default=False)
    parser.add_argument("--comib_state_dim", type=int, default=256)
    parser.add_argument("--comib_residual_scale_init", type=float, default=0.1)
    parser.add_argument(
        "--comib_shared_projection_alpha_init",
        "--comib_shared_projection_scale",
        dest="comib_shared_projection_alpha_init",
        type=float,
        default=0.1,
        help="Initial sigmoid gate alpha for the shared residual latent map; the gate is learned.",
    )
    parser.add_argument("--comib_unimodal_weight", type=float, default=0.1)
    parser.add_argument(
        "--patience",
        type=int,
        default=None,
        help="Stop after this many epochs without validation improvement; defaults to 20 for MOSI and 10 for MOSEI.",
    )
    parser.add_argument("--tom_enabled", type=str2bool, default=False)
    parser.add_argument("--tom_state_dim", type=int, default=128)
    parser.add_argument("--tom_temperature", type=float, default=1.0)
    parser.add_argument("--tom_feedback_dim", type=int, default=2)
    parser.add_argument("--local_files_only", type=str2bool, default=False)
    parser.add_argument("--batch_progress", type=str2bool, default=False)
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--save_checkpoints", type=str2bool, default=False)
    parser.add_argument("--save_predictions", type=str2bool, default=True)
    parser.add_argument("--save_source_snapshot", type=str2bool, default=True)
    parser.add_argument(
        "--class7_thresholds",
        type=float,
        nargs=6,
        default=DEFAULT_CLASS7_THRESHOLDS.tolist(),
        metavar=("T1", "T2", "T3", "T4", "T5", "T6"),
        help="Six strictly increasing cuts used for ACC2/F1/ACC7 decoding.",
    )
    return parser


def build_model(args, visual_dim, acoustic_dim):
    return DiffFuseRegression(
        visual_dim=visual_dim,
        acoustic_dim=acoustic_dim,
        av_lstm_hidden_size=args.av_lstm_hidden_size,
        av_lstm_num_layers=args.av_lstm_num_layers,
        cam_num_heads=args.cam_num_heads,
        shared_tensor_fusion_dim=16,
        diffusion_steps=args.diffusion_steps,
        diffusion_beta_start=args.diffusion_beta_start,
        diffusion_beta_end=args.diffusion_beta_end,
        diffusion_eval_step=None,
        dropout_prob=args.dropout_prob,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
        backbone_path=args.backbone_path,
        ib_bottleneck_dim=args.ib_bottleneck_dim,
        ib_enabled=args.ib_loss_weight > 0,
        conditional_hsic_ridge=args.ib_conditional_hsic_ridge,
        comib_enabled=args.comib_enabled,
        comib_state_dim=args.comib_state_dim,
        comib_residual_scale_init=args.comib_residual_scale_init,
        comib_shared_projection_alpha_init=args.comib_shared_projection_alpha_init,
        tom_state_dim=args.tom_state_dim,
        tom_temperature=args.tom_temperature,
        tom_feedback_dim=args.tom_feedback_dim,
        tom_enabled=args.tom_enabled,
    )


def run_one_seed(
    args,
    seed,
    seed_index,
    num_seeds,
    train_loader,
    dev_loader,
    test_loader,
    visual_dim,
    acoustic_dim,
    device,
    global_best,
    run_dir,
    run_config,
):
    args.seed = seed
    class7_thresholds = getattr(args, "class7_thresholds", DEFAULT_CLASS7_THRESHOLDS.tolist())
    set_random_seed(seed)
    seed_dir = Path(run_dir) / "seed_{}".format(seed)
    seed_dir.mkdir(parents=True, exist_ok=True)
    model = build_model(args, visual_dim, acoustic_dim)
    patch_backbone_xsoftmax_for_torch()
    model.to(device)

    optimizer, scheduler = build_optimizer_and_scheduler(model, train_loader, args)
    best_selection_score = None
    best_epoch = 0
    best_dev_metrics = None
    best_test_metrics = None
    best_test_outputs = None
    checkpoint_path = seed_dir / "best_model.pt"
    epochs_without_improvement = 0
    for epoch_i in range(args.n_epochs):
        epoch_desc = "Seed {}/{} Epoch {}/{} Train".format(seed_index, num_seeds, epoch_i + 1, args.n_epochs)
        dev_desc = "Seed {}/{} Epoch {}/{} Dev".format(seed_index, num_seeds, epoch_i + 1, args.n_epochs)
        test_desc = "Seed {}/{} Epoch {}/{} Test".format(seed_index, num_seeds, epoch_i + 1, args.n_epochs)
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, args, device, desc=epoch_desc)
        dev_metrics = evaluate(
            model,
            dev_loader,
            device,
            dev_desc,
            show_progress=args.batch_progress,
            class7_thresholds=class7_thresholds,
        )
        selection_score = compute_selection_score(dev_metrics)
        is_best = best_selection_score is None or selection_score > best_selection_score
        test_metrics = None
        if is_best:
            epochs_without_improvement = 0
            best_selection_score = selection_score
            best_epoch = epoch_i
            best_dev_metrics = dev_metrics
            best_test_metrics, best_test_outputs = evaluate(
                model,
                test_loader,
                device,
                test_desc,
                show_progress=args.batch_progress,
                return_outputs=True,
                class7_thresholds=class7_thresholds,
            )
            test_metrics = best_test_metrics
            if args.save_predictions:
                save_predictions(
                    seed_dir / "test_predictions.npz",
                    best_test_outputs["predictions"],
                    best_test_outputs["labels"],
                )
            if args.save_checkpoints:
                checkpoint_config = dict(run_config)
                checkpoint_config["seed"] = seed
                checkpoint_config["visual_dim"] = visual_dim
                checkpoint_config["acoustic_dim"] = acoustic_dim
                save_checkpoint(
                    checkpoint_path,
                    model,
                    seed=seed,
                    epoch=epoch_i + 1,
                    selection_score=selection_score,
                    dev_metrics=dev_metrics,
                    config=checkpoint_config,
                )

            seed_record = {
                "seed": seed,
                "best_epoch": best_epoch + 1,
                "selection_score": best_selection_score,
                "dev_metrics": best_dev_metrics,
                "test_metrics": best_test_metrics,
                "checkpoint": str(checkpoint_path) if args.save_checkpoints else None,
                "predictions": str(seed_dir / "test_predictions.npz")
                if args.save_predictions
                else None,
            }
            save_json(seed_dir / "best.json", seed_record)

            if global_best["score"] is None or selection_score > global_best["score"]:
                global_best["score"] = selection_score
                global_best["seed"] = seed
                global_best["epoch"] = epoch_i
                global_best["dev_metrics"] = dev_metrics
                global_best["test_metrics"] = best_test_metrics
        else:
            epochs_without_improvement += 1

        append_jsonl(
            seed_dir / "history.jsonl",
            {
                "epoch": epoch_i + 1,
                "train_loss": train_loss,
                "selection_score": selection_score,
                "is_best": is_best,
                "dev_metrics": dev_metrics,
                "test_metrics": test_metrics,
            },
        )
        if args.patience is not None and epochs_without_improvement >= args.patience:
            print("Early stopping after {} epochs without validation improvement.".format(args.patience))
            break

    seed_record = {
        "seed": seed,
        "best_epoch": best_epoch + 1,
        "selection_score": best_selection_score,
        "dev_metrics": best_dev_metrics,
        "test_metrics": best_test_metrics,
        "checkpoint": str(checkpoint_path) if args.save_checkpoints else None,
        "predictions": str(seed_dir / "test_predictions.npz") if args.save_predictions else None,
    }
    save_json(seed_dir / "best.json", seed_record)
    print(
        "seed_result: seed={}, epoch={}, {}, {}".format(
            seed,
            best_epoch + 1,
            format_metrics("{}_dev".format(args.dataset), best_dev_metrics),
            format_metrics("{}_test".format(args.dataset), best_test_metrics),
        )
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return seed_record


def main():
    args = build_parser().parse_args()
    if args.comib_enabled and args.ib_loss_weight <= 0:
        raise ValueError("--comib_enabled true requires --ib_loss_weight > 0.")
    if args.comib_enabled and args.tom_enabled:
        raise ValueError("COMIB and ToM are alternative reasoning branches; do not enable both.")
    if args.comib_enabled and args.comib_unimodal_weight <= 0:
        raise ValueError("COMIB requires --comib_unimodal_weight > 0 so task-aligned conflict evidence is supervised.")
    if args.patience is None:
        args.patience = 10 if args.dataset == "mosei" else 20
    if args.patience < 1:
        raise ValueError("--patience must be positive.")
    if args.dropout_prob < 0.0 or args.dropout_prob >= 1.0:
        raise ValueError("--dropout_prob must be in [0, 1).")
    if args.diffusion_steps < 1:
        raise ValueError("--diffusion_steps must be positive.")
    if args.comib_state_dim < 1:
        raise ValueError("--comib_state_dim must be positive.")
    if not 0.0 < args.comib_residual_scale_init < 1.0:
        raise ValueError("--comib_residual_scale_init must be strictly between 0 and 1.")
    if not 0.0 < args.comib_shared_projection_alpha_init < 1.0:
        raise ValueError("--comib_shared_projection_alpha_init must be strictly between 0 and 1.")
    if min(
        args.ib_shared_kl_weight,
        args.ib_private_weight,
        args.comib_unimodal_weight,
    ) < 0:
        raise ValueError("Loss weights must be non-negative.")
    args.class7_thresholds = validate_class7_thresholds(args.class7_thresholds).tolist()

    if args.comib_enabled:
        print(
            "Model: COMIB latent-state reasoning (state_dim={}, residual_scale_init={}, unimodal_weight={})".format(
                args.comib_state_dim,
                args.comib_residual_scale_init,
                args.comib_unimodal_weight,
            )
        )
    args.hf_endpoint = "https://hf-mirror.com"
    configure_huggingface_endpoint(args)
    args.backbone_path = prepare_backbone_files(args)
    device = setup_device(args)

    seeds = build_seed_list(args)
    run_dir, run_config = initialize_run(args, seeds, project_root)
    if args.save_source_snapshot:
        snapshot_sources(run_dir, project_root)
    save_json(
        Path(run_dir) / "status.json",
        {"status": "running", "completed_seeds": [], "total_seeds": len(seeds)},
    )
    print("Run directory: {}".format(run_dir))
    if args.save_checkpoints:
        print("Checkpoint saving enabled; five DeBERTa-large checkpoints may require several GB of disk space.")
    seed_records = []
    global_best = {
        "score": None,
        "seed": None,
        "epoch": None,
        "dev_metrics": None,
        "test_metrics": None,
    }

    try:
        train_loader, dev_loader, test_loader, visual_dim, acoustic_dim = build_data_loaders(args)
        for seed_index, seed in enumerate(progress_bar(seeds, desc="training", leave=True, position=0), start=1):
            seed_record = run_one_seed(
                args,
                seed,
                seed_index,
                len(seeds),
                train_loader,
                dev_loader,
                test_loader,
                visual_dim,
                acoustic_dim,
                device,
                global_best,
                run_dir,
                run_config,
            )
            seed_records.append(seed_record)
            save_json(
                Path(run_dir) / "status.json",
                {
                    "status": "running",
                    "completed_seeds": [record["seed"] for record in seed_records],
                    "total_seeds": len(seeds),
                },
            )
    except BaseException as error:
        save_json(
            Path(run_dir) / "status.json",
            {
                "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                "error": repr(error),
                "completed_seeds": [record["seed"] for record in seed_records],
                "total_seeds": len(seeds),
            },
        )
        raise

    if seed_records:
        aggregate = aggregate_metric_records(seed_records)
        summary = {
            "format": "COMIB experiment summary v1",
            "run_dir": str(run_dir),
            "dataset": args.dataset,
            "seeds": seeds,
            "seed_results": seed_records,
            "aggregate": aggregate,
            "global_best": global_best,
        }
        save_json(Path(run_dir) / "summary.json", summary)
        save_summary_csv(Path(run_dir) / "summary.csv", seed_records, aggregate)
        save_json(
            Path(run_dir) / "status.json",
            {
                "status": "completed",
                "completed_seeds": [record["seed"] for record in seed_records],
                "total_seeds": len(seeds),
            },
        )
        aggregate_parts = []
        for key in METRIC_KEYS:
            values = aggregate["test_metrics"][key]
            aggregate_parts.append("{}_mean:{:.6f}".format(key, values["mean"]))
            aggregate_parts.append("{}_std:{:.6f}".format(key, values["std"]))
        print("aggregate_test: {}".format(", ".join(aggregate_parts)))
        if global_best["score"] is not None:
            print(
                "selection: seed={}, epoch={}, {}".format(
                    global_best["seed"],
                    global_best["epoch"] + 1,
                    format_metrics("{}_dev".format(args.dataset), global_best["dev_metrics"]),
                )
            )
            print(
                "result: {}".format(
                    format_metrics("{}_test".format(args.dataset), global_best["test_metrics"]),
                )
            )


if __name__ == "__main__":
    main()
