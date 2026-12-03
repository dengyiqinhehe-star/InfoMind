from __future__ import absolute_import, division, print_function

import argparse
import pathlib
import sys
import tempfile
import types

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def install_transformers_stub():
    if "transformers" in sys.modules:
        return
    transformers = types.ModuleType("transformers")
    transformers.AutoModel = object
    transformers.AutoTokenizer = object

    def get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps):
        _ = num_warmup_steps, num_training_steps
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)

    transformers.get_linear_schedule_with_warmup = get_linear_schedule_with_warmup
    transformers_utils = types.ModuleType("transformers.utils")
    transformers_utils.logging = types.SimpleNamespace(set_verbosity_error=lambda: None)
    sys.modules["transformers"] = transformers
    sys.modules["transformers.utils"] = transformers_utils


class DummyBackbone(nn.Module):
    def __init__(self, hidden_size=32, vocab_size=128):
        super(DummyBackbone, self).__init__()
        self.config = types.SimpleNamespace(hidden_size=hidden_size)
        self.embedding = nn.Embedding(vocab_size, hidden_size)

    def forward(self, input_ids, attention_mask=None, return_dict=True):
        _ = attention_mask, return_dict
        return types.SimpleNamespace(last_hidden_state=self.embedding(input_ids))


def build_loader(sample_count=6):
    modality_length = 6
    dataset = TensorDataset(
        torch.randint(0, 128, (sample_count, modality_length + 1)),
        torch.ones(sample_count, modality_length + 1, dtype=torch.long),
        torch.randn(sample_count, modality_length, 8),
        torch.randn(sample_count, modality_length, 8),
        torch.full((sample_count,), modality_length, dtype=torch.long),
        torch.linspace(-2.0, 2.0, sample_count),
    )
    return DataLoader(dataset, batch_size=2, shuffle=False)


def main():
    install_transformers_stub()
    from dfmodules import model as model_module
    from src import train as train_module

    model_module.load_backbone = lambda **kwargs: DummyBackbone()
    args = argparse.Namespace(
        seed=11,
        av_lstm_hidden_size=16,
        av_lstm_num_layers=1,
        cam_num_heads=4,
        diffusion_beta_start=1e-5,
        diffusion_beta_end=0.02,
        cache_dir=None,
        local_files_only=True,
        backbone_path="dummy",
        ib_bottleneck_dim=8,
        ib_loss_weight=1.0,
        ib_conditional_hsic_ridge=1e-3,
        comib_enabled=True,
        comib_state_dim=16,
        comib_residual_scale_init=0.1,
        comib_shared_projection_alpha_init=0.1,
        tom_state_dim=8,
        tom_temperature=1.0,
        tom_feedback_dim=2,
        tom_enabled=False,
        learning_rate=1e-4,
        weight_decay=0.0,
        gradient_accumulation_step=1,
        n_epochs=2,
        patience=20,
        dropout_prob=0.2,
        diffusion_steps=5,
        warmup_proportion=0.0,
        max_grad_norm=1.0,
        batch_progress=False,
        diffusion_loss_weight=0.1,
        ib_shared_kl_weight=0.001,
        ib_private_weight=0.1,
        comib_unimodal_weight=0.1,
        dataset="mosi",
        save_predictions=True,
        save_checkpoints=True,
    )
    loader = build_loader()
    global_best = {
        "score": None,
        "seed": None,
        "epoch": None,
        "dev_metrics": None,
        "test_metrics": None,
    }

    with tempfile.TemporaryDirectory() as temp_dir:
        run_dir = pathlib.Path(temp_dir) / "run"
        run_dir.mkdir()
        record = train_module.run_one_seed(
            args=args,
            seed=11,
            seed_index=1,
            num_seeds=1,
            train_loader=loader,
            dev_loader=loader,
            test_loader=loader,
            visual_dim=8,
            acoustic_dim=8,
            device=torch.device("cpu"),
            global_best=global_best,
            run_dir=run_dir,
            run_config=dict(vars(args)),
        )
        seed_dir = run_dir / "seed_11"
        assert record["seed"] == 11
        assert (seed_dir / "history.jsonl").is_file()
        assert len((seed_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()) == 2
        assert (seed_dir / "best.json").is_file()
        assert (seed_dir / "test_predictions.npz").is_file()
        assert (seed_dir / "best_model.pt").is_file()

    print("Training persistence integration test passed.")


if __name__ == "__main__":
    main()
