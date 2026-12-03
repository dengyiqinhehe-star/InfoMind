from __future__ import absolute_import, division, print_function

import pathlib
import sys
import types

import torch
import torch.nn as nn


PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def install_transformers_stub():
    """Allow the model graph to be tested without downloading Transformers."""
    if "transformers" in sys.modules:
        return
    transformers = types.ModuleType("transformers")
    transformers.AutoModel = object
    transformers.AutoTokenizer = object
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


def main():
    install_transformers_stub()
    from dfmodules import model as model_module

    model_module.load_backbone = lambda **kwargs: DummyBackbone()
    model = model_module.DiffFuseRegression(
        visual_dim=8,
        acoustic_dim=8,
        av_lstm_hidden_size=16,
        cam_num_heads=4,
        diffusion_steps=5,
        shared_tensor_fusion_dim=4,
        ib_bottleneck_dim=8,
        ib_enabled=True,
        conditional_hsic_ridge=1e-3,
        comib_enabled=True,
        comib_state_dim=16,
        comib_residual_scale_init=0.1,
        comib_shared_projection_alpha_init=0.1,
    )
    model.train()

    batch_size = 3
    modality_length = 6
    input_ids = torch.randint(0, 128, (batch_size, modality_length + 1))
    attention_mask = torch.ones_like(input_ids)
    visual = torch.randn(batch_size, modality_length, 8)
    acoustic = torch.randn(batch_size, modality_length, 8)
    sequence_lengths = torch.full((batch_size,), modality_length, dtype=torch.long)
    labels = torch.randn(batch_size)

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        visual=visual,
        acoustic=acoustic,
        sequence_lengths=sequence_lengths,
        labels=labels,
        return_aux=True,
    )
    assert outputs["logits"].shape == (batch_size,)
    # COMIB produces weights, while the task path keeps the DiffuFuse-width
    # fused representation and original regression head.
    assert outputs["shared_pooled"].shape == (batch_size, 32)
    assert outputs["comib"]["state_vector"].shape == (batch_size, 16)
    assert outputs["comib"]["conflict_vector"].shape == (batch_size, 3)
    assert outputs["comib"]["modality_weights"].shape == (batch_size, 3)
    assert outputs["comib"]["common_shared"].shape == (batch_size, 3, 8)
    assert torch.allclose(
        outputs["comib"]["shared_projection_alpha"],
        torch.tensor(0.1),
        atol=1e-6,
    )
    assert torch.allclose(
        outputs["comib"]["modality_weights"].sum(dim=-1),
        torch.ones(batch_size),
        atol=1e-6,
    )
    assert torch.isfinite(outputs["ib"]["private_conditional_hsic"])
    assert torch.allclose(
        outputs["ib"]["private_redundancy"],
        outputs["ib"]["private_conditional_hsic"],
    )

    # Degenerate kernels must remain finite through normalization and its
    # backward pass.
    from dfmodules.ib import _conditional_hsic

    degenerate_shared = torch.ones(4, 8, requires_grad=True)
    degenerate_private = torch.ones(4, 8, requires_grad=True)
    degenerate_loss = _conditional_hsic(
        degenerate_shared,
        degenerate_private,
        labels=torch.zeros(4),
    )
    degenerate_loss.backward()
    assert torch.isfinite(degenerate_loss)
    assert torch.isfinite(degenerate_shared.grad).all()
    assert torch.isfinite(degenerate_private.grad).all()

    assert model.shared_tensor_mlp[0].normalized_shape == (5 ** 3,)

    task_loss = (outputs["logits"] - labels).pow(2).mean()
    task_loss.backward(retain_graph=True)
    logvar_gradients = [
        parameter.grad
        for name, parameter in model.named_parameters()
        if name.startswith("ib_factorizer.") and ".logvar." in name
    ]
    assert logvar_gradients and all(
        gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum() > 0
        for gradient in logvar_gradients
    ), "Task loss must backpropagate through sampled VIB latents to logvar."
    model.zero_grad()

    diffusion_loss = outputs["visual_diffusion_loss"] + outputs["acoustic_diffusion_loss"]
    ib_loss = (
        0.001 * outputs["ib"]["shared_kl"]
        + outputs["ib"]["private_redundancy"]
    )
    evidence_targets = labels.unsqueeze(1).expand_as(outputs["comib"]["evidence_predictions"])
    evidence_loss = (outputs["comib"]["evidence_predictions"] - evidence_targets).pow(2).mean()
    total_loss = task_loss + 0.1 * diffusion_loss + ib_loss + 0.1 * evidence_loss
    total_loss.backward()

    projection_gradient = model.comib_reasoner.g_shared[-1].weight.grad
    assert (
        projection_gradient is not None
        and torch.isfinite(projection_gradient).all()
        and projection_gradient.abs().sum() > 0
    ), "The shared residual map must receive a training gradient."
    alpha_gradient = model.comib_reasoner.shared_projection_alpha_logit.grad
    assert (
        alpha_gradient is not None
        and torch.isfinite(alpha_gradient).all()
    ), "The shared residual gate must have a finite training gradient."

    required_prefixes = (
        "ib_factorizer.",
        "comib_reasoner.state_initializer.",
        "comib_reasoner.evidence_sentiment_head.",
        "comib_reasoner.routing_head.",
        "comib_reasoner.state_update.",
        "regressor.",
    )
    for prefix in required_prefixes:
        gradients = [
            parameter.grad
            for name, parameter in model.named_parameters()
            if name.startswith(prefix)
        ]
        assert gradients and all(
            gradient is not None and torch.isfinite(gradient).all()
            for gradient in gradients
        ), "Missing or invalid gradients for {}".format(prefix)

    print("COMIB smoke test passed; total_loss={:.6f}".format(total_loss.item()))


if __name__ == "__main__":
    main()
