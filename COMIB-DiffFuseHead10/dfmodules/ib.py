from __future__ import absolute_import, division, print_function

import torch
import torch.nn as nn


class GaussianBottleneck(nn.Module):
    """Diagonal Gaussian bottleneck used by the variational IB factorizer."""

    def __init__(self, input_dim, bottleneck_dim):
        super(GaussianBottleneck, self).__init__()
        self.mu = nn.Linear(input_dim, bottleneck_dim)
        self.logvar = nn.Linear(input_dim, bottleneck_dim)

    def forward(self, inputs):
        mu = self.mu(inputs)
        logvar = self.logvar(inputs).clamp(min=-8.0, max=8.0)
        if self.training:
            noise = torch.randn_like(mu)
            latent = mu + noise * torch.exp(0.5 * logvar)
        else:
            latent = mu
        # KL(q(z|x) || N(0, I)) is the variational compression term.
        kl = 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar).mean()
        return latent, mu, kl


class DeterministicProjection(nn.Module):
    """Deterministic private projection without an information bottleneck."""

    def __init__(self, input_dim, output_dim):
        super(DeterministicProjection, self).__init__()
        self.projection = nn.Linear(input_dim, output_dim)

    def forward(self, inputs):
        latent = self.projection(inputs)
        return latent, latent


def _center_kernel(kernel):
    """Double-center a Gram matrix without constructing an explicit H."""
    row_mean = kernel.mean(dim=1, keepdim=True)
    column_mean = kernel.mean(dim=0, keepdim=True)
    grand_mean = kernel.mean()
    return kernel - row_mean - column_mean + grand_mean


def _rbf_kernel(features, eps=1e-8):
    """Build an RBF Gram matrix with a detached median-heuristic bandwidth."""
    features = features.float()
    pairwise_sq = torch.cdist(features, features, p=2).pow(2)
    detached_distances = pairwise_sq.detach()
    nonzero = detached_distances[detached_distances > eps]
    if nonzero.numel() == 0:
        bandwidth_sq = features.new_tensor(1.0)
    else:
        bandwidth_sq = nonzero.median().clamp(min=eps)
    kernel = torch.exp(-pairwise_sq / (2.0 * bandwidth_sq))
    return _center_kernel(kernel)


def _conditional_hsic(shared, private, labels=None, ridge=1e-3, eps=1e-8):
    """Estimate normalized HSIC(shared, private | labels) on one minibatch."""
    batch_size = shared.size(0)
    if batch_size < 3:
        return shared.new_zeros(())

    shared_kernel = _rbf_kernel(shared)
    private_kernel = _rbf_kernel(private)
    if labels is None:
        residual_shared = shared_kernel
        residual_private = private_kernel
    else:
        label_values = labels.reshape(batch_size, -1).float()
        label_kernel = _rbf_kernel(label_values)
        identity = torch.eye(batch_size, device=shared.device, dtype=shared.dtype)
        # R = I - Q(Q + ridge I)^(-1), with Q the centered label Gram.
        regularized = label_kernel + ridge * identity
        residual_maker = identity - label_kernel @ torch.linalg.solve(regularized, identity)
        residual_shared = residual_maker @ shared_kernel @ residual_maker
        residual_private = residual_maker @ private_kernel @ residual_maker

    numerator = (residual_shared * residual_private).sum()
    # Clamp energies before sqrt so degenerate residual kernels cannot expose
    # sqrt(0) to autograd in the normalization denominator.
    shared_energy = residual_shared.pow(2).sum().clamp_min(eps)
    private_energy = residual_private.pow(2).sum().clamp_min(eps)
    denominator = shared_energy.sqrt() * private_energy.sqrt()
    return (numerator / denominator).clamp(min=0.0)


class InformationBottleneckFactorizer(nn.Module):
    """Factorize pooled multimodal features into usable shared/private latents.

    The returned KL and redundancy values are kept separate so the
    outer training objective can implement:

        L = L_task + lambda_diff * L_diff
            + lambda_IB * L_shared_KL
            + lambda_priv * L_priv

    Only the shared KL is the IB compression term. Private redundancy is an
    explicit conditional-independence constraint. It removes the label-
    explainable component before estimating nonlinear shared/private
    dependence, so useful sentiment information can remain in both branches.
    No shared-alignment term is used, so modality disagreement is preserved
    for COMIB routing.
    """

    def __init__(
        self,
        hidden_size,
        bottleneck_dim=128,
        conditional_hsic_ridge=1e-3,
    ):
        super(InformationBottleneckFactorizer, self).__init__()
        if conditional_hsic_ridge <= 0:
            raise ValueError("conditional_hsic_ridge must be positive.")
        self.conditional_hsic_ridge = conditional_hsic_ridge
        self.text_shared = GaussianBottleneck(hidden_size, bottleneck_dim)
        self.visual_shared = GaussianBottleneck(hidden_size, bottleneck_dim)
        self.acoustic_shared = GaussianBottleneck(hidden_size, bottleneck_dim)
        self.text_private = DeterministicProjection(hidden_size, bottleneck_dim)
        self.visual_private = DeterministicProjection(hidden_size, bottleneck_dim)
        self.acoustic_private = DeterministicProjection(hidden_size, bottleneck_dim)

    def forward(
        self,
        text_vector,
        visual_shared_vector,
        acoustic_shared_vector,
        text_private_vector,
        visual_private_vector,
        acoustic_private_vector,
        labels=None,
    ):
        text_shared, text_shared_mu, text_kl = self.text_shared(text_vector)
        visual_shared, visual_shared_mu, visual_kl = self.visual_shared(visual_shared_vector)
        acoustic_shared, acoustic_shared_mu, acoustic_kl = self.acoustic_shared(acoustic_shared_vector)
        text_private, text_private_mu = self.text_private(text_private_vector)
        visual_private, visual_private_mu = self.visual_private(visual_private_vector)
        acoustic_private, acoustic_private_mu = self.acoustic_private(acoustic_private_vector)

        # Use deterministic posterior means for the structural constraint.
        # Conditional HSIC removes dependence explainable by the sentiment
        # target before penalizing remaining nonlinear dependence.
        private_conditional_hsic = (
            _conditional_hsic(
                text_shared_mu,
                text_private_mu,
                labels=labels,
                ridge=self.conditional_hsic_ridge,
            )
            + _conditional_hsic(
                visual_shared_mu,
                visual_private_mu,
                labels=labels,
                ridge=self.conditional_hsic_ridge,
            )
            + _conditional_hsic(
                acoustic_shared_mu,
                acoustic_private_mu,
                labels=labels,
                ridge=self.conditional_hsic_ridge,
            )
        ) / 3.0

        shared_kl = (text_kl + visual_kl + acoustic_kl) / 3.0
        return {
            "text_shared": text_shared,
            "visual_shared": visual_shared,
            "acoustic_shared": acoustic_shared,
            "text_shared_mu": text_shared_mu,
            "visual_shared_mu": visual_shared_mu,
            "acoustic_shared_mu": acoustic_shared_mu,
            "text_private": text_private,
            "visual_private": visual_private,
            "acoustic_private": acoustic_private,
            "shared_kl": shared_kl,
            # Keep the old key for checkpoint/training compatibility.
            "private_redundancy": private_conditional_hsic,
            "private_conditional_hsic": private_conditional_hsic,
        }
