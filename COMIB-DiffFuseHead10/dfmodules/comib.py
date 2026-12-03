from __future__ import absolute_import, division, print_function

import math

import torch
import torch.nn as nn


def task_aligned_conflict(evidence_predictions):
    """Compute pairwise modality disagreement on the MOSI/MOSEI label scale.

    Args:
        evidence_predictions: Tensor [batch, 3] ordered as text, audio, visual.

    Returns:
        conflict_matrix: Tensor [batch, 3, 3] in [0, 1].
        conflict_vector: Tensor [batch, 3] ordered as text-audio,
            text-visual, and audio-visual.
    """
    prediction_gap = torch.abs(
        evidence_predictions.unsqueeze(2) - evidence_predictions.unsqueeze(1)
    )
    conflict_matrix = (prediction_gap / 6.0).clamp(min=0.0, max=1.0)
    conflict_vector = torch.stack(
        [
            conflict_matrix[:, 0, 1],
            conflict_matrix[:, 0, 2],
            conflict_matrix[:, 1, 2],
        ],
        dim=-1,
    )
    return conflict_matrix, conflict_vector


class COMIBReasoner(nn.Module):
    """Infer state-conditioned modality weights from shared/private evidence.

    The shared consensus initializes a sample-conditioned state prior. Text,
    audio, and visual evidence then update that prior through a lightweight
    conflict-conditioned routing block:

        z0 = init(S)
        delta_z = update(z0, E_t, E_a, E_v, C_ta, C_tv, C_av)
        z = LayerNorm(z0 + eta * delta_z)

    The returned modality weights are consumed by the outer DiffuFuse fusion
    head. The state is an internal reasoning variable, not a replacement task
    representation. The evidence heads are auxiliary task-alignment heads;
    their predictions make pairwise conflict comparable across modalities.
    """

    def __init__(
        self,
        hidden_size,
        state_dim=256,
        dropout_prob=0.1,
        residual_scale_init=0.1,
        shared_projection_alpha_init=0.1,
    ):
        super(COMIBReasoner, self).__init__()
        if state_dim < 1:
            raise ValueError("state_dim must be positive.")
        if not 0.0 < residual_scale_init < 1.0:
            raise ValueError("residual_scale_init must be strictly between 0 and 1.")
        if not 0.0 < shared_projection_alpha_init < 1.0:
            raise ValueError("shared_projection_alpha_init must be strictly between 0 and 1.")

        self.g_shared = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        # Start from the identity map so the public-space adapter does not
        # disrupt the established COMIB routing at initialization.
        nn.init.zeros_(self.g_shared[-1].weight)
        nn.init.zeros_(self.g_shared[-1].bias)
        self.shared_projection_norm = nn.LayerNorm(hidden_size)
        alpha_logit = math.log(
            shared_projection_alpha_init / (1.0 - shared_projection_alpha_init)
        )
        self.shared_projection_alpha_logit = nn.Parameter(
            torch.tensor(alpha_logit, dtype=torch.float32)
        )

        routing_hidden = max(32, state_dim // 2)
        self.shared_consensus_score = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 1),
        )
        self.state_initializer = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, state_dim),
            nn.GELU(),
            nn.LayerNorm(state_dim),
        )
        # One shared encoder places all modalities in a comparable evidence
        # space while retaining their separate shared/private inputs.
        self.evidence_encoder = nn.Sequential(
            nn.LayerNorm(hidden_size * 2),
            nn.Linear(hidden_size * 2, state_dim),
            nn.GELU(),
            nn.LayerNorm(state_dim),
        )
        self.evidence_sentiment_head = nn.Sequential(
            nn.Linear(state_dim, routing_hidden),
            nn.GELU(),
            nn.Linear(routing_hidden, 1),
        )
        self.routing_head = nn.Sequential(
            nn.LayerNorm(state_dim * 2 + 3),
            nn.Linear(state_dim * 2 + 3, routing_hidden),
            nn.GELU(),
            nn.Linear(routing_hidden, 1),
        )
        self.conflict_encoder = nn.Sequential(
            nn.Linear(3, state_dim),
            nn.GELU(),
            nn.LayerNorm(state_dim),
        )
        self.state_update = nn.Sequential(
            nn.LayerNorm(state_dim * 2),
            nn.Linear(state_dim * 2, state_dim),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(state_dim, state_dim),
        )
        self.output_norm = nn.LayerNorm(state_dim)
        scale_logit = math.log(residual_scale_init / (1.0 - residual_scale_init))
        self.residual_scale_logit = nn.Parameter(torch.tensor(scale_logit, dtype=torch.float32))

    def forward(
        self,
        text_shared,
        acoustic_shared,
        visual_shared,
        text_private,
        acoustic_private,
        visual_private,
    ):
        # A single shared residual map gives all modalities a common
        # coordinate transform without forcing their samples to coincide.
        shared_stack = torch.stack(
            [text_shared, acoustic_shared, visual_shared],
            dim=1,
        )
        shared_projection_alpha = torch.sigmoid(
            self.shared_projection_alpha_logit
        )
        common_shared = self.shared_projection_norm(
            shared_stack + shared_projection_alpha * self.g_shared(shared_stack)
        )
        shared_components = torch.stack(
            [common_shared[:, 0], common_shared[:, 1], common_shared[:, 2]],
            dim=1,
        )
        private_components = torch.stack(
            [text_private, acoustic_private, visual_private],
            dim=1,
        )

        shared_weights = torch.softmax(
            self.shared_consensus_score(shared_components).squeeze(-1),
            dim=-1,
        )
        shared_consensus = (
            shared_components * shared_weights.unsqueeze(-1)
        ).sum(dim=1)
        state_prior = self.state_initializer(shared_consensus)

        evidence_inputs = torch.cat([shared_components, private_components], dim=-1)
        evidence = self.evidence_encoder(evidence_inputs)
        # MOSI/MOSEI sentiment targets lie in [-3, 3]. Bounding the auxiliary
        # predictions makes pairwise disagreement interpretable in [0, 1].
        evidence_predictions = 3.0 * torch.tanh(
            self.evidence_sentiment_head(evidence).squeeze(-1)
        )
        conflict_matrix, conflict_vector = task_aligned_conflict(evidence_predictions)

        # The evidence heads are trained by ground-truth sentiment. Detaching C
        # here prevents the final task objective from gaming the conflict values.
        routing_conflict = conflict_matrix.detach()
        expanded_prior = state_prior.unsqueeze(1).expand(-1, evidence.size(1), -1)
        routing_inputs = torch.cat(
            [expanded_prior, evidence, routing_conflict],
            dim=-1,
        )
        initial_routing_logits = self.routing_head(routing_inputs).squeeze(-1)
        initial_weights = torch.softmax(initial_routing_logits, dim=-1)
        routed_evidence = (evidence * initial_weights.unsqueeze(-1)).sum(dim=1)

        conflict_context = self.conflict_encoder(conflict_vector.detach())
        state_update = self.state_update(
            torch.cat([routed_evidence, conflict_context], dim=-1)
        )
        residual_scale = torch.sigmoid(self.residual_scale_logit)
        state_vector = self.output_norm(state_prior + residual_scale * state_update)

        # Re-score each modality after the state update. This makes the state
        # reasoning part of the weight-generation path while still returning
        # only weights to the task fusion head.
        state_routing_inputs = torch.cat(
            [
                state_vector.unsqueeze(1).expand(-1, evidence.size(1), -1),
                evidence,
                routing_conflict,
            ],
            dim=-1,
        )
        routing_logits = self.routing_head(state_routing_inputs).squeeze(-1)
        modality_weights = torch.softmax(routing_logits, dim=-1)

        return {
            "state_vector": state_vector,
            "state_prior": state_prior,
            "state_update": state_update,
            "initial_weights": initial_weights,
            "shared_consensus": shared_consensus,
            "common_shared": common_shared,
            "shared_projection_alpha": shared_projection_alpha,
            "shared_weights": shared_weights,
            "evidence": evidence,
            "evidence_predictions": evidence_predictions,
            "conflict_matrix": conflict_matrix,
            "conflict_vector": conflict_vector,
            "modality_weights": modality_weights,
            "residual_scale": residual_scale,
        }
