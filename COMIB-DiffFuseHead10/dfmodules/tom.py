from __future__ import absolute_import, division, print_function

import torch
import torch.nn as nn
import torch.nn.functional as F


class CognitiveStateSpace(nn.Module):
    """Infer a sample-level cognitive state and adaptive modality weights.

    The available MOSI/MOSEI data do not contain learner histories, reaction
    times, or confidence reports. Therefore this module infers a
    ToM-inspired *sample state* from modality evidence, agreement, conflict,
    and representation strength. It must not be described as a full learner
    mental-state model without additional longitudinal observations.
    """

    def __init__(self, hidden_size, state_dim=128, temperature=1.0, feedback_dim=2):
        super(CognitiveStateSpace, self).__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if feedback_dim < 0:
            raise ValueError("feedback_dim must be non-negative")
        # 3 modality vectors + 3 pairwise agreements + 1 conflict score
        # + 3 modality log-norms + previous state/weights/feedback.
        state_input_dim = hidden_size * 3 + 7 + state_dim + 3 + feedback_dim
        self.temperature = float(temperature)
        self.state_dim = int(state_dim)
        self.feedback_dim = int(feedback_dim)
        self.state_encoder = nn.Sequential(
            nn.Linear(state_input_dim, state_dim),
            nn.LayerNorm(state_dim),
            nn.GELU(),
            nn.Linear(state_dim, state_dim),
            nn.GELU(),
        )
        modality_input_dim = hidden_size + state_dim + 3
        modality_hidden_dim = max(16, hidden_size // 4)
        self.weight_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(modality_input_dim, modality_hidden_dim),
                    nn.GELU(),
                    nn.Linear(modality_hidden_dim, 1),
                )
                for _ in range(3)
            ]
        )

    @staticmethod
    def _pairwise_agreement(vectors):
        normalized = F.normalize(vectors, dim=-1)
        text, visual, acoustic = normalized.unbind(dim=1)
        text_visual = (text * visual).sum(dim=-1)
        text_acoustic = (text * acoustic).sum(dim=-1)
        visual_acoustic = (visual * acoustic).sum(dim=-1)
        return torch.stack(
            [text_visual, text_acoustic, visual_acoustic], dim=-1
        )

    def forward(
        self,
        text,
        visual,
        acoustic,
        previous_state=None,
        previous_weights=None,
        feedback=None,
    ):
        batch_size = text.size(0)
        device = text.device
        dtype = text.dtype
        if previous_state is None:
            previous_state = torch.zeros(
                batch_size, self.state_dim, device=device, dtype=dtype
            )
        if previous_weights is None:
            previous_weights = torch.full(
                (batch_size, 3), 1.0 / 3.0, device=device, dtype=dtype
            )
        if feedback is None:
            feedback = torch.zeros(
                batch_size, self.feedback_dim, device=device, dtype=dtype
            )
        if previous_state.shape != (batch_size, self.state_dim):
            raise ValueError(
                "previous_state must have shape ({}, {})".format(
                    batch_size, self.state_dim
                )
            )
        if previous_weights.shape != (batch_size, 3):
            raise ValueError(
                "previous_weights must have shape ({}, 3)".format(batch_size)
            )
        if feedback.shape != (batch_size, self.feedback_dim):
            raise ValueError(
                "feedback must have shape ({}, {})".format(
                    batch_size, self.feedback_dim
                )
            )
        vectors = torch.stack([text, visual, acoustic], dim=1)
        agreements = self._pairwise_agreement(vectors)
        mean_agreement = torch.stack(
            [
                (agreements[:, 0] + agreements[:, 1]) / 2.0,
                (agreements[:, 0] + agreements[:, 2]) / 2.0,
                (agreements[:, 1] + agreements[:, 2]) / 2.0,
            ],
            dim=-1,
        )
        conflict = 1.0 - agreements.mean(dim=-1, keepdim=True)
        log_norms = torch.log1p(torch.linalg.vector_norm(vectors, dim=-1))
        modality_features = torch.stack(
            [log_norms, mean_agreement, conflict.expand_as(log_norms)],
            dim=-1,
        )
        state_input = torch.cat(
            [
                vectors.reshape(vectors.size(0), -1),
                agreements,
                conflict,
                log_norms,
                previous_state,
                previous_weights,
                feedback,
            ],
            dim=-1,
        )
        state = self.state_encoder(state_input)

        scores = []
        for index, head in enumerate(self.weight_heads):
            head_input = torch.cat(
                [vectors[:, index], state, modality_features[:, index]],
                dim=-1,
            )
            scores.append(head(head_input))
        scores = torch.cat(scores, dim=-1)
        weights = F.softmax(scores / self.temperature, dim=-1)
        entropy = -(weights.clamp_min(1e-8) * weights.clamp_min(1e-8).log()).sum(dim=-1)
        return {
            "state": state,
            "weights": weights,
            "scores": scores,
            "agreement": agreements,
            "mean_agreement": mean_agreement,
            "modality_strength": log_norms,
            "conflict": conflict.squeeze(-1),
            "entropy": entropy,
        }
