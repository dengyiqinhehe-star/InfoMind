from __future__ import absolute_import, division, print_function

import torch
import torch.nn as nn

from dfmodules.backbone import load_backbone
from dfmodules.comib import COMIBReasoner
from dfmodules.ib import InformationBottleneckFactorizer
from dfmodules.layers import TextConditionedDiffusionGenerator
from dfmodules.tom import CognitiveStateSpace


class DiffFuseRegression(nn.Module):
    """DiffFuse regression with optional COMIB-guided modality weighting."""

    def __init__(
        self,
        visual_dim=64,
        acoustic_dim=64,
        av_lstm_hidden_size=256,
        av_lstm_num_layers=1,
        cam_num_heads=8,
        diffusion_steps=50,
        diffusion_beta_start=1e-4,
        diffusion_beta_end=0.02,
        diffusion_eval_step=None,
        shared_tensor_fusion_dim=16,
        dropout_prob=0.1,
        cache_dir=None,
        local_files_only=False,
        backbone_path=None,
        ib_bottleneck_dim=128,
        ib_enabled=False,
        conditional_hsic_ridge=1e-3,
        tom_state_dim=128,
        tom_temperature=1.0,
        tom_feedback_dim=2,
        tom_enabled=False,
        comib_enabled=False,
        comib_state_dim=256,
        comib_residual_scale_init=0.1,
        comib_shared_projection_alpha_init=0.1,
    ):
        super(DiffFuseRegression, self).__init__()
        if comib_enabled and not ib_enabled:
            raise ValueError("COMIB requires the IB factorizer. Set --ib_loss_weight > 0 when --comib_enabled true.")
        if comib_enabled and tom_enabled:
            raise ValueError("COMIB replaces ToM weighting in this branch. Use either --comib_enabled or --tom_enabled, not both.")
        self.encoder = load_backbone(
            backbone_path=backbone_path,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        hidden_size = self.encoder.config.hidden_size
        if hidden_size % cam_num_heads != 0:
            raise ValueError("encoder hidden_size {} must be divisible by cam_num_heads {}.".format(hidden_size, cam_num_heads))
        lstm_dropout = dropout_prob if av_lstm_num_layers > 1 else 0.0
        self.visual_lstm = nn.LSTM(
            input_size=visual_dim,
            hidden_size=av_lstm_hidden_size,
            num_layers=av_lstm_num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        self.acoustic_lstm = nn.LSTM(
            input_size=acoustic_dim,
            hidden_size=av_lstm_hidden_size,
            num_layers=av_lstm_num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        self.visual_projection = nn.Linear(av_lstm_hidden_size, hidden_size)
        self.acoustic_projection = nn.Linear(av_lstm_hidden_size, hidden_size)
        self.visual_diffusion = TextConditionedDiffusionGenerator(
            hidden_size=hidden_size,
            num_heads=cam_num_heads,
            diffusion_steps=diffusion_steps,
            beta_start=diffusion_beta_start,
            beta_end=diffusion_beta_end,
            dropout_prob=dropout_prob,
            eval_step=diffusion_eval_step,
        )
        self.acoustic_diffusion = TextConditionedDiffusionGenerator(
            hidden_size=hidden_size,
            num_heads=cam_num_heads,
            diffusion_steps=diffusion_steps,
            beta_start=diffusion_beta_start,
            beta_end=diffusion_beta_end,
            dropout_prob=dropout_prob,
            eval_step=diffusion_eval_step,
        )
        self.shared_text_projection = nn.Linear(hidden_size, shared_tensor_fusion_dim)
        self.shared_visual_projection = nn.Linear(hidden_size, shared_tensor_fusion_dim)
        self.shared_acoustic_projection = nn.Linear(hidden_size, shared_tensor_fusion_dim)
        self.shared_tensor_input_dim = shared_tensor_fusion_dim + 1
        self.shared_tensor_mlp = nn.Sequential(
            nn.LayerNorm(self.shared_tensor_input_dim ** 3),
            nn.Linear(self.shared_tensor_input_dim ** 3, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_size, hidden_size),
        )
        self.private_text_visual_attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=cam_num_heads,
            dropout=dropout_prob,
            batch_first=True,
        )
        self.private_text_acoustic_attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=cam_num_heads,
            dropout=dropout_prob,
            batch_first=True,
        )
        self.ib_enabled = ib_enabled
        self.ib_factorizer = None
        if self.ib_enabled:
            self.ib_factorizer = InformationBottleneckFactorizer(
                hidden_size=hidden_size,
                bottleneck_dim=ib_bottleneck_dim,
                conditional_hsic_ridge=conditional_hsic_ridge,
            )
        self.comib_enabled = comib_enabled
        self.comib_reasoner = None
        if self.comib_enabled:
            self.comib_reasoner = COMIBReasoner(
                # COMIB reasons over the IB latents as an auxiliary controller;
                # it does not replace the hidden_size-wide task features.
                hidden_size=ib_bottleneck_dim,
                state_dim=comib_state_dim,
                dropout_prob=dropout_prob,
                residual_scale_init=comib_residual_scale_init,
                shared_projection_alpha_init=comib_shared_projection_alpha_init,
            )
        self.tom_enabled = tom_enabled
        self.tom_state_space = None
        if self.tom_enabled:
            self.tom_state_space = CognitiveStateSpace(
                hidden_size=hidden_size,
                state_dim=tom_state_dim,
                temperature=tom_temperature,
                feedback_dim=tom_feedback_dim,
            )
        self.regressor = nn.Sequential(
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_size, 1),
        )

    @staticmethod
    def _encode_lstm_sequence(lstm, sequence, sequence_lengths=None):
        if sequence_lengths is None:
            outputs, _ = lstm(sequence)
            return outputs

        max_length = sequence.size(1)
        lengths = sequence_lengths.clamp(min=1, max=max_length).detach().cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            sequence,
            lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        packed_outputs, _ = lstm(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(
            packed_outputs,
            batch_first=True,
            total_length=max_length,
        )
        return outputs

    @staticmethod
    def _masked_mean_pool(sequence, mask):
        mask = mask.to(sequence.dtype).unsqueeze(-1)
        summed = (sequence * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1.0)
        return summed / denom

    @staticmethod
    def _cross_modal_mean_pool(attention, modality_tokens, text_tokens, text_token_mask):
        fused_tokens, _ = attention(
            query=modality_tokens,
            key=text_tokens,
            value=modality_tokens,
            key_padding_mask=~text_token_mask,
            need_weights=False,
        )
        return DiffFuseRegression._masked_mean_pool(fused_tokens, text_token_mask)

    @staticmethod
    def _augment_tensor_factor(vector, gate=None):
        if gate is None:
            gate = vector.new_ones((vector.size(0), 1))
        elif gate.shape != (vector.size(0), 1):
            raise ValueError("Tensor-fusion gates must have shape [batch, 1].")
        constant = vector.new_ones((vector.size(0), 1))
        return torch.cat([constant, gate * vector], dim=-1)

    def _shared_tensor_fusion(
        self,
        text_vector,
        visual_vector,
        acoustic_vector,
        text_gate=None,
        visual_gate=None,
        acoustic_gate=None,
    ):
        text_vector = self.shared_text_projection(text_vector)
        visual_vector = self.shared_visual_projection(visual_vector)
        acoustic_vector = self.shared_acoustic_projection(acoustic_vector)
        # Augmenting every factor with one preserves unimodal and pairwise
        # interactions when a conflicting modality receives a small gate.
        text_vector = self._augment_tensor_factor(text_vector, text_gate)
        visual_vector = self._augment_tensor_factor(visual_vector, visual_gate)
        acoustic_vector = self._augment_tensor_factor(acoustic_vector, acoustic_gate)
        tensor_product = torch.einsum("bi,bj,bk->bijk", text_vector, visual_vector, acoustic_vector)
        return self.shared_tensor_mlp(tensor_product.reshape(tensor_product.size(0), -1))

    @staticmethod
    def _orthogonal_component(local_vector, global_vector, eps=1e-8):
        dot_product = (local_vector * global_vector).sum(dim=-1, keepdim=True)
        global_norm_sq = (global_vector * global_vector).sum(dim=-1, keepdim=True).clamp(min=eps)
        projection = dot_product / global_norm_sq * global_vector
        return local_vector - projection

    def forward(
        self,
        input_ids,
        attention_mask=None,
        visual=None,
        acoustic=None,
        sequence_lengths=None,
        labels=None,
        tom_previous_state=None,
        tom_previous_weights=None,
        tom_feedback=None,
        return_aux=False,
    ):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        cls_token = outputs.last_hidden_state[:, 0, :]
        text_tokens = outputs.last_hidden_state[:, 1:, :]
        if attention_mask is None:
            text_token_mask = torch.ones(text_tokens.size()[:2], dtype=torch.bool, device=text_tokens.device)
        else:
            text_token_mask = attention_mask[:, 1:].bool()

        visual_tokens = self._encode_lstm_sequence(self.visual_lstm, visual, sequence_lengths)
        acoustic_tokens = self._encode_lstm_sequence(self.acoustic_lstm, acoustic, sequence_lengths)
        visual_tokens = self.visual_projection(visual_tokens)
        acoustic_tokens = self.acoustic_projection(acoustic_tokens)

        visual_shared_tokens, visual_diffusion_loss = self.visual_diffusion(
            clean_tokens=visual_tokens,
            text_tokens=text_tokens,
            text_token_mask=text_token_mask,
        )
        acoustic_shared_tokens, acoustic_diffusion_loss = self.acoustic_diffusion(
            clean_tokens=acoustic_tokens,
            text_tokens=text_tokens,
            text_token_mask=text_token_mask,
        )
        visual_private_tokens = visual_tokens - visual_shared_tokens
        acoustic_private_tokens = acoustic_tokens - acoustic_shared_tokens

        text_pooled = self._masked_mean_pool(text_tokens, text_token_mask)
        raw_shared_visual_pooled = self._masked_mean_pool(visual_shared_tokens, text_token_mask)
        raw_shared_acoustic_pooled = self._masked_mean_pool(acoustic_shared_tokens, text_token_mask)
        raw_private_visual_pooled = self._cross_modal_mean_pool(
            self.private_text_visual_attention,
            visual_private_tokens,
            text_tokens,
            text_token_mask,
        )
        raw_private_acoustic_pooled = self._cross_modal_mean_pool(
            self.private_text_acoustic_attention,
            acoustic_private_tokens,
            text_tokens,
            text_token_mask,
        )

        # These are the untouched DiffuFuse-width features used by the task
        # fusion head. IB is computed in a parallel branch below.
        shared_visual_pooled = raw_shared_visual_pooled
        shared_acoustic_pooled = raw_shared_acoustic_pooled
        private_text_pooled = self._orthogonal_component(text_pooled, cls_token)
        private_visual_pooled = raw_private_visual_pooled
        private_acoustic_pooled = raw_private_acoustic_pooled

        ib_outputs = None
        if self.ib_enabled:
            ib_outputs = self.ib_factorizer(
                text_vector=text_pooled,
                visual_shared_vector=raw_shared_visual_pooled,
                acoustic_shared_vector=raw_shared_acoustic_pooled,
                text_private_vector=private_text_pooled,
                visual_private_vector=raw_private_visual_pooled,
                acoustic_private_vector=raw_private_acoustic_pooled,
                labels=labels,
            )

        comib_outputs = None
        if self.comib_enabled:
            if self.training:
                text_shared = ib_outputs["text_shared"]
                acoustic_shared = ib_outputs["acoustic_shared"]
                visual_shared = ib_outputs["visual_shared"]
            else:
                text_shared = ib_outputs["text_shared_mu"]
                acoustic_shared = ib_outputs["acoustic_shared_mu"]
                visual_shared = ib_outputs["visual_shared_mu"]
            comib_outputs = self.comib_reasoner(
                # Train the controller under sampled VIB latents, then use
                # posterior means for deterministic validation and testing.
                text_shared=text_shared,
                acoustic_shared=acoustic_shared,
                visual_shared=visual_shared,
                text_private=ib_outputs["text_private"],
                acoustic_private=ib_outputs["acoustic_private"],
                visual_private=ib_outputs["visual_private"],
            )
            # COMIB supplies sample-level reliability weights only. The task
            # path below uses the untouched DiffuFuse-width features.
            modality_scales = 3.0 * comib_outputs["modality_weights"]
            shared_pooled = self._shared_tensor_fusion(
                text_pooled,
                shared_visual_pooled,
                shared_acoustic_pooled,
                text_gate=modality_scales[:, 0:1],
                visual_gate=modality_scales[:, 2:3],
                acoustic_gate=modality_scales[:, 1:2],
            )
            private_pooled = (
                private_visual_pooled * modality_scales[:, 2:3]
                + private_acoustic_pooled * modality_scales[:, 1:2]
            )
            global_pooled = cls_token * modality_scales[:, 0:1] + private_pooled

        tom_outputs = None
        if self.tom_enabled:
            tom_outputs = self.tom_state_space(
                text=text_pooled,
                visual=shared_visual_pooled,
                acoustic=shared_acoustic_pooled,
                previous_state=tom_previous_state,
                previous_weights=tom_previous_weights,
                feedback=tom_feedback,
            )
            # Rescale by 3 so the weighted sum keeps a comparable magnitude
            # to the unweighted three-branch baseline.
            modality_scales = 3.0 * tom_outputs["weights"]
            shared_pooled = self._shared_tensor_fusion(
                text_pooled,
                shared_visual_pooled,
                shared_acoustic_pooled,
                text_gate=modality_scales[:, 0:1],
                visual_gate=modality_scales[:, 1:2],
                acoustic_gate=modality_scales[:, 2:3],
            )
            private_pooled = (
                private_visual_pooled * modality_scales[:, 1:2]
                + private_acoustic_pooled * modality_scales[:, 2:3]
            )
            global_pooled = cls_token * modality_scales[:, 0:1] + private_pooled
        elif not self.comib_enabled:
            shared_pooled = self._shared_tensor_fusion(
                text_pooled,
                shared_visual_pooled,
                shared_acoustic_pooled,
            )
            private_pooled = private_visual_pooled + private_acoustic_pooled
            global_pooled = cls_token + private_pooled
        shared_orthogonal_pooled = self._orthogonal_component(shared_pooled, global_pooled)
        fused = global_pooled + shared_orthogonal_pooled
        logits = self.regressor(fused).squeeze(-1)
        if return_aux:
            result = {
                "logits": logits,
                "visual_diffusion_loss": visual_diffusion_loss,
                "acoustic_diffusion_loss": acoustic_diffusion_loss,
                "visual_shared_tokens": visual_shared_tokens,
                "acoustic_shared_tokens": acoustic_shared_tokens,
                "visual_private_tokens": visual_private_tokens,
                "acoustic_private_tokens": acoustic_private_tokens,
                "shared_pooled": shared_pooled,
                "private_pooled": private_pooled,
                "shared_orthogonal_pooled": shared_orthogonal_pooled,
            }
            if ib_outputs is not None:
                result["ib"] = ib_outputs
            if comib_outputs is not None:
                result["comib"] = comib_outputs
            if tom_outputs is not None:
                result["tom"] = tom_outputs
            return result
        return logits
