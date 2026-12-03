# COMIB-DiffFuseHead10

## Usage

1. datasets Link:https://github.com/LeMei/UniMSE

MOSI + MOSEI

Prepare the downloaded UniMSE feature bundles and TSV transcripts from the
workspace root:

```bash
python -m src.prepare_datasets
```

This creates the directly trainable files under `datasets/`:

```text
mosi_train.pkl   mosi_dev.pkl   mosi_test.pkl
mosei_train.pkl  mosei_dev.pkl  mosei_test.pkl
```

The conversion validates split sizes, labels, sample identities, modality
shapes, and raw text before writing `datasets/manifest.json`.

## Run

python -m src.train

## COMIB-DiffFuseHead10

COMIB keeps the DiffuFuse backbone, diffusion objectives, and original task
fusion head. The IB branch does not replace the original 1024-dimensional task
features: it produces sample-conditioned modality gates that control them.
During training, COMIB reads reparameterized shared VIB samples; during
validation and testing, it uses posterior means for deterministic routing.

Before consensus and evidence reasoning, the three shared latents pass through
one trainable shared residual map. The same map is reused for text, audio, and
visual latents, with a sparse learnable gate:

```text
alpha = sigmoid(alpha_logit)
z_common = LayerNorm(z + alpha * g_shared(z))
```

`alpha_logit` is initialized so `alpha=0.1`, while the final layer of
`g_shared` is zero-initialized. Therefore Head9 starts close to Head8/Head7,
but can learn how strongly the common-space transform should affect routing.
This provides a shared coordinate transform without imposing a pairwise
alignment loss or directly suppressing modality disagreement.

The optimized objective contains only the task regression, visual/acoustic
diffusion, shared KL, conditional-HSIC shared/private independence, and COMIB
evidence losses. Shared alignment is intentionally omitted to preserve
modality disagreement. Shared
tensor fusion uses `[1; g_t T]`, `[1; g_v V]`, and `[1; g_a A]`, preserving
unimodal and pairwise interactions when one modality is downweighted.

```bash
python -m src.train \
  --dataset mosi \
  --data_dir /root/autodl-tmp/ICLR/DiffuFuse-datasets \
  --cache_dir /root/autodl-tmp/ICLR/hf_models \
  --ib_loss_weight 1 \
  --ib_shared_kl_weight 0.001 \
  --ib_private_weight 0.1 \
  --ib_conditional_hsic_ridge 0.001 \
  --patience 20 \
  --comib_enabled true \
  --comib_state_dim 256 \
  --comib_residual_scale_init 0.1 \
  --comib_shared_projection_alpha_init 0.1 \
  --comib_unimodal_weight 0.1 \
  --output_dir /root/autodl-tmp/ICLR/COMIB-DiffFuseHead10-results \
  --run_name mosi_lsr_r010 \
  --save_predictions true \
  --save_checkpoints true \
  --save_source_snapshot true \
  --tom_enabled false
```

Each run name is immutable: training fails instead of overwriting a non-empty
run directory. The saved layout is:

```text
COMIB-DiffFuseHead10-results/mosi_lsr_r010/
  config.json
  environment.json
  status.json
  summary.json
  summary.csv
  source_snapshot/
  seed_6880/
    history.jsonl
    best.json
    test_predictions.npz
    best_model.pt
  seed_8593/
  ...
```

`history.jsonl` stores every epoch's training loss and validation metrics.
`best.json` and `test_predictions.npz` are updated atomically whenever that
seed obtains a better validation selection score. `summary.json` and
`summary.csv` contain all per-seed results plus sample mean and standard
deviation. `status.json` records running, completed, interrupted, or failed
state, so partial runs remain auditable.

Checkpoint saving is optional because five DeBERTa-large model states can
require roughly 4-6 GB. Predictions, metrics, configuration, and source
snapshots are small and enabled by default. Use a new `--run_name` for every
configuration.

Re-evaluate a saved checkpoint without retraining:

```bash
python -m src.evaluate_checkpoint \
  --checkpoint /root/autodl-tmp/ICLR/COMIB-DiffFuseHead10-results/mosi_lsr_r010/seed_6880/best_model.pt \
  --data_dir /root/autodl-tmp/ICLR/DiffuFuse-datasets \
  --cache_dir /root/autodl-tmp/ICLR/hf_models \
  --local_files_only true \
  --split test
```

The reasoning and prediction path is:

```text
Z_m = sample(q_m) during training, mean(q_m) during evaluation
alpha = sigmoid(alpha_logit)
Z'_m = LayerNorm(Z_m + alpha * g_shared(Z_m))
S = learned_consensus(Z'_text, Z'_audio, Z'_visual)
Z0 = state_initializer(S)
E_m = shared_evidence_encoder([Z'_m, P_m])
C = pairwise_difference(y_text, y_audio, y_visual)
Z = LayerNorm(Z0 + eta * conflict_conditioned_update(E, C))
w_m = softmax(weight_head([Z, E_m, C]))
fused = AugmentedTensorFusion([1; g_t T], [1; g_v V], [1; g_a A]) + PrivateFusion
y = original_1024d_regressor(fused)
```

The three auxiliary evidence predictions use a shared head and the same
sentiment target. This places text, audio, and visual evidence on a common
task scale before their pairwise conflicts are computed. Conflict values are
detached when used for routing so the final predictor cannot inflate or erase
disagreement to game the routing mechanism.

### Ordered Evaluation Protocol

Head10 decodes both predictions and continuous labels with one shared set of
six strictly increasing class boundaries `t1...t6`:

```text
pred < t1 -> -3,  t1 <= pred < t2 -> -2,  t2 <= pred < t3 -> -1,
t3 <= pred < t4 -> 0,   t4 <= pred < t5 -> 1,   t5 <= pred < t6 -> 2,
pred >= t6 -> 3
```

The default boundaries are `(-2.5, -1.5, -0.5, 0.5, 1.5, 2.5)` and can be
overridden with `--class7_thresholds T1 T2 T3 T4 T5 T6`. ACC2 and F1 use the
third boundary `t3` for both true and predicted binary labels. Checkpoint
selection uses `0.25 * ACC2_Non0 + 0.25 * F1_Non0 + 0.50 * ACC7`. This changes
only evaluation and model selection; the training loss remains unchanged.

`--comib_unimodal_weight` must be positive: without this supervision the
task-aligned evidence predictions would be random at initialization and their
derived conflicts would not be meaningful.

`--comib_shared_projection_alpha_init` controls the initial value of the
learnable residual gate `alpha`. The default `0.1` initializes
`alpha_logit=log(0.1/0.9)`. The gate is then learned by the training objective
and remains constrained to `(0, 1)` by the sigmoid. The legacy
`--comib_shared_projection_scale` flag is accepted as an alias.

The complete optimized objective is:

```text
L = L_task + lambda_diff * (L_diff_visual + L_diff_acoustic)
    + lambda_KL * L_shared_KL
    + lambda_private * L_conditional_HSIC
    + lambda_unimodal * L_unimodal_evidence
```

There is no query-diversity, conflict-reconstruction, or state-consistency
loss. The private term is a normalized conditional-HSIC penalty: a
ridge-regularized label-kernel residual maker removes dependence explainable
by the sentiment target, and the remaining nonlinear dependence between each
modality's shared and private posterior means is penalized. If labels are not
provided for an unlabeled forward pass, it falls back to ordinary normalized
HSIC.

`--ib_loss_weight` is currently a compatibility switch rather than a global
multiplier. It must be greater than zero because COMIB consumes the IB
shared/private latents. The actual IB coefficients are
`--ib_shared_kl_weight` and `--ib_private_weight`.

Early stopping monitors the validation selection score. When `--patience` is
omitted, it defaults to 20 epochs for MOSI and 10 epochs for MOSEI.

Do not enable `--tom_enabled` together with `--comib_enabled`; COMIB is a
separate reasoning branch rather than an additional ToM weighting layer.

## InfoMind IB ablation

The copied DiffuFuse path remains the baseline when `--ib_loss_weight 0`.
Enable the first Information Bottleneck factorization objective explicitly:

```bash
python -m src.train \
  --dataset mosi \
  --data_dir /path/to/DiffuFuse-datasets \
  --cache_dir /path/to/hf_models \
  --ib_loss_weight 0.01 \
  --ib_shared_kl_weight 0.001 \
  --ib_private_weight 0.1
```

The enabled objective is

```text
L = L_task + lambda_diff * L_diff
    + lambda_IB * L_shared_KL
    + lambda_priv * L_conditional_HSIC
```

`--ib_loss_weight` is retained as a compatibility switch: values greater than
zero enable the parallel IB branch, while the two active IB terms use their
individual weights `--ib_shared_kl_weight` and `--ib_private_weight`. In the
COMIB variant, sampled shared latents train the weight controller and posterior
means evaluate it; the main DiffuFuse task features remain on the original
1024-dimensional path. The private term is a conditional-independence
estimator rather than a pairwise alignment loss. Shared alignment is omitted
so modality disagreement remains available to COMIB's conflict-aware routing
objective. Head9's `g_shared` is a coordinate transform, not an agreement
penalty. `--ib_conditional_hsic_ridge` controls the numerical ridge used by
the label-kernel residual maker.

Keep `--ib_loss_weight 0` for a clean DiffuFuse baseline and use matched
seeds/data for ablations.

## ToM-inspired adaptive weighting

Enable sample-level cognitive-state inference with:

```bash
python -m src.train \
  --tom_enabled true \
  --tom_state_dim 128 \
  --tom_temperature 1.0
```

The module infers a latent state from modality representations, pairwise
agreement/conflict, and representation strength, then produces a softmax
weight for text, vision, and acoustics. These weights rescale both shared and
private fusion branches. MOSI/MOSEI do not include learner history,
confidence, or reaction-time observations, so this is ToM-inspired
sample-level adaptive reasoning, not a full learner mental-state model.

For a real sequential learner setting, call the model with:

```python
outputs = model(
    ...,
    tom_previous_state=state_{t_minus_1},
    tom_previous_weights=weights_{t_minus_1},
    tom_feedback=feedback_t,
    return_aux=True,
)
state_t = outputs["tom"]["state"]
weights_t = outputs["tom"]["weights"]
```

`tom_feedback` is an optional fixed-width tensor for learner performance
signals (for example, correctness and prediction error). It is not a
confidence input. The caller must keep samples ordered by learner/session and
reset the state at a session boundary; the current shuffled MOSI/MOSEI
training loader does not provide that history.

## Acknowledgement
- Thank [UniMSE](https://github.com/LeMei/UniMSE) for their contributions to the processing of datasets (e.g., [MOSI](http://multicomp.cs.cmu.edu/resources/cmu-mosi-dataset/), [MOSEI](http://multicomp.cs.cmu.edu/resources/cmu-mosei-dataset/), [IEMOCAP](https://sail.usc.edu/iemocap/) and [MELD](https://github.com/declare-lab/MELD)).
