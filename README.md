# InfoMind: Beyond Text-Dominated Fusion: Task-Oriented Multimodal Representation Learning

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

