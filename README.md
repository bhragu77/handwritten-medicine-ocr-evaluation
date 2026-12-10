# Handwritten Medicine OCR Evaluation

A handwritten medicine-name OCR inference pipeline using Microsoft TrOCR, a development lexicon, and candidate scoring.

## Project structure

```text
.
├── source/
│   ├── common.py
│   ├── pipeline.py
│   ├── predict.py
│   ├── gate.json
│   └── requirements.txt
├── preds.csv
├── README.md
└── .gitignore
```

## Approach

1. Load a fine-tuned TrOCR checkpoint.
2. Generate raw OCR predictions.
3. Normalize predictions and retrieve lexicon candidates using RapidFuzz normalized Levenshtein similarity.
4. Score candidates using model token log probabilities.
5. Apply confidence-margin and score-floor thresholds.
6. Write predictions to CSV.

## Requirements

Python 3 and the dependencies listed in `source/requirements.txt`.

Create and activate a virtual environment, then install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r source/requirements.txt
```

Only Transformers and RapidFuzz are currently version-pinned. Other dependencies are not locked to exact versions.

## Required external assets

The repository does not include the trained checkpoint, image dataset, or development lexicon.

Inference requires:
- A compatible fine-tuned TrOCR checkpoint.
- A text or CSV development lexicon.
- A directory containing JPG, JPEG, or PNG images.

Use these assets only where their licenses and assessment rules permit.

## Run inference

From the repository root:

```bash
python source/predict.py \
  --images /path/to/images \
  --lexicon /path/to/lexicon.txt \
  --ckpt /path/to/trocr_checkpoint \
  --gate source/gate.json \
  --out preds.csv
```

The checkpoint can also be supplied through the `CKPT` environment variable.

## Gate configuration

`source/gate.json` contains the inference thresholds:

```json
{
  "margin": 6,
  "floor": -1
}
```

These values should not be assumed to generalize to other datasets or checkpoints without validation.

## Prediction output

`preds.csv` contains:
- `filename`: input image filename.
- `prediction`: predicted medicine name or `UNKNOWN`.

The supplied prediction file contains 486 data rows. Format validation does not establish recognition accuracy.

## Limitations

- Results depend on the checkpoint, lexicon, and gate configuration.
- The lexicon influences candidate selection.
- No training dataset or model checkpoint is distributed.
- Exact reproduction requires the same inference assets and a compatible software environment.

## License

No license is currently granted for reuse. Check the assessment terms and obtain necessary permissions before redistribution.
