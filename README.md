# RxGuard AI

### Risk-Aware Handwritten Medicine Recognition Using Hybrid Reinforcement Learning and Ensemble Reranking

[![Python](https://img.shields.io/badge/Python-3.x-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformers-TrOCR-yellow)](https://huggingface.co/microsoft/trocr-large-handwritten)
[![Dashboard](https://img.shields.io/badge/Interactive-Dashboard-success)](https://bhragu77.github.io/handwritten-medicine-ocr-evaluation/)

**[Explore Interactive Dashboard](https://bhragu77.github.io/handwritten-medicine-ocr-evaluation/)**

## Overview

RxGuard AI investigates handwritten medicine recognition where an incorrect but plausible medicine substitution carries a higher assigned cost than an uncertain transcription.

The system combines fine-tuned TrOCR, parameter-efficient reinforcement learning, dictionary retrieval, ensemble reranking and selective prediction.

Two operating modes allow users to explore the trade-off between recognition accuracy and critical substitution risk.

## Key Results

Evaluated on 450 held-out internal report images.

| Metric | Maximum Accuracy | Risk-Constrained |
|---|---:|---:|
| Overall exact accuracy | **88.00%** | 55.78% |
| Seen accuracy | 91.56% | 68.89% |
| Unseen accuracy | 84.44% | 42.67% |
| Critical error rate | 9.33% | **0.67%** |
| Medicine precision | 89.66% | **98.66%** |
| Answered accuracy | 88.00% | **95.08%** |
| Coverage | 100.00% | 58.67% |

Risk-constrained mode reduced critical substitutions from 17 to 3 compared with the raw supervised baseline, an 82.35% relative reduction, while referring 186 images for review.

All 158 distinct unseen report names were available in the development dictionary. Results measure dictionary-assisted recognition of names excluded from supervised training.

## Problem Statement

Handwritten medicine recognition presents several challenges:

- Variations in handwriting.
- Visually similar medicine names.
- Sparse examples of uncommon medicines.
- Incorrect dictionary substitutions.
- Overconfident predictions.
- Generalization to unfamiliar names.

RxGuard evaluates these problems through a combination of recognition, retrieval and decision-level experiments.

## System Architecture

```mermaid
flowchart TD
    A[Handwritten Word Image] --> B[Image Processing]
    B --> C[Supervised TrOCR]
    B --> D[Hybrid RL LoRA TrOCR]
    C --> E[Candidate Retrieval]
    D --> F[Candidate Retrieval]
    E --> G[Combined Candidate Pool]
    F --> G
    G --> H[Image Likelihood Rescoring]
    G --> I[Levenshtein Similarity]
    H --> J[Weighted Ensemble]
    I --> J
    J --> K{Operating Mode}
    K --> L[Maximum Accuracy]
    K --> M[Risk-Constrained Gate]
    M --> N[Suggested Transcription]
    M --> O[Manual Review]
```

## Dataset Design

| Partition | Images |
|---|---:|
| Training | 3,545 |
| Seen calibration | 225 |
| Unseen calibration | 225 |
| Seen report | 225 |
| Unseen report | 225 |
| Total | 4,445 |

Unseen names were excluded from supervised training using normalized name groups.

The dataset preparation pipeline includes:

- Label normalization.
- Image difference hashing.
- Name-disjoint unseen partitions.
- Separate calibration and report partitions.
- Development vocabulary construction.

## Experimental Methodology

### 1. Supervised Fine-Tuning

The recognition model uses Microsoft TrOCR-large-handwritten.

Training incorporates:

- Vision encoder-decoder architecture.
- Teacher forcing.
- Cross-entropy loss.
- Random affine augmentation.
- AdamW optimization.
- Gradient clipping.
- Risk-weighted checkpoint selection.

Checkpoint selection objective:

```text
Score = Unseen Accuracy - 2 × Unseen Critical Error Rate
```

| Epoch | Loss | Unseen Accuracy | Unseen Critical | Score |
|---|---:|---:|---:|---:|
| Before | — | 30.2% | 4.0% | 22.2 |
| 1 | 1.104 | 48.0% | 10.7% | 26.7 |
| 2 | 0.400 | 47.1% | 13.3% | 20.4 |
| 3 | 0.237 | 47.1% | 14.2% | 18.7 |

Epoch one was selected using calibration performance.

### 2. Reinforcement Learning

The experimental RL implementation uses REINFORCE with a leave-one-out baseline and LoRA adapters.

| Parameter | Configuration |
|---|---|
| LoRA rank | 8 |
| LoRA alpha | 16 |
| LoRA modules | 48 |
| Trainable parameters | 786,432 |
| Samples per image | 4 |
| Learning rate | 0.00001 |
| Maximum generated tokens | 24 |

Pure reinforcement learning produced 1,070 informative updates across 3,545 training images.

### 3. Hybrid Supervised and Reinforcement Learning

The hybrid objective combines supervised learning with sequence-level policy gradients.

```text
Total Loss = Cross-Entropy Loss + 0.1 × Policy Gradient Loss
```

| Reward category | Reward |
|---|---:|
| Correct transcription | +1.0 |
| Unknown | -0.4 |
| Other incorrect spelling | -1.0 to -0.5 |
| Critical medicine substitution | -3.0 |

Character similarity provides additional feedback for ordinary spelling errors.

| Training statistic | Result |
|---|---:|
| Training images | 3,545 |
| Optimizer updates | 3,545 |
| RL informative updates | 1,252 |
| Supervised-only updates | 2,293 |
| Training duration | 13.03 minutes |
| Peak allocated GPU memory | 2.74 GB |
| Accelerator | NVIDIA H200 MIG |

### 4. Ensemble Reranking

Each model retrieves up to 15 candidate names using normalized Levenshtein similarity.

The combined candidate pool is ranked using:

- Supervised sequence log likelihood.
- Hybrid sequence log likelihood.
- Character-length normalization.
- Spelling similarity.
- Candidate separation.

A total of 33,000 configurations were evaluated on calibration predictions before freezing the final operating modes.

### 5. Selective Prediction

The risk-constrained configuration requires:

- Minimum candidate lead of 3.
- Minimum weighted spelling similarity of 0.75.
- Equal weighting of the supervised and hybrid readers.

Predictions that do not satisfy both thresholds are referred for manual review.

## Independent Internal Evaluation

| Method | Seen Accuracy | Unseen Accuracy | Overall Accuracy | Critical Rate |
|---|---:|---:|---:|---:|
| Supervised TrOCR | 80.44% | 49.33% | 64.89% | 3.78% |
| Hybrid RL TrOCR | 80.44% | 49.78% | 65.11% | 4.00% |
| Nearest Dictionary | 91.11% | 84.00% | 87.56% | 9.56% |
| Risk-Constrained Ensemble | 68.89% | 42.67% | 55.78% | 0.67% |
| Maximum-Accuracy Ensemble | 91.56% | 84.44% | 88.00% | 9.33% |

### Key Findings

- Full-coverage ensemble recognition achieved 396 correct predictions out of 450 images.
- Risk-constrained recognition returned 264 answers, of which 251 were correct.
- Risk-constrained recognition produced three critical substitutions.
- Raw hybrid RL achieved limited improvement over supervised learning.
- The maximum-accuracy ensemble produced two additional correct predictions over nearest dictionary matching.
- A supervised-only LoRA control is required to isolate the contribution of reinforcement learning.

## Evaluation Metrics

| Metric | Definition |
|---|---|
| Exact accuracy | Correct normalized predictions divided by all images |
| Critical rate | Wrong listed medicine predictions divided by all images |
| Coverage | Returned answers divided by all images |
| Answered accuracy | Correct predictions divided by returned answers |
| Medicine precision | Correct listed medicines divided by all listed medicine outputs |

## Repository Structure

```text
docs/
    index.html
source/
    common.py
    split.py
    train_trocr2.py
    rl_env.py
    rl_train_full.py
    hybrid_train.py
    hybrid_adapter.py
    score.py
    score_hybrid.py
    optimize_ensemble.py
    final_report.py
    pipeline.py
    predict.py
    rxguard/
        serve.py
        public/
            index.html
results/
    final_metrics.json
    frozen_config.json
    ensemble_search.json
    report_metrics.csv
```

## Installation

```bash
git clone https://github.com/bhragu77/handwritten-medicine-ocr-evaluation.git

cd handwritten-medicine-ocr-evaluation

python -m pip install -r source/requirements.txt
```

Install a compatible PyTorch build for your accelerator.

## Interactive Dashboard

The public dashboard provides:

- Plain English explanations.
- Technical experiment details.
- Recorded calibration examples.
- Interactive confidence thresholds.
- Model comparison tables.
- Evaluation results and CSV export.

[Launch Dashboard](https://bhragu77.github.io/handwritten-medicine-ocr-evaluation/)

## Live Inference

Live inference requires the trained supervised checkpoint, hybrid adapter, frozen configuration and development dictionary.

Expected asset locations relative to source/:

```text
ckpt/trocr_v2/
ckpt/trocr_hybrid_v1/adapter.pt
lexicon_dev.txt
final_submission_v1/frozen_config.json
```

Copy the supplied frozen configuration into the expected directory after placing the authorized model assets.

```bash
mkdir -p source/final_submission_v1

cp results/frozen_config.json source/final_submission_v1/

python source/rxguard/serve.py --port 7861
```

Open http://127.0.0.1:7861 locally.

The live application supports image upload, supervised and hybrid predictions, candidate ranking and confidence-based review.

The public GitHub Pages dashboard uses recorded results and does not host GPU inference.

## Evaluation Artifacts

- [Final evaluation metrics](results/final_metrics.json)
- [Frozen ensemble configuration](results/frozen_config.json)
- [Ensemble search results](results/ensemble_search.json)
- [Download benchmark metrics](results/report_metrics.csv)

## Limitations

- The development dictionary includes held-out spellings.
- Open-vocabulary performance requires separate evaluation.
- The report contains only 225 images per evaluation slice.
- The critical-error definition is a dictionary-based proxy.
- Confidence scores are not calibrated probabilities.
- The experiments do not establish clinical reliability.
- Dataset and model distribution are subject to applicable permissions.

## Future Work

- Learned candidate reranking.
- Independent external validation.
- Writer-disjoint evaluation.
- Probability calibration.
- Supervised-only LoRA ablation.
- Improved recognition of unfamiliar spellings.
- Efficient shared-encoder inference.

## Research Disclaimer

This project is an experimental handwriting recognition system. It must not be used independently to prescribe, dispense or select medication.

## Author

**Bhragu Gour**

[GitHub Profile](https://github.com/bhragu77)

## License

No additional redistribution or reuse rights are granted by this repository. Respect the original dataset and model licensing terms.
