# AI-Caries

Vision-language model for **caries (tooth-decay) lesion detection from intra-oral photographs** — fine-tuned Qwen2-VL outperforming GPT-4o and Gemini 2.5 Flash on the in-house clinical benchmark.

This repository accompanies an in-progress paper, joint with researchers at Splunk AI / Cisco and the National Clinical Research Center for Oral Diseases. It contains the data preparation, training, validation, and benchmarking code used to produce the headline results.

## Headline Result

A fine-tuned Qwen2-VL outperforms zero-shot GPT-4o and Gemini 2.5 Flash on caries detection across our held-out clinical validation set. See [`model_validation_teeth_only4.ipynb`](./model_validation_teeth_only4.ipynb) for the full evaluation harness and [`benchmark-batch0/`](./benchmark-batch0) / [`benchmark-batch1/`](./benchmark-batch1) for head-to-head runs.

## Repository Layout

| Path | What's in it |
|---|---|
| `raw data cleaning/` | Cleaning intra-oral photo + clinical-chart pairs into a usable training set |
| `image manipulation/` | Resize / augment pipelines for training data |
| `generate_final_training data/` | Notebooks that compose the final training corpus (teeth-only crops, symptom-only views, full validation set) |
| `Qwen2-VL/` | Fine-tuning scripts, training/validation data manifests, raw validation results |
| `benchmark-batch0/`, `benchmark-batch1/` | Comparative runs against base 7B model, GPT-4o, GPT-4o-mini, Gemini, plus model1/model2/model3 variants of our fine-tune |
| `benchmark-symptom1/` | Symptom-level (rather than tooth-level) evaluation |
| `model_validation_teeth_only4.ipynb` | Top-level validation notebook — main results live here |
| `demos/` | Standalone demo notebook + example chart-extraction images |
| `test_results/` | Per-run output captures |
| `reference_image/` | Reference images used for prompt grounding |

## Method (high level)

1. **Data curation.** Intra-oral photographs are paired with structured clinical charts and cleaned. Symptoms and per-tooth annotations are normalized.
2. **Image preparation.** Two views are produced per image — a *teeth-only* crop and a *symptom-focused* view — to give the model a consistent visual anchor.
3. **Fine-tuning.** Qwen2-VL is fine-tuned on the curated pairs using the scripts in `Qwen2-VL/scripts/`.
4. **Evaluation.** A reproducible validation harness scores the fine-tuned model alongside GPT-4o, GPT-4o-mini, and Gemini on the same held-out set and computes per-symptom and overall metrics.

## Getting Started

```bash
git clone https://github.com/qianli-hu/AI-caries.git
cd AI-caries
# Open model_validation_teeth_only4.ipynb to inspect the validation harness,
# or any of the benchmark-batch* notebooks for head-to-head comparisons.
```

Training data and clinical images are not included in this repository for patient-privacy reasons. Reach out if you are a research collaborator who needs access to the validation set.

## Authors

[Qianli Hu](https://github.com/qianli-hu) (PhD, math) and collaborators at Splunk AI / Cisco and the National Clinical Research Center for Oral Diseases.

## Citation

Manuscript in preparation. Citation details and arXiv link will be added on submission.
