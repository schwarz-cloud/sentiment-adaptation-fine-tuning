# Task-Specific Adaptation of Pretrained Language Models: Fine-Tuning and Performance Analysis on English Sentiment Classification

A modular, strictly reproducible Python research codebase evaluating how task-specific adaptation affects classification performance, computational cost, and error behavior on binary English sentiment analysis (**IMDb Movie Reviews**, `stanfordnlp/imdb`).

---

## Experimental Design

All three experimental conditions share identical data preprocessing, WordPiece truncation (`max_length=512`), random seeds (`seed=42`), and evaluation on the **untouched 25,000-review IMDb test set**:

| Experiment | Model Backbone | Adaptation Strategy | Trainable Parameters |
| :--- | :--- | :--- | :--- |
| **Experiment 1 (Baseline)** | `distilbert-base-uncased` | Frozen encoder (`eval()`, `requires_grad=False`) + attention-mask-weighted mean pooling + Scikit-learn `LogisticRegression(max_iter=1000, random_state=42)` | Linear probe only (`769`) |
| **Experiment 2 (Distilled FT)** | `distilbert-base-uncased` | End-to-end supervised fine-tuning (`AdamW`, `lr=2e-5`, `weight_decay=0.01`, `warmup_ratio=0.1`, dynamic batch padding) | ~66.96M (100%) |
| **Experiment 3 (Full FT)** | `bert-base-uncased` | End-to-end supervised fine-tuning (`AdamW`, `lr=2e-5`, `weight_decay=0.01`, `warmup_ratio=0.1`, dynamic batch padding) | ~109.48M (100%) |
| **Experiment 4 (Decoder LLM + LoRA)** | `Qwen/Qwen2.5-1.5B` | Parameter-efficient LoRA (`r=16`, `alpha=32`, `dropout=0.05` on `q/k/v/o_proj`, `lr=1e-4`, `bs=8`, `grad_accum=2`) via standalone `run_qwen_experiment.py` | ~4.36M (~0.28%) |

### Methodological Safeguards
- **Single-GPU Hardware Pinning**: `CUDA_VISIBLE_DEVICES="0"` and `HF_HUB_DISABLE_XET="1"` are pinned before importing PyTorch or Hugging Face `transformers`, preventing multi-GPU `DataParallel` splits on Kaggle `GPU T4 x2` instances from distorting wall-clock timing, per-device batch sizes, or peak VRAM telemetry.
- **Zero Test Leakage**: The original 25,000-example IMDb `train` split is partitioned via a stratified 80/20 split (`random_state=42`) into **20,000 training** and **5,000 validation** reviews. Model selection (`load_best_model_at_end=True` on validation `f1`) uses only the validation split; the **25,000 test reviews** are evaluated once in Phase 5.
- **Clean Text Normalization**: Residual HTML markup (such as `<br />`) is stripped cleanly without altering punctuation or casing so pretrained uncased tokenizers operate on natural sentence boundaries.

---

## Repository Structure

```text
.
├── requirements.txt             # Pinned minimum package dependencies
├── .gitignore                   # Excludes outputs/, checkpoints, caches, and .venv/
├── README.md                    # Usage instructions for local, GitHub, and Kaggle workflows
├── run_experiments.py           # CLI entry point orchestrating Experiments 1–3 (Phases 1–5)
├── run_qwen_experiment.py       # Standalone CLI runner for Experiment 4 (Qwen2.5-1.5B + LoRA)
└── src/
    ├── __init__.py              # Early environment variable pinning
    ├── config.py                # ExperimentConfig dataclass, seeding, environment.json logger
    ├── data_pipeline.py         # IMDb loading, HTML stripping, 80/20 split, dataset_stats.json
    ├── baseline_experiment.py   # Exp 1: Frozen DistilBERT mean-pooling + LogisticRegression
    ├── finetune_trainer.py      # Exp 2 & 3: ResourceMonitor + Trainer supervised fine-tuning
    └── evaluation.py            # Metric tables, 300-DPI plots, and error_analysis.csv export
```

---

## 1. Local Setup & Smoke-Test Verification

Use `--smoke_test` locally on CPU or GPU to verify all five pipeline phases (32 train / 16 val / 16 test stratified samples, 1 epoch, `fp16=False`) in under 60 seconds:

```bash
# Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run rapid end-to-end verification (Experiments 1–3)
python run_experiments.py --smoke_test --output_dir outputs_smoke

# Run rapid verification for standalone Experiment 4 (Qwen2.5-1.5B + LoRA)
python run_qwen_experiment.py --smoke_test --output_dir outputs_smoke_qwen
```

---

## 2. Pushing to GitHub

Once smoke-testing succeeds and temporary test outputs are removed:

```bash
git init
git add .
git commit -m "Initial commit: reproducible PLM adaptation study on IMDb sentiment"
git branch -M main
git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
git push -u origin main
```

---

## 3. Running Full Experiments in Kaggle Notebooks (`GPU T4 x2`)

1. Create a new **Kaggle Notebook** and set **Accelerator** to **GPU T4 x2** (and enable **Internet** in Notebook Settings).
2. Run the following cells in the notebook:

```python
# Cell 1: Clone repository and install dependencies
!git clone https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
%cd <YOUR_REPO>
!pip install -q -r requirements.txt
```

```python
# Cell 2A: Execute Experiments 1–3 (Baseline, DistilBERT FT, BERT-base FT)
!python run_experiments.py --output_dir /kaggle/working/outputs
```

```python
# Cell 2B (Standalone / Separate Session): Execute Experiment 4 ONLY (Qwen2.5-1.5B + LoRA)
!python run_qwen_experiment.py --output_dir /kaggle/working/outputs_qwen
```

```python
# Cell 3 (Optional): Archive tables, JSON logs, and 300-DPI figures for download
!zip -r /kaggle/working/paper_artifacts.zip \
    /kaggle/working/outputs/environment.json \
    /kaggle/working/outputs/dataset_stats.json \
    /kaggle/working/outputs/results.json \
    /kaggle/working/outputs/summary_metrics.csv \
    /kaggle/working/outputs/error_analysis.csv \
    /kaggle/working/outputs/plots/
```

---

## Generated Output Artifacts (`<output_dir>/`)

| Path | Description |
| :--- | :--- |
| `environment.json` | Python, PyTorch, Transformers, Datasets, Scikit-learn versions, GPU name, and VRAM capacity |
| `dataset_stats.json` | Exact class balance per split and WordPiece truncation percentage at `max_length=512` |
| `results.json` | Complete structured metrics, training logs, confusion matrices, and comparative deltas |
| `summary_metrics.csv` | Publication-ready comparison table across all three experiments |
| `error_analysis.csv` | Per-review predictions, softmax confidences, and diagnostic `error_category` labels (`correct_both`, `shared_error`, `bert_fixed_distilbert`, `bert_regression`, `high_confidence_error`) |
| `plots/classification_comparison.png` | 300-DPI grouped bar chart of Accuracy, Precision, Recall, and F1 |
| `plots/efficiency_tradeoff.png` | 300-DPI dual-panel figure of F1 vs. Inference Latency and Training Time / Peak VRAM |
| `plots/confusion_matrices.png` | 300-DPI side-by-side confusion matrices (raw counts + row-normalized %) |
| `models/<model_alias>/` | Best validation-F1 model checkpoints and tokenizers |
