# Predicting Human Preferences Between Chatbot Responses (SA-DeBERTa)

Code for the research paper *"Predicting Human Preferences Between Chatbot Responses Using a Style-Aware Transformer Model on Chatbot Arena Data"* (Huzeifa Asif, L1F26MSDS0010, MS Data Science, University of Central Punjab, Advanced HCI).

Given a user prompt and two chatbot responses from the Chatbot Arena, the models predict whether the user preferred response A, response B, or called a tie.

## Data
The data is the Kaggle **LMSYS – Chatbot Arena Human Preference Predictions** set (57,477 battles, 64 LLMs).
- Kaggle: https://www.kaggle.com/competitions/lmsys-chatbot-arena/data
- Hugging Face mirror (Apache-2.0): `lmarena-ai/arena-human-preference-55k`

Put `train.csv` at `data/raw/arena-human-preference-55k/train.csv`. The data is not committed.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
# DeBERTa-v3-base weights, downloaded once into models/deberta-v3-base
mkdir -p models/deberta-v3-base && cd models/deberta-v3-base
for f in config.json tokenizer_config.json spm.model pytorch_model.bin; do
  curl -L -O https://huggingface.co/microsoft/deberta-v3-base/resolve/main/$f; done
cd ../..
```

## Run end to end
```bash
cd src
python prepare.py                     # clean, dedupe, 16 style features, prompt-grouped 80/10/10 split
python baselines.py                   # majority, TF-IDF + LR, LightGBM (style) + SHAP
python train_deberta.py --mode style  # proposed SA-DeBERTa      (~95 min on a 6 GB RTX 1000 Ada)
python train_deberta.py --mode text   # text-only DeBERTa baseline
python make_figures.py                # results table + figures
python error_analysis.py              # accuracy by length gap, turns, code, refusals
```
`notebooks/results.ipynb` loads the saved results and reproduces every table and figure in the paper.

## Layout
| Path | Content |
|---|---|
| `src/common.py` | paths, JSON parsing, the 16 style features, swap helpers, metrics |
| `src/prepare.py` | preprocessing and splits; writes `results/data_stats.json` |
| `src/baselines.py` | baselines B0–B2 and SHAP |
| `src/train_deberta.py` | DeBERTa-v3 cross-encoder (text-only B3 or style-aware SA-DeBERTa) |
| `src/error_analysis.py` | test-set error analysis by subgroup |
| `src/make_figures.py` | `results/results_table.csv`, `reports/figures/*.png` |
| `results/` | metrics JSON per model, training histories, logs |
| `reports/figures/` | confusion matrix, training curves, SHAP importance |

All models use A/B swap augmentation in training and average both response orders at test time. The random seed is 42.
