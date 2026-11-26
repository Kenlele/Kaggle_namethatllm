# Name That LLM — Kaggle Competition Workspace

Authorship attribution across 18 frontier LLMs, evaluated by **Balanced Accuracy** (Code Competition, 9h offline runtime limit).

## Structure
- `data/raw/` — Kaggle competition data (gitignored)
- `src/` — Reusable CV splits, feature engineering, training, post-processing, and submission scripts
- `notebooks/` — Colab Pro training notebooks & Kaggle offline submission notebooks
- `outputs/` — OOF predictions, CV logs, and confusion matrices (gitignored)

## Rules Reminder
- **Never** push `data/` or `kaggle.json` to a public GitHub repo (prefer making the repo **Private**).
- Always validate using `GroupKFold` grouped by `prompt_id`.
