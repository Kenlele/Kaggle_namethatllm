# Name That LLM — Session & Experiment Log

> **Purpose**: Persistent handoff document for seamless continuation across sessions. Always update this file at the end of each working session and push to GitHub.

---

## 1. Project & Competition Overview
- **Competition**: [Kaggle — Name That LLM](https://www.kaggle.com/competitions/name-that-llm/) (`slug: name-that-llm`)
- **Task**: Authorship attribution across **18 frontier LLMs** from short passages (40–250 words).
- **Metric**: **Balanced Accuracy Score** (average per-class recall across all 18 classes).
- **Prizes**: $50,000 total — **Top 10 each win $5,000 USD**.
- **Format**: Code Competition — offline Kaggle Notebook (`enable_internet: false`), runtime limit ≤ 9h (CPU or GPU), outputs `submission.parquet` (`id`, `model`).
- **Deadlines**:
  - Entry / Team Merger Deadline: **2027-01-06 23:59 UTC**
  - Final Submission Deadline: **2027-01-13 23:59 UTC**

### Workspace & Infrastructure
- **Local Path**: `/Users/yonglinlai/Desktop/kaggle/name-that-llm`
- **GitHub Repo (Private)**: `https://github.com/Kenlele/Kaggle_namethatllm` (`branch: main`, HTTPS remote)
- **Kaggle Account**: `kenlai119` (`~/.kaggle/kaggle.json` configured and verified)
- **Local Python (with numpy/pandas/sklearn/scipy/pyarrow)**: `/Library/Frameworks/Python.framework/Versions/3.11/bin/python3`
- **Available Compute**:
  - Local Mac: Apple Silicon (`arm64`), 16 GB RAM (EDA, classical ML, CV, ensembling, post-processing)
  - Kaggle Free GPU (30h/week): Direct push/run/pull via `kaggle kernels push/status/output`
  - Google Colab Pro GPU (A100/L4): Heavy fine-tuning (DeBERTa-v3-large, Qwen 7B/14B QLoRA) via `notebooks/01_colab_train.ipynb`

---

## 2. Critical EDA Findings & Engineering Rules
1. **Prompt × Model Matrix**:
   - `train.csv`: **2,699 rows**, **150 unique `prompt_id`s**, **18 models**.
   - **149 / 150 prompts have all 18 models exactly once** (only `p002` is missing `claude-fable-5`).
   - `test.csv`: Only `id, text` (no `prompt_id`). Hidden test set has ~4,000 passages on unseen prompts.
2. **Validation Rule (NEVER VIOLATE)**:
   - Always use the deterministic **5-fold `GroupKFold(by prompt_id)`** defined in `src/cv.py` (`seed=42`, saved to `outputs/folds.csv`).
   - Random KFold leaks prompt identity and gives severely inflated CV.
3. **Massive Typographic Fingerprints (DO NOT lower-case or NFKC-normalize!)**:
   - **Curly quotes (`’`, `“`, `”`)**: All 5 Claude models & both GLM models = `0.00` (never use curly quotes). All 5 GPT models = `0.89–1.27` per passage (`gpt-5.6-sol` has `0.00` straight quotes!).
   - **Em-dash (`—`, U+2014)**: All 4 Gemini models = `0.00` (almost never). Qwen = `0.05`. Claude & GLM = `0.97–1.62` per passage.
   - **Colons (`:`)**: Gemini = `0.17–0.23` vs GPT/Kimi/GLM = `0.84–0.99`.
   - **LaTeX (`$`, `\[`, `\(`)**: Almost exclusively `gpt-5.6-luna` (`0.11`) and `gpt-5.6-terra` (`0.08`).
   - **Transformer Tip**: Prepend `[META words=... em=... csq=... ssq=... col=... sem=... tex=...]` (`--add-typo-prefix`) so tokenizers cannot erase punctuation cues.
4. **Unsupervised Prompt Clustering + Hungarian Matching**:
   - On validation folds (without using `prompt_id`), pure TF-IDF cosine clustering reconstructed hidden prompt groups with **98.69% purity**!
   - Applying 1-to-1 Hungarian assignment per reconstructed cluster jumped Classical Blend CV from **0.3671 → 0.4490 (+0.0819)** (oracle upper bound: `0.4538`).
   - **IMPORTANT**: Must verify on Public LB (A/B test Sinkhorn vs Unsupervised Cluster Hungarian) whether hidden `test.csv` shares the exact 1-per-model-per-prompt structure before committing to hard Hungarian.
5. **Kaggle Runtime Gotchas Solved**:
   - Auto-detect data path via `next(Path("/kaggle/input").rglob("train.csv")).parent` (Kaggle 2026 mounts under `/kaggle/input/competitions/name-that-llm/` or `/kaggle/input/name-that-llm/`).
   - For ModernBERT on Kaggle T4/P100 GPUs: set `TORCH_COMPILE_DISABLE=1`, `cfg.reference_compile = False`, `attn_implementation="sdpa"`, `BATCH_SIZE=8, GRAD_ACCUM=2`.

---

## 3. Experiment & Leaderboard Tracker

| Exp ID | Model / Pipeline | 5-fold GroupKFold OOF (Raw) | + Global Sinkhorn | + Unsup Cluster Hungarian | Public LB | Notes / Status |
|---|---|---:|---:|---:|---:|---|
| `E01` | Stylometry-only LR (226 feats) | `0.3245` | — | — | — | Saved `outputs/oof_classical_styl.npy` |
| `E02` | Multi-view TF-IDF + Stylometry LR | `0.3645` | — | — | — | Saved `outputs/oof_classical_lr.npy` |
| `E03` | Multi-view TF-IDF + Stylometry CalSVC | `0.3578` | — | — | — | Saved `outputs/oof_classical_svc.npy` |
| `E04` | Classical Blend (`0.45 LR + 0.50 SVC + 0.05 Styl`) | `0.3671` | **`0.3752`** | **`0.4490`** | *Pending Submit* | Family Acc `0.5784`; Kernel v2 **COMPLETE** |
| `E05` | `ModernBERT-large` 5-fold (`typo_prefix`, 6 ep) | *Running on Kaggle GPU* | *TBD* | *TBD* | — | Kernel v2 **RUNNING** on Kaggle GPU |

### Key Error Patterns from `E04` (Biggest Targets for GPU Models)
- `gemini-3.7-flash` ↔ `gemini-3.8-flash` (42 / 44 confusions)
- `claude-fable-5` (recall `0.094`) → confused with `glm-5.3` (30)
- `gpt-5.6-sol` (`0.187`) & `gpt-5.6-terra` (`0.253`) → confused with `gpt-5.6-luna`
- `glm-5.3` (`0.213`) & `glm-5.3-flash` (`0.180`) ↔ each other & Claude

---

## 4. Session 1 Log (2026-11-26)
### Completed
- [x] Joined `name-that-llm` competition and verified Kaggle CLI (`kenlai119`).
- [x] Created project at `/Users/yonglinlai/Desktop/kaggle/name-that-llm` and pushed to private GitHub repo `Kenlele/Kaggle_namethatllm`.
- [x] Downloaded & unzipped competition data (`train.csv`, `test.csv`, `sample_submission.parquet`) into `data/raw/` (gitignored).
- [x] Ran full EDA (`src/eda.py`) — uncovered 18×150 prompt structure and zero-overlap typographic fingerprints.
- [x] Built deterministic 5-fold `GroupKFold(prompt_id)` (`src/cv.py`), 226-feature stylometry extractor (`src/features.py`), classical baseline (`src/baseline.py`), post-processing/clustering module (`src/postprocess.py`), nested OOF ensembler (`src/evaluate_ensemble.py`), and Colab Pro GPU trainer (`src/train_encoder_colab.py` + `notebooks/01_colab_train.ipynb`).
- [x] Pushed & completed **Phase 1 Offline Baseline Submission Kernel** on Kaggle:
  - URL: https://www.kaggle.com/code/kenlai119/name-that-llm-phase-1-baseline
  - Status as of `2026-11-26 23:53 +08:00`: **`COMPLETE`** (v2, fixed `/kaggle/input` auto-path).
- [x] Pushed & launched **ModernBERT-large 5-fold GPU Training Kernel** on Kaggle:
  - URL: https://www.kaggle.com/code/kenlai119/name-that-llm-modernbert-large-train
  - Status as of `2026-11-26 23:53 +08:00`: **`RUNNING`** (v2, GPU enabled, Internet enabled).

---

## 5. Immediate Next Steps for Session 2 (Resume Checklist)
1. **Submit `E04` Baseline on Kaggle UI & record Public LB**:
   - Open https://www.kaggle.com/code/kenlai119/name-that-llm-phase-1-baseline → click **Submit** → record LB score in Section 3.
2. **Check & Pull `E05` ModernBERT-large GPU Training Results**:
   ```bash
   kaggle kernels status kenlai119/name-that-llm-modernbert-large-train
   mkdir -p /Users/yonglinlai/Desktop/kaggle/name-that-llm/outputs/modernbert_large
   kaggle kernels output kenlai119/name-that-llm-modernbert-large-train -p /Users/yonglinlai/Desktop/kaggle/name-that-llm/outputs/modernbert_large
   ```
   - Inspect `outputs/modernbert_large/run_summary.json` and run:
     ```bash
     /Library/Frameworks/Python.framework/Versions/3.11/bin/python3 /Users/yonglinlai/Desktop/kaggle/name-that-llm/src/evaluate_ensemble.py
     ```
   - Build offline Kaggle submission kernel mounting `kernel_sources: ["kenlai119/name-that-llm-modernbert-large-train"]` (no upload needed!).
3. **A/B Test Unsupervised Prompt Clustering + Hungarian on Public LB**:
   - Submit two versions (Global Sinkhorn vs Unsupervised Cluster Hungarian) to empirically confirm whether hidden `test.csv` has 1-per-model per prompt.
   - If confirmed: add **within-cluster relative features** (e.g., passage length/punctuation z-scores relative to its 17 prompt-siblings) and **embedding-based prompt clustering** (even cleaner than TF-IDF).
4. **Expand Model Diversity (Phase 2)**:
   - Train **Model 2**: `microsoft/deberta-v3-large` 5-fold (Kaggle GPU or Colab Pro).
   - Train **Model 3**: `Qwen/Qwen2.5-7B` or `Qwen3-8B` QLoRA 5-fold (Colab Pro A100 via `notebooks/01_colab_train.ipynb`).
   - Check Kaggle Discussions / Datasets for **legally public external/synthetic datasets** for the 18 frontier models and validate strictly on original `GroupKFold` CV.
5. **Phase 3–4 Polish**:
   - Targeted error analysis on remaining intra-family confusions (`gemini-3.7` vs `3.8`, `gpt-5.6` variants, `claude-fable-5` vs `glm`).
   - Multi-family probability ensemble (Classical + ModernBERT + DeBERTa + Qwen LoRA) + temperature-tuned Sinkhorn / Cluster-Hungarian + final <9h offline submission verification.
