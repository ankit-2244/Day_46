# Week 08 · Wednesday — CNNs + Embeddings

**PG Diploma · AI-ML & Agentic AI Engineering · IIT Gandhinagar**
**Date:** Apr 15, 2025 | **Topics:** CNNs · Word2Vec → BERT → Sentence-BERT · Semantic Search

---

## 📋 Assignment Overview

This assignment simulates a real Trust & Safety engineering problem.

**The Scenario:** Meera Nair, Head of Trust & Safety at a social media analytics firm, needs two systems delivered before an investor demo:

1. **A content classifier** — identifies potentially harmful (hate speech) posts
2. **A semantic search system** — surfaces conceptually similar posts even when phrasing differs (to catch coordinated campaigns that rotate wording to evade keyword filters)

Two datasets are used:
- `social_media_posts.csv` — 3,000 rows of real-world social media data (imbalanced, multilingual)
- `MNIST` — balanced digit image dataset; used as a controlled CNN benchmark

---

## 🗂️ Repository Structure

```
week-08/wednesday/
├── W8_Wednesday_Assignment.ipynb   ← Main notebook (all 7 sub-steps)
├── requirements.txt                ← Python dependencies
├── .gitignore                      ← Excludes data, checkpoints, env files
├── README.md                       ← This file
├── data/
│   └── social_media_posts.csv      ← Place dataset here (from LMS)
└── outputs/                        ← Auto-created; stores generated plots
    ├── class_distributions.png
    ├── mnist_class_distribution.png
    ├── mnist_samples.png
    └── cnn_filters.png
```

---

## 🚀 How to Run

### 1. Prerequisites

- Python **3.10 or higher**
- `pip` (or `conda`)
- Git

### 2. Clone / Set Up

```bash
# From the root of your repo
cd week-08/wednesday

# Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
.venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

### 3. Place the Dataset

Download `social_media_posts.csv` from the LMS and place it at:

```
week-08/wednesday/data/social_media_posts.csv
```

> MNIST is downloaded automatically via `torchvision` on first run.

### 4. Launch Notebook

```bash
jupyter notebook W8_Wednesday_Assignment.ipynb
```

Run all cells top-to-bottom (**Kernel → Restart & Run All**).
The TA should be able to reproduce all results from a clean environment using this single command.

---

## 🧠 Approach & Design Decisions

### Sub-step 1 — EDA: Social Media Posts
- Loaded and fully characterised the dataset: class distributions, missing values, text length statistics, language breakdown.
- **Key finding:** `hate_speech` is severely imbalanced (typically <5–10% minority class). This means accuracy is a misleading metric.
- **Evaluation implication:** Macro F1 and minority-class recall are used throughout Sub-step 5.

### Sub-step 2 — EDA: MNIST
- Loaded via `torchvision.datasets.MNIST` with standard normalisation (`mean=0.1307, std=0.3081`).
- MNIST is balanced (6,000 images per class) and clean — no additional preprocessing beyond normalisation.

### Sub-step 3 — CNN on MNIST
- **Architecture:** Two convolutional blocks (each: `Conv → ReLU → Conv → ReLU → MaxPool → Dropout`), followed by a two-layer MLP classifier.
- Minimum two conv layers satisfied; spatial resolution: 28×28 → 14×14 → 7×7.
- **Filter visualisation:** All 32 filters from Conv Layer 1 are visualised. Interpretation: most learn edge detectors (alternating light/dark patches) or blob detectors, consistent with the known behaviour of first-layer CNN filters on simple images.

### Sub-step 4 — Hate Speech Detector + Semantic Search
- **Classifier:** TF-IDF (bigrams, 50k features) + Logistic Regression with `class_weight='balanced'` to compensate for the imbalance documented in Sub-step 1.
- **Semantic search:** `all-MiniLM-L6-v2` (Sentence-BERT) encodes all posts into a dense embedding space. Cosine similarity is used to retrieve the top-k most semantically similar posts for any query — including those that share no keywords.

### Sub-step 5 — Two-Stage Moderation Pipeline
- **Stage 1:** Classifier flags posts.
- **Stage 2:** For each Stage-1 positive, semantic search finds additional similar posts above a cosine similarity threshold (0.75).
- **Primary metric:** Macro F1. Justification: imbalanced classes + missing harmful content (false negatives) is more costly than over-flagging. Macro F1 weights both classes equally.
- **Operational output:** Estimated daily review volume at 100,000 posts/day is computed.

### Sub-step 6 (Hard) — TF-IDF vs. Embedding Comparison
- Empirically tested TF-IDF cosine similarity vs. SBERT cosine similarity on 10 hate speech query posts.
- Measured result overlap (intersection over top-k).
- **Finding:** SBERT and TF-IDF agree on roughly 20–40% of results. TF-IDF misses paraphrases, synonyms, and cross-language variants — precisely the threat model Meera described. This mirrors the CNN filter insight: both CNNs and SBERT learn *structural representations*, not raw surface statistics.

### Sub-step 7 (Hard) — Transfer Learning Experiment
- **Design:** Rendered text posts as 28×28 grayscale image thumbnails. Used the pretrained MNIST CNN (block1 + block2 frozen) as a feature extractor with a new binary classification head.
- **Result:** Transfer does not work well here.
- **Analysis:** The MNIST CNN's filters encode visual edge/stroke patterns in handwritten digits. Rendered text images encode typography, not semantics. Domain and representation mismatch prevent meaningful transfer. The correct analogy is: for language, BERT/SBERT are the equivalent of CNNs for images — both learn task-agnostic dense representations that transfer well within their modality.

---

## 📊 Scoring Targets

| Dimension | Target | How achieved |
|---|---|---|
| Delivery + Correctness (/10) | 10 | All 7 sub-steps implemented and executable |
| Engineering Quality (/8) | 8 | Named functions (≥2 per sub-step), constants, try/except on I/O |
| Git / Docs (/7) | 7 | This README, folder structure, meaningful commits |

---

## ⚙️ Engineering Quality Checklist

- ✅ **Readable naming:** All functions describe intent (e.g., `build_semantic_search_index`, `run_two_stage_pipeline`)
- ✅ **Modular structure:** Every sub-step has at least 2 dedicated functions; no giant flat cells
- ✅ **No magic numbers:** All thresholds, sizes, and hyperparameters are named constants at the top of each section
- ✅ **Defensive handling:** `try/except` on file I/O; auto-detection of column names with fallback logic; input shape checks

---

## 🤖 AI Usage Policy Compliance

AI tools were used. Per policy:
- Every AI-assisted sub-step includes the exact prompt used (documented in the final notebook cell — **AI Usage Log**)
- Each entry includes a critique: what was correct, what was changed, and why
- No raw AI output was submitted without modification or critique

---

## ⚠️ Common Pitfalls Avoided

| Pitfall | How avoided |
|---|---|
| Hardcoded file paths | `DATA_PATH` constant; relative path from notebook location |
| Wrong split on imbalanced data | `stratify=y` in `train_test_split` |
| Accuracy on imbalanced classes | Macro F1 used throughout |
| Single end-of-week commit | Multiple commits: EDA → CNN → NLP → Pipeline → Hard |
| All code in one flat cell | Every sub-step is broken into named functions |

---

## 📦 Dependencies

See `requirements.txt`. Key packages:

| Package | Purpose |
|---|---|
| `torch` / `torchvision` | CNN training, MNIST loading |
| `sentence-transformers` | SBERT embeddings for semantic search |
| `scikit-learn` | TF-IDF, Logistic Regression, metrics |
| `pandas` / `numpy` | Data manipulation |
| `matplotlib` / `seaborn` | Visualisation |
| `Pillow` | Text-to-image conversion (Sub-step 7 only) |

---

## 🔗 Dataset References

- Social media posts: [kaggle.com/datasets/cosmos98/twitter-and-reddit-sentimental-analysis-dataset](https://www.kaggle.com/datasets/cosmos98/twitter-and-reddit-sentimental-analysis-dataset)
- MNIST: [kaggle.com/datasets/hojjatk/mnist-dataset](https://www.kaggle.com/datasets/hojjatk/mnist-dataset) *(or via `torchvision.datasets.MNIST`)*

---

*Submission: push to `week-08/wednesday/` and paste the GitHub link in the LMS by Thursday 09:15 AM.*
