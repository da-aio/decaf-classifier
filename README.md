# DECAF Classifier

A production-ready two-stage LLM pipeline that classifies business activities
as **Digital Economy (DE) / Non-DE**, and DE activities as **Main / Partial**.

---

## Project structure

```
decaf_classifier/
├── config.yaml                    # All tuneable settings
├── .env.example                   # Copy → .env, add your API key
├── requirements.txt
├── README.md
│
├── prompts/
│   ├── stage1_de_classification.txt   # Stage 1 prompt template
│   └── stage2_main_partial.txt        # Stage 2 prompt template
│
├── src/
│   ├── __init__.py
│   ├── config.py       # Loads config.yaml; exposes module-level constants
│   ├── io.py           # load_excel / save_excel
│   ├── preprocess.py   # Authoritative text extraction, truncation, normalisation
│   ├── prompts.py      # Prompt template loader
│   ├── llm_client.py   # OpenAI client, SQLite cache, retry, format validation
│   ├── pipeline.py     # Stage 1 + Stage 2 orchestration (async)
│   ├── eval.py         # Metrics, confusion matrix, error analysis
│   └── main.py         # CLI entry point
│
├── data/                          # Place your three input Excel files here
│   ├── labeled_entities.xlsx
│   ├── labeled_isic.xlsx
│   └── unlabeled.xlsx
│
├── outputs/                       # Created automatically
│   ├── evaluation.xlsx
│   └── predictions_unlabeled.xlsx
│
└── cache/                         # SQLite cache (created automatically)
    └── llm_cache.db
```

---

## Setup (Windows / macOS / Linux)

### 1 · Prerequisites

- Python 3.10 or higher
- An OpenAI API key

### 2 · Create a virtual environment

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate

# Windows (Command Prompt)
python -m venv .venv
.venv\Scripts\activate.bat

# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3 · Install dependencies

```bash
pip install -r requirements.txt
```

### 4 · Configure the API key

```bash
# macOS / Linux
cp .env.example .env

# Windows
copy .env.example .env
```

Open `.env` and replace `your_openai_api_key_here` with your real key.

### 5 · Place input files

Copy your three Excel files into the `data/` folder and name them:

| File | Expected name |
|------|---------------|
| Labeled entity dataset (~4 000 rows) | `data/labeled_entities.xlsx` |
| Labeled ISIC dataset (~400 rows)     | `data/labeled_isic.xlsx`     |
| Unlabeled dataset                    | `data/unlabeled.xlsx`        |

Custom paths can be passed via CLI flags (see below).

---

## Running

All commands must be run from inside the `decaf_classifier/` directory.

### Full run (evaluation + inference)

```bash
python -m src.main
```

### Custom file paths

```bash
python -m src.main \
    --labeled_entities data/labeled_entities.xlsx \
    --labeled_isic     data/labeled_isic.xlsx \
    --unlabeled        data/unlabeled.xlsx \
    --outdir           outputs
```

### Evaluation only (skip inference)

```bash
python -m src.main --skip_inference
```

### Inference only (skip evaluation)

```bash
python -m src.main --skip_eval
```

---

## Outputs

| File | Contents |
|------|----------|
| `outputs/evaluation.xlsx` | Sheets: `stage1_metrics`, `stage2_metrics`, `errors_stage1`, `errors_stage2` |
| `outputs/predictions_unlabeled.xlsx` | Sheet: `predictions` with columns row_id, text_used, stage1_pred, stage1_reason, stage2_pred, stage2_reason |

### Prediction values

| Column | Possible values |
|--------|----------------|
| `stage1_pred`  | `DE`, `NON_DE`, `MANUAL_REVIEW` |
| `stage2_pred`  | `MAIN`, `PARTIAL`, `NA` (non-DE), `MANUAL_REVIEW` |

`MANUAL_REVIEW` means the LLM returned an unparseable response after two
attempts; those rows must be reviewed manually.

---

## Configuration reference (`config.yaml`)

| Key | Default | Description |
|-----|---------|-------------|
| `max_chars` | 1000 | Maximum characters sent to the LLM per activity |
| `train_test_split_ratio` | 0.8 | Fraction used as train (the rest is test) |
| `model_name` | `gpt-4o-mini` | OpenAI model (override via `MODEL_NAME` env var) |
| `concurrency` | 5 | Max simultaneous API requests |
| `prompt_version` | `v1` | Increment to invalidate the cache after prompt edits |
| `random_seed` | 42 | Seed for reproducible train/test splits |

---

## Expected input columns

### Labeled-entities file

| Column | Role |
|--------|------|
| `اسم النشاط عربي` | Arabic activity name |
| `اسم النشاط انجليزي` | English activity name |
| `الشرح(عربي)` | Arabic description |
| `الشرح(انجليزي)` | English description |
| `DE Flag Manual` | Raw DE label (`0` = Non-DE, `1` = DE) |
| `Main/Partial DE` | Raw Main/Partial label (`Not DE`, `Partial DE`, `Main DE`) |
| `ISIC كود` / `First 4 Codes` | **Ignored** – never sent to the LLM |

### Labeled-ISIC file

| Column | Role |
|--------|------|
| `name` | English activity name |
| `description` | English description |
| `DE or NO` | Raw DE label (`0` / `1`) |
| `Main or Partial` | Raw Main/Partial label (`Not DE`, `Partial`, `Main`) |
| `Code` | **Ignored** |

### Unlabeled file

| Column | Role |
|--------|------|
| `Non-ISIC Desc En.` | English description |
| `Non-ISIC Desc Ar.` | Arabic description |
| `ED Name En.` | English entity name |
| `ED Name Ar.` | Arabic entity name |
| `Non-ISIC Code` | **Ignored** |

---

## Caching

LLM responses are cached in `cache/llm_cache.db` (SQLite).
The cache key is `SHA-256(text_used || stage || prompt_version)`.
Re-running with the same inputs is essentially free (no API calls).
To force a full re-run, either delete `cache/llm_cache.db` or bump
`prompt_version` in `config.yaml`.

---

## Design decisions (assumptions)

1. **Zero-shot prompting** — no few-shot examples are included in prompts to
   minimise token usage. The 80 % train split is reserved for future few-shot
   selection if accuracy needs improvement.

2. **Authoritative text priority** — English description is preferred because
   English is more reliably understood by the LLM; Arabic descriptions are
   the fallback. Codes (ISIC, Non-ISIC) are never sent to the LLM.

3. **Sync OpenAI client + `asyncio.to_thread`** — avoids event-loop lifecycle
   issues when `asyncio.run()` is called more than once in the same process.

4. **Stage-2 only on Stage-1 DE predictions** — consistent with the
   operational use case where Non-DE activities do not need further
   classification.  Stage-2 evaluation metrics are computed only on rows where
   (a) the true label is DE and (b) Stage 2 was actually run.

5. **Model** — defaults to `gpt-4o-mini` for cost / speed balance.  Swap to
   `gpt-4o` for higher accuracy by setting `MODEL_NAME=gpt-4o` in `.env`.
# decaf-classifier
