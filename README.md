# Parkinson's Next-Visit UPDRS Forecasting

This repository contains a Parkinson's disease progression forecasting project built around a masked time-series Transformer and a Streamlit interface for local experimentation. The project predicts the next-visit `TOTAL_UPDRS` score from a short sequence of historical clinical visits and pairs the forecast with retrieval-based background context.

## Safety Notice

This repository is for research and software demonstration only.

Do not use this project for medical advice, diagnosis, treatment decisions, or emergency care. Any model output is only a computational forecast based on the data entered into the app and must not replace clinical judgment or licensed medical evaluation.

## What Is Included

- A masked Transformer model for next-visit `TOTAL_UPDRS` regression
- Feature engineering and local inference utilities
- A Streamlit app for local use
- Retrieval and summarization components for background context
- Documentation, plots, and notebooks for project analysis

## What Is Not Included

Private patient data and local model artifacts are intentionally excluded from version control.

The following runtime files are expected to exist only on your machine under `local_artifacts/`:

- `local_artifacts/data/*.npy`
- `local_artifacts/data/*.npz`
- `local_artifacts/database/main_database.db`
- `local_artifacts/models/*.pth`

## Repository Layout

```text
.
├── app.py
├── rag_app/
├── scripts/
├── notebooks/
├── docs/
│   └── assets/plots/
├── legacy/
├── local_artifacts/
├── data/
├── tests/
├── requirements.txt
├── Makefile
└── .gitignore
```

## Local Setup

1. Create and activate a Python virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Place your private local artifacts in the expected directories under `local_artifacts/`.
4. Run the Streamlit app:

```bash
make app
```

## Common Commands

```bash
make app
make build-corpus
make test
```

## Data Privacy

The original dataset used in this project contains private clinical information. For that reason:

- raw CSVs are not committed
- processed arrays are not committed
- the SQLite database is not committed
- model checkpoints are kept local only unless intentionally shared through a separate artifact workflow

If you prepare this repository for GitHub, review `git status` before every push and confirm that no patient data or local artifacts are staged.

## Notes

- `notebooks/` contains exploratory and modeling notebooks
- `docs/` contains supporting documentation and generated plots
- `legacy/` contains older scripts and notes kept only for local reference

## Future Improvements

- Add a proper `pyproject.toml` package layout
- Add unit tests for feature preparation and model input validation
- Split training code from model definition more cleanly
- Add CI for linting and tests
