
# Production ML Decision System

A production-oriented customer churn prediction and decision system.

## Objective

Predict whether an active customer will churn during the following calendar month using historical subscription and usage data.

## Current Scope

- Raw dataset validation
- Data quality auditing
- Customer-month snapshot construction
- Leakage-safe feature engineering
- Temporal model training and evaluation
- Churn-risk scoring and decision policies
- Testing and production-oriented engineering practices

## Tech Stack

- Python
- NumPy
- pandas
- pytest
- uv

## Project Structure

```text
production-ml-decision-system/
├── data/
│   ├── raw/
│   └── processed/
├── docs/
├── src/
│   └── production_ml_decision_system/
├── tests/
├── pyproject.toml
├── uv.lock
└── README.md
```

## Development Setup

Install the project and development dependencies:

```powershell
uv sync --extra dev
```

Run tests:

```powershell
uv run python -m pytest -q
```

## Data Handling

Raw and processed datasets should remain local and must not be committed to Git unless explicitly approved.
