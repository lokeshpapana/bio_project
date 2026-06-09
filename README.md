# AResistAI

A complete local web application for exploring antibiotic resistance predictions
from `data/balanced_dataset.xlsx` biological, chemical, categorical, and
interaction descriptors.

## What is included

- Leakage-aware training with protein-sequence grouped evaluation
- Seven compared classical classifiers
- Training and testing confusion matrices for every classifier
- Persisted best grouped-test model and metrics in `artifacts/`
- Python HTTP API with prediction, metadata, health, and history endpoints
- Responsive frontend with validation, model evidence, and result visualization

## Run

From PowerShell:

```powershell
.\run.ps1
```

Then open `http://127.0.0.1:8000`.

## Deploy

The repository includes `Dockerfile`, `render.yaml`, and `Procfile`.

On Render, create a new Blueprint/Web Service from this repository. The service
uses `/api/health` for health checks and automatically reads Render's `PORT`.

If artifacts need to be regenerated:

```powershell
py -3.11 train_models.py
```

## API

`POST /api/predict`

```json
{
  "sequence": "MSSNDRVIIFDTTLRDGEQSPGASMTGEEKLRIARALERL...",
  "antibiotic": "ciprofloxacin"
}
```

Other endpoints:

- `GET /api/health`
- `GET /api/metadata`
- `GET /api/history`

## Evaluation note

The balanced workbook contains repeated protein and antibiotic observations.
Evaluation therefore holds out entire protein sequences with
`GroupShuffleSplit`. The displayed metrics are more conservative than a random
row split and better reflect generalization to unseen sequences.

The API derives protein descriptors directly, so it can evaluate valid sequences
that were not present in the training workbook.

This project is for research and educational use, not clinical diagnosis.
