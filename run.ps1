$ErrorActionPreference = "Stop"
$project = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $project

if (-not (Test-Path "artifacts/resistance_model.joblib")) {
    py -3.11 train_models.py
}

py -3.11 app.py
