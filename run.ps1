$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$env:HF_HOME = Join-Path $ProjectRoot "models\huggingface"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
$env:HF_HUB_DISABLE_XET = "1"
$env:PYANNOTE_METRICS_ENABLED = "0"
$env:OLLAMA_MODELS = Join-Path $ProjectRoot "models\ollama"
$env:PYTHONUTF8 = "1"
$PythonPath = Join-Path $ProjectRoot ".venv312\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $PythonPath)) {
    $PythonPath = Join-Path $ProjectRoot ".venv312\bin\python.exe"
}
if (-not (Test-Path -LiteralPath $PythonPath)) {
    $PythonPath = Join-Path $ProjectRoot ".venv312\bin\python"
}
if (-not (Test-Path -LiteralPath $PythonPath)) {
    throw "Chưa cài đặt. Hãy chạy: .\install.ps1"
}
Set-Location -LiteralPath $ProjectRoot
& $PythonPath app.py
