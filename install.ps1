param(
    [ValidateSet("core", "full")]
    [string]$Mode = "full"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPath = Join-Path $ProjectRoot ".venv312"
$env:HF_HOME = Join-Path $ProjectRoot "models\huggingface"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
$env:HF_HUB_DISABLE_XET = "1"
$env:PYANNOTE_METRICS_ENABLED = "0"

$BasePython = "python"
$BasePythonArgs = @()
if (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3.12 -c "import sys; print(sys.version)" *> $null
    if ($LASTEXITCODE -eq 0) {
        $BasePython = "py"
        $BasePythonArgs = @("-3.12")
    }
}

if (-not (Test-Path -LiteralPath $VenvPath)) {
    & $BasePython @BasePythonArgs -m venv $VenvPath
    if ($LASTEXITCODE -ne 0) { throw "Không tạo được môi trường Python ảo." }
}

$PythonPath = Join-Path $VenvPath "Scripts\python.exe"
if (-not (Test-Path -LiteralPath $PythonPath)) {
    $PythonPath = Join-Path $VenvPath "bin\python.exe"
}
if (-not (Test-Path -LiteralPath $PythonPath)) {
    $PythonPath = Join-Path $VenvPath "bin\python"
}
if (-not (Test-Path -LiteralPath $PythonPath)) {
    throw "Môi trường ảo đã tạo nhưng không tìm thấy Python bên trong $VenvPath"
}

& $PythonPath -m pip install --no-cache-dir --upgrade pip wheel
if ($LASTEXITCODE -ne 0) { throw "Không nâng cấp được pip/wheel." }
& $PythonPath -m pip install --no-cache-dir -e $ProjectRoot
if ($LASTEXITCODE -ne 0) { throw "Không cài được giao diện và thư viện lõi." }

if ($Mode -eq "full") {
    & $PythonPath -m pip install --no-cache-dir "torch==2.6.0+cu124" "torchaudio==2.6.0+cu124" --index-url https://download.pytorch.org/whl/cu124
    if ($LASTEXITCODE -ne 0) { throw "Không cài được PyTorch CUDA." }
    & $PythonPath -m pip install --no-cache-dir qwen-asr "pyannote.audio==3.3.2" vieneu
    if ($LASTEXITCODE -ne 0) { throw "Không cài được các model local tùy chọn." }
}

if (Get-Command ollama -ErrorAction SilentlyContinue) {
    $Model = "qwen3.5:4b"
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        $VramText = & nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>$null | Select-Object -First 1
        $Vram = 0
        if ([int]::TryParse(($VramText -replace '[^0-9]', ''), [ref]$Vram) -and $Vram -ge 10000) {
            $Model = "qwen3.5:9b"
        }
    }
    Write-Host "Đang tải model dịch phù hợp: $Model"
    & ollama pull $Model
    if ($LASTEXITCODE -ne 0) { throw "Không tải được model Ollama $Model." }
} else {
    Write-Warning "Chưa thấy Ollama. Hãy cài Ollama rồi chạy: ollama pull qwen3.5:4b"
}

Write-Host "Cài đặt hoàn tất. Chạy: .\run.ps1"
