# One-click setup: installs libraries, finishes text extraction, builds the search indexes
# (including the embedding model download, about 130 MB) and scores retrieval.
# No API key needed. Output is saved to results\setup_log.txt.

Set-Location -Path $PSScriptRoot
$venv = "C:\venvs\rag"
$py = "$venv\Scripts\python.exe"

if (-not (Test-Path $py)) {
    Write-Host "First run: creating a Python environment for this project..." -ForegroundColor Cyan
    if (Get-Command python -ErrorAction SilentlyContinue) { python -m venv $venv }
    elseif (Get-Command py -ErrorAction SilentlyContinue) { py -m venv $venv }
    else { Write-Host "Python was not found. Install Python 3.11+ from python.org." -ForegroundColor Red; Read-Host "Press Enter to close"; exit 1 }
}

Write-Host "Installing libraries (first time takes several minutes)..." -ForegroundColor Cyan
& $py -m pip install -q --disable-pip-version-check -r requirements.txt
if ($LASTEXITCODE -ne 0) { Write-Host "Library install failed. Tell Claude." -ForegroundColor Red; Read-Host "Press Enter to close"; exit 1 }

New-Item -ItemType Directory -Force -Path results | Out-Null
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONWARNINGS = "ignore"
Write-Host "Building everything. This can take 30-60 minutes; leave the window open and the PC awake." -ForegroundColor Cyan
& {
    & $py -m src.extract
    & $py -m src.chunk --mode plain
    & $py -m src.chunk --mode tables
    & $py -m src.embed --mode plain
    & $py -m src.embed --mode tables
    & $py -m src.eval_retrieval
} 2>&1 | ForEach-Object { "$_" } | Where-Object { $_ -notmatch "OCR|tesseract|parser messages" } | Tee-Object -FilePath results\setup_log.txt

Write-Host ""
Write-Host "Finished. Tell Claude it's done; the log is in results\setup_log.txt." -ForegroundColor Green
Read-Host "Press Enter to close"
