# Scores the full system (search + LLM answers) on the 40 test questions using your Groq key.
# The key is asked for here, hidden, never saved. Output: results\answers_log.txt.

Set-Location -Path $PSScriptRoot
$py = "C:\venvs\rag\Scripts\python.exe"
if (-not (Test-Path $py)) { Write-Host "Run RUN_SETUP.bat first." -ForegroundColor Red; Read-Host "Press Enter to close"; exit 1 }

Write-Host ""
Write-Host "To paste your key, RIGHT-CLICK inside this window (Ctrl+V does not work)." -ForegroundColor Yellow
while ($true) {
    $secure = Read-Host "Paste your Groq API key and press Enter" -AsSecureString
    $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
    $key = ([Runtime.InteropServices.Marshal]::PtrToStringAuto($bstr)).Trim()
    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
    if ($key.StartsWith("gsk_") -and $key.Length -ge 40) { break }
    Write-Host ("That does not look like a Groq key (got " + $key.Length + " characters). Try again with right-click.") -ForegroundColor Red
}
$env:GROQ_API_KEY = $key
$key = $null
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONWARNINGS = "ignore"

New-Item -ItemType Directory -Force -Path results | Out-Null
Write-Host "Scoring all 12 search setups (free, about 2 minutes)..." -ForegroundColor Cyan
& $py -m src.eval_retrieval 2>&1 | ForEach-Object { "$_" } | Where-Object { $_ -notmatch "Loading weights|RemoteException|HF_TOKEN" } | Tee-Object -FilePath results\retrieval_log.txt
Write-Host "Testing the connection to Groq..." -ForegroundColor Cyan
& $py -m src.check_llm 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath results\llm_check.txt
if (-not (Select-String -Path results\llm_check.txt -Pattern "CHECK PASSED" -Quiet)) {
    $env:GROQ_API_KEY = $null
    Write-Host "The Groq test failed. Tell Claude; it will read results\llm_check.txt." -ForegroundColor Red
    Read-Host "Press Enter to close"; exit 1
}

Write-Host "Answering 40 questions (about 5-10 minutes)..." -ForegroundColor Cyan
& $py -m src.eval_answers 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath results\answers_log.txt
$env:GROQ_API_KEY = $null
Write-Host ""
Write-Host "Finished. Tell Claude it's done." -ForegroundColor Green
Read-Host "Press Enter to close"
