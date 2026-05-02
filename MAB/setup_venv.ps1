param(
    [string]$Python = "",
    [switch]$CudaTorch
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

$VenvDir = Join-Path $ScriptDir "..\venv-win"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"

# Resolve a working Python interpreter. The upstream venv/ on this repo
# is from another machine and its python.exe shim is broken, so we
# explicitly avoid the PATH `python` if a venv is active.
function Invoke-PythonCreateVenv($targetDir) {
    if ($Python -ne "") {
        & $Python -m venv $targetDir
        return $LASTEXITCODE
    }
    $candidates = @(
        @("py", @("-3.11", "-m", "venv", $targetDir)),
        @("py", @("-3", "-m", "venv", $targetDir)),
        @("$env:LOCALAPPDATA\Programs\Python\Python311\python.exe", @("-m", "venv", $targetDir)),
        @("$env:LOCALAPPDATA\Programs\Python\Python312\python.exe", @("-m", "venv", $targetDir))
    )
    foreach ($c in $candidates) {
        $exe = $c[0]
        $argv = $c[1]
        $resolved = (Get-Command $exe -ErrorAction SilentlyContinue)
        if ($null -eq $resolved -and -not (Test-Path $exe)) { continue }
        Write-Host "trying: $exe $($argv -join ' ')"
        & $exe @argv
        if ($LASTEXITCODE -eq 0) { return 0 }
    }
    return 1
}

if (-not (Test-Path $VenvPython)) {
    Write-Host "creating venv at $VenvDir"
    $rc = Invoke-PythonCreateVenv $VenvDir
    if ($rc -ne 0) { throw "venv creation failed -- pass -Python <path-to-python.exe> explicitly" }
} else {
    Write-Host "venv already exists at $VenvDir"
}

& $VenvPython -m pip install --upgrade pip

if ($CudaTorch) {
    Write-Host "installing torch (CUDA 12.1 build)"
    & $VenvPython -m pip install torch --index-url https://download.pytorch.org/whl/cu121
} else {
    Write-Host "installing torch (default index -- pass -CudaTorch for CUDA wheel)"
    & $VenvPython -m pip install torch
}

& $VenvPython -m pip install transformers numpy tqdm matplotlib pandas requests

Write-Host ""
Write-Host "venv ready. run training with: .\run_train.ps1"
