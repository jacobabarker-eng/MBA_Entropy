param(
    [string]$ExpName = "test",
    [double]$Lr = 0.00005,
    [int]$Epochs = 1,
    [double]$WarmupRatio = 0,
    [int]$AccumulationSteps = 1,
    [double]$ExploreRate = 0.1,
    [string]$OutDir = ".\results1\",
    [string]$Device = "cuda:0",
    [string]$Model = "distilbert"
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

# Prefer venv-win (made by setup_venv.ps1); the upstream venv/ is from
# another machine and its python.exe shim is broken on this box.
$LocalVenv = Join-Path $ScriptDir "..\venv-win\Scripts\Activate.ps1"
$UpstreamVenv = Join-Path $ScriptDir "..\venv\Scripts\Activate.ps1"

if (Test-Path $LocalVenv) {
    & $LocalVenv
} elseif (Test-Path $UpstreamVenv) {
    Write-Warning "using upstream venv at $UpstreamVenv -- if it errors with 'did not find executable', run .\setup_venv.ps1 first."
    & $UpstreamVenv
} else {
    Write-Warning "no venv found -- using current Python. run .\setup_venv.ps1 to create one."
}

# Sanity check: make sure the active python actually launches.
$null = & python -c "import sys" 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Error "python is not runnable in this shell. run .\setup_venv.ps1 first."
    exit 1
}

$Now = Get-Date -Format "yyyy-MM-dd-HH-mm-ss"
Write-Host "run id: $Now"
Write-Host "exp_name: $ExpName"
Write-Host "device: $Device"

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

python run_train_windows.py `
    --exp_name $ExpName `
    --now $Now `
    --lr $Lr `
    --epochs $Epochs `
    --warmup_ratio $WarmupRatio `
    --accumulation_steps $AccumulationSteps `
    --explore_rate $ExploreRate `
    --out_dir $OutDir `
    --debug `
    --device $Device `
    --model $Model

if ($LASTEXITCODE -ne 0) {
    Write-Error "training failed with exit code $LASTEXITCODE"
    exit $LASTEXITCODE
}

Write-Host "training done. results in $OutDir$Now`_$ExpName"
