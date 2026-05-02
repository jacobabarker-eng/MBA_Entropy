# MBA-RAG local training script for Windows
# Run with: .\run_mba_local.ps1

##############################################################
# CONFIG — edit these
##############################################################

$EXP_NAME          = "mba_baseline"
$TRAIN_TYPE        = "single"      # "single" or "multiple"
$MODEL             = "distilbert"  # "distilbert" or "bert-large"
$LR                = "0.00005"
$EPOCHS            = "1"
$EXPLORE_RATE      = "0.1"
$ACCUMULATION_STEPS = "1"
$WARMUP_RATIO      = "0"

##############################################################
# PATHS
##############################################################

$SCRIPT_DIR = Split-Path -Parent $MyInvocation.MyCommand.Path
$MAB_DIR    = Join-Path $SCRIPT_DIR "MAB"
$DATA_DIR   = Join-Path $MAB_DIR "data"
$NOW        = Get-Date -Format "yyyy-MM-dd-HH-mm-ss"

# Sanity check — data must be downloaded first
if (-not (Test-Path (Join-Path $DATA_DIR "train.json"))) {
    Write-Error "ERROR: $DATA_DIR\train.json not found."
    Write-Host "Download data from:"
    Write-Host "  https://drive.google.com/drive/folders/1WFVxMOFpSvmJ0zxU5lyTjdebhERjRPNY"
    Write-Host "and place train.json, valid.json, predict.json into $DATA_DIR\"
    exit 1
}

##############################################################
# ENVIRONMENT SETUP
##############################################################

$VENV_DIR = Join-Path $SCRIPT_DIR "venv"

if (-not (Test-Path $VENV_DIR)) {
    Write-Host "Creating virtual environment..."
    python -m venv $VENV_DIR
    & "$VENV_DIR\Scripts\pip.exe" install --upgrade pip
    & "$VENV_DIR\Scripts\pip.exe" install torch transformers accelerate
    & "$VENV_DIR\Scripts\pip.exe" install numpy matplotlib tqdm pandas scipy requests
} else {
    Write-Host "Using existing virtual environment..."
}

##############################################################
# DEVICE DETECTION (uses venv python)
##############################################################

$PYTHON = "$VENV_DIR\Scripts\python.exe"

$DEVICE = & $PYTHON -c @"
import torch
if torch.cuda.is_available():
    print('cuda:0')
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    print('mps')
else:
    print('cpu')
"@
Write-Host "Using device: $DEVICE"

##############################################################
# TRAINING
##############################################################

Set-Location $MAB_DIR

if ($TRAIN_TYPE -eq "single") {
    $OUT_DIR = Join-Path $MAB_DIR "results_single"
    New-Item -ItemType Directory -Force -Path $OUT_DIR | Out-Null

    Write-Host "Starting single-hop bandit training..."
    & $PYTHON train_mab_single.py `
        --exp_name $EXP_NAME `
        --now $NOW `
        --lr $LR `
        --epochs $EPOCHS `
        --warmup_ratio $WARMUP_RATIO `
        --accumulation_steps $ACCUMULATION_STEPS `
        --explore_rate $EXPLORE_RATE `
        --model $MODEL `
        --out_dir $OUT_DIR `
        --device $DEVICE `
        --debug

} elseif ($TRAIN_TYPE -eq "multiple") {
    $OUT_DIR = Join-Path $MAB_DIR "results_multiple"
    New-Item -ItemType Directory -Force -Path $OUT_DIR | Out-Null

    Write-Host "Starting multi-hop bandit training..."
    & $PYTHON train_mab_mo_multiple.py `
        --exp_name $EXP_NAME `
        --now $NOW `
        --lr $LR `
        --epochs $EPOCHS `
        --warmup_ratio $WARMUP_RATIO `
        --accumulation_steps $ACCUMULATION_STEPS `
        --explore_rate $EXPLORE_RATE `
        --model $MODEL `
        --out_dir $OUT_DIR `
        --device $DEVICE `
        --debug

} else {
    Write-Error "ERROR: TRAIN_TYPE must be 'single' or 'multiple'"
    exit 1
}

Write-Host "Training complete. Results in $OUT_DIR\${NOW}_${EXP_NAME}\"
