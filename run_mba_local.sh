#!/bin/bash
##############################################################
# Local training script for MBA-RAG bandit
# Run with: bash run_mba_local.sh
##############################################################

##############################################################
# CONFIG — edit these
##############################################################

EXP_NAME="mba_baseline"
TRAIN_TYPE="single"       # "single" or "multiple"
MODEL="distilbert"        # "distilbert" or "bert-large"
LR="0.00005"
EPOCHS="1"
EXPLORE_RATE="0.1"
ACCUMULATION_STEPS="1"
WARMUP_RATIO="0"

##############################################################
# PATHS
##############################################################

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
MAB_DIR="$SCRIPT_DIR/MAB"
DATA_DIR="$MAB_DIR/data"
NOW=$(date +"%Y-%m-%d-%H-%M-%S")

# Sanity check — data must be downloaded first
if [ ! -f "$DATA_DIR/train.json" ]; then
    echo "ERROR: $DATA_DIR/train.json not found."
    echo "Download data from:"
    echo "  https://drive.google.com/drive/folders/1WFVxMOFpSvmJ0zxU5lyTjdebhERjRPNY"
    echo "and place train.json, valid.json, predict.json into $DATA_DIR/"
    exit 1
fi

##############################################################
# DEVICE DETECTION
##############################################################

DEVICE=$(python3 - <<'EOF'
import torch
if torch.cuda.is_available():
    print("cuda:0")
elif torch.backends.mps.is_available():
    print("mps")
else:
    print("cpu")
EOF
)
echo "Using device: $DEVICE"

##############################################################
# ENVIRONMENT SETUP
##############################################################

# Create venv if it doesn't exist
if [ ! -d "$SCRIPT_DIR/venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv "$SCRIPT_DIR/venv"
    source "$SCRIPT_DIR/venv/bin/activate"
    pip install --upgrade pip
    pip install torch transformers accelerate
    pip install numpy matplotlib tqdm pandas scipy
else
    source "$SCRIPT_DIR/venv/bin/activate"
fi

##############################################################
# TRAINING
##############################################################

cd "$MAB_DIR"

if [ "$TRAIN_TYPE" = "single" ]; then
    OUT_DIR="$MAB_DIR/results_single"
    mkdir -p "$OUT_DIR/${NOW}_${EXP_NAME}"

    echo "Starting single-hop bandit training..."
    python3 train_mab_single.py \
        --exp_name "$EXP_NAME" \
        --now "$NOW" \
        --lr "$LR" \
        --epochs "$EPOCHS" \
        --warmup_ratio "$WARMUP_RATIO" \
        --accumulation_steps "$ACCUMULATION_STEPS" \
        --explore_rate "$EXPLORE_RATE" \
        --model "$MODEL" \
        --out_dir "$OUT_DIR" \
        --device "$DEVICE" \
        --debug

elif [ "$TRAIN_TYPE" = "multiple" ]; then
    OUT_DIR="$MAB_DIR/results_multiple"
    mkdir -p "$OUT_DIR/${NOW}_${EXP_NAME}"

    echo "Starting multi-hop bandit training..."
    python3 train_mab_mo_multiple.py \
        --exp_name "$EXP_NAME" \
        --now "$NOW" \
        --lr "$LR" \
        --epochs "$EPOCHS" \
        --warmup_ratio "$WARMUP_RATIO" \
        --accumulation_steps "$ACCUMULATION_STEPS" \
        --explore_rate "$EXPLORE_RATE" \
        --model "$MODEL" \
        --out_dir "$OUT_DIR" \
        --device "$DEVICE" \
        --debug

else
    echo "ERROR: TRAIN_TYPE must be 'single' or 'multiple'"
    exit 1
fi

echo "Training complete. Results in $OUT_DIR/${NOW}_${EXP_NAME}/"
