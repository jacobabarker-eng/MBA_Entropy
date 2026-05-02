#!/bin/bash
##############################################################
# SLURM job script for MBA-RAG bandit training on TAMU Grace
# Submit with: sbatch run_mba_training.slurm
##############################################################

#SBATCH --job-name=mba_bandit
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=04:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=chesstonvonbrawn@gmail.com

##############################################################
# CONFIG — edit these
##############################################################

EXP_NAME="mba_baseline"          # name for this run
TRAIN_TYPE="single"               # "single" (NQ/TriviaQA/SQuAD) or "multiple" (HotpotQA/MuSiQue/2Wiki)
MODEL="distilbert"                # "distilbert" or "bert-large"
LR="0.00005"
EPOCHS="1"
EXPLORE_RATE="0.1"
ACCUMULATION_STEPS="1"
WARMUP_RATIO="0"

##############################################################
# ENVIRONMENT SETUP
##############################################################

module purge
module load GCC/11.3.0
module load CUDA/11.8.0
module load Anaconda3/2023.03

# Create conda env on first run; skip if it already exists
if ! conda env list | grep -q "mba_env"; then
    echo "Creating conda environment mba_env..."
    conda create -y -n mba_env python=3.10
    conda activate mba_env
    pip install torch==2.1.0 torchvision --index-url https://download.pytorch.org/whl/cu118
    pip install transformers==4.40.0 accelerate datasets
    pip install numpy matplotlib tqdm pandas scipy
else
    conda activate mba_env
fi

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
        --device cuda:0 \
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
        --device cuda:0 \
        --debug

else
    echo "ERROR: TRAIN_TYPE must be 'single' or 'multiple'"
    exit 1
fi

echo "Training complete. Results in $OUT_DIR/${NOW}_${EXP_NAME}/"
