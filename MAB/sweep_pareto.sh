#!/bin/bash
# Pareto sweep — push EM up while dropping avg steps relative to the
# entropy β=0.10 e=3 champion (0.372 EM at 2.32 steps).
#
# 6 runs, each ~5-10 min training + ~2 min eval on the 4080.
#   1. β=0.07 e=3                                  -- re-swept β at higher epochs
#   2. β=0.04 e=3                                  -- lower β with e=3
#   3. β=0.15 -> 0.02 decay, e=3                   -- entropy decay schedule
#   4. β=0.10 e=3, r_B=2.5, r_C=1.8                -- reward-shaped to discourage C
#   5. β=0.10 e=3, r_B=2.6, r_C=1.5                -- stronger reward shaping
#   6. β=0.15->0.02 decay, e=3, r_B=2.5, r_C=1.8   -- decay + reward shaping
#
# All runs log to results_pareto/.  Aggregated table written at the end.

set -e

# activate the project's Python venv (numpy, torch, transformers, etc.)
source /home/main/MBA/venv/bin/activate

cd /home/main/MBA/MAB
mkdir -p results_pareto

GPU=0
LR=0.00005
WARMUP=0.05
ACC_STEPS=1
EXPLORE=0.1

run_one() {
  local tag="$1"; shift
  local now=$(date +"%Y-%m-%d-%H-%M-%S")
  local exp_name="${now}_${tag}"
  echo "============================================================"
  echo "[$(date +%H:%M:%S)] RUN: ${tag}"
  echo "args: $@"
  echo "============================================================"

  python3 train_mab_unified.py \
    --exp_name "${tag}" \
    --now "${now}" \
    --lr "${LR}" \
    --warmup_ratio "${WARMUP}" \
    --accumulation_steps "${ACC_STEPS}" \
    --explore_rate "${EXPLORE}" \
    --out_dir ./results_pareto/ \
    --debug \
    --device "cuda:${GPU}" \
    --model distilbert \
    --generate_model_type 't5-xl' \
    "$@"

  pushd /home/main/MBA > /dev/null
  python3 classifier/postprocess/predict_complexity_on_classification_results.py \
    --file_path "MAB/results_pareto/${exp_name}/dict_id_pred_results.json" \
    --output_path "results_pareto/${exp_name}" > /dev/null 2>&1
  python3 evaluate_final_acc.py \
    --model_name MAB \
    --base_pred_path "results_pareto/${exp_name}/" > /dev/null 2>&1
  popd > /dev/null

  echo "[$(date +%H:%M:%S)] DONE: ${tag} -> results_pareto/${exp_name}"
}

# 1. Re-sweep β at e=3
run_one "entropy_b0.07_e3" \
  --epochs 3 --entropy_coef 0.07 \
  --reward_zero 4.49 --reward_one 2.3 --reward_multiple 2.1

# 2. Lower β at e=3
run_one "entropy_b0.04_e3" \
  --epochs 3 --entropy_coef 0.04 \
  --reward_zero 4.49 --reward_one 2.3 --reward_multiple 2.1

# 3. Entropy decay schedule
run_one "entropy_decay_0.15to0.02_e3" \
  --epochs 3 --entropy_coef 0.15 --entropy_decay_to 0.02 \
  --reward_zero 4.49 --reward_one 2.3 --reward_multiple 2.1

# 4. β=0.10 + reward shaping (favor B)
run_one "entropy_b0.10_e3_rB2.5_rC1.8" \
  --epochs 3 --entropy_coef 0.10 \
  --reward_zero 4.49 --reward_one 2.5 --reward_multiple 1.8

# 5. β=0.10 + stronger reward shaping
run_one "entropy_b0.10_e3_rB2.6_rC1.5" \
  --epochs 3 --entropy_coef 0.10 \
  --reward_zero 4.49 --reward_one 2.6 --reward_multiple 1.5

# 6. Combined: entropy decay + reward shaping
run_one "entropy_decay_0.15to0.02_e3_rB2.5_rC1.8" \
  --epochs 3 --entropy_coef 0.15 --entropy_decay_to 0.02 \
  --reward_zero 4.49 --reward_one 2.5 --reward_multiple 1.8

echo "============================================================"
echo "[$(date +%H:%M:%S)] ALL RUNS DONE — aggregating results"
echo "============================================================"
python3 /home/main/MBA/aggregate_pareto.py
