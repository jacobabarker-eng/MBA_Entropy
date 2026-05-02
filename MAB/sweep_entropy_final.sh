#!/bin/bash
# Final entropy-family sweep — 10 configs.
# Targets: low cost + high EM/F1, exploring entropy × optinit × replay × epochs.
# All runs use the unified bandit (utils_unified.py with dataset-conditional rewards)
# and standard paper rewards (4.49/2.3/2.1 for multi-hop).

set -e
source /home/main/MBA/venv/bin/activate
cd /home/main/MBA/MAB
mkdir -p results_entropy_final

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
    --out_dir ./results_entropy_final/ \
    --debug \
    --device "cuda:${GPU}" \
    --model distilbert \
    --reward_zero 4.49 --reward_one 2.3 --reward_multiple 2.1 \
    --generate_model_type 't5-xl' \
    "$@" 2>&1 | grep -E "Action count|Test Reward|Error" | head -5

  pushd /home/main/MBA > /dev/null
  python3 classifier/postprocess/predict_complexity_on_classification_results.py \
    --file_path "MAB/results_entropy_final/${exp_name}/dict_id_pred_results.json" \
    --output_path "results_entropy_final/${exp_name}" > /dev/null 2>&1
  python3 evaluate_final_acc.py \
    --model_name MAB \
    --base_pred_path "results_entropy_final/${exp_name}/" > /dev/null 2>&1
  popd > /dev/null

  echo "[$(date +%H:%M:%S)] DONE: ${tag} -> results_entropy_final/${exp_name}"
  echo
}

#  1. β=0.10 e=3 (champion baseline / control)
run_one "01_b0.10_e3" \
    --epochs 3 --entropy_coef 0.10

#  2. β=0.10 + optinit=1.5 e=3 (combine two best)
run_one "02_b0.10_oi1.5_e3" \
    --epochs 3 --entropy_coef 0.10 --optimistic_init_arm2 1.5

#  3. β=0.07 + optinit=1.5 e=3 (lower entropy with optinit)
run_one "03_b0.07_oi1.5_e3" \
    --epochs 3 --entropy_coef 0.07 --optimistic_init_arm2 1.5

#  4. β=0.05 + optinit=1.5 e=3
run_one "04_b0.05_oi1.5_e3" \
    --epochs 3 --entropy_coef 0.05 --optimistic_init_arm2 1.5

#  5. β=0.15 + optinit=1.5 e=3 (higher entropy)
run_one "05_b0.15_oi1.5_e3" \
    --epochs 3 --entropy_coef 0.15 --optimistic_init_arm2 1.5

#  6. β=0.10 + optinit=1.5 e=5 (more epochs on top combo)
run_one "06_b0.10_oi1.5_e5" \
    --epochs 5 --entropy_coef 0.10 --optimistic_init_arm2 1.5

#  7. β=0.10 + optinit=1.5 + replay e=3
run_one "07_b0.10_oi1.5_replay_e3" \
    --epochs 3 --entropy_coef 0.10 --optimistic_init_arm2 1.5 --use_replay

#  8. β=0.05 + optinit=1.5 + replay e=3 (replay's known-best β)
run_one "08_b0.05_oi1.5_replay_e3" \
    --epochs 3 --entropy_coef 0.05 --optimistic_init_arm2 1.5 --use_replay

#  9. β=0.10 + optinit=1.0 e=3 (lower optinit)
run_one "09_b0.10_oi1.0_e3" \
    --epochs 3 --entropy_coef 0.10 --optimistic_init_arm2 1.0

# 10. β=0.10 + optinit=2.0 e=3 (higher optinit)
run_one "10_b0.10_oi2.0_e3" \
    --epochs 3 --entropy_coef 0.10 --optimistic_init_arm2 2.0

echo "============================================================"
echo "[$(date +%H:%M:%S)] ALL 10 RUNS DONE"
echo "============================================================"
