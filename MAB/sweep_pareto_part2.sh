#!/bin/bash
# Pareto sweep PART 2 — optimistic-init and replay-buffer variants.
# Runs after part 1 completes. 4 runs, ~5 min each.
#
#   7.  optinit=2.0  + epochs=3 + r_B=2.5, r_C=1.8                 -- best EM/step config + reward shape
#   8.  optinit=1.5  + epochs=3                                     -- lower optinit, e=3 (untested)
#   9.  optinit=2.0  + entropy β=0.05 + epochs=3 + r_B=2.5, r_C=1.8 -- combined exploration + reward shape
#   10. replay + entropy β=0.05 + epochs=3 + r_B=2.5, r_C=1.8       -- replay+entropy + reward shape
#
# All write to results_pareto/.

set -e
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

# 7. optinit=2.0 + e=3 + reward shape
run_one "optinit2.0_e3_rB2.5_rC1.8" \
  --epochs 3 --optimistic_init_arm2 2.0 \
  --reward_zero 4.49 --reward_one 2.5 --reward_multiple 1.8

# 8. optinit=1.5 + e=3
run_one "optinit1.5_e3" \
  --epochs 3 --optimistic_init_arm2 1.5 \
  --reward_zero 4.49 --reward_one 2.3 --reward_multiple 2.1

# 9. optinit=2.0 + entropy β=0.05 + e=3 + reward shape
run_one "optinit2.0_entropy0.05_e3_rB2.5_rC1.8" \
  --epochs 3 --optimistic_init_arm2 2.0 --entropy_coef 0.05 \
  --reward_zero 4.49 --reward_one 2.5 --reward_multiple 1.8

# 10. replay + entropy β=0.05 + e=3 + reward shape
run_one "replay_entropy0.05_e3_rB2.5_rC1.8" \
  --epochs 3 --use_replay --entropy_coef 0.05 \
  --reward_zero 4.49 --reward_one 2.5 --reward_multiple 1.8

echo "============================================================"
echo "[$(date +%H:%M:%S)] PART 2 DONE — re-aggregating results"
echo "============================================================"
python3 /home/main/MBA/aggregate_pareto.py
