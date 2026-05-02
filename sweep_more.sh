#!/bin/bash
# Comprehensive sweep of axes we haven't tried yet.
# Each run trains the unified bandit + entropy reg β=0.10 epochs=3 (current best)
# but varies one or two hyperparameters per row.
#
# Usage:  bash ~/MBA/sweep_more.sh
#
# All output goes to ~/MBA/results_custom/.
# Read results at end with:
#     python3 ~/MBA/read_custom.py
#
# Estimated runtime: ~25-35 min on a 4080 (most ~80s each, BERT-large ~5min).
set -e
cd ~/MBA/MAB
source ~/MBA/venv/bin/activate
mkdir -p results_custom

# ------------------------------------------------------------------
# helper: run one full experiment (training + post-train + eval)
# defaults match the current best config; pass overrides as extra args.
# ------------------------------------------------------------------
run() {
    local tag="$1"; shift
    local now=$(date +"%Y-%m-%d-%H-%M-%S")
    local exp_name="custom_${tag}"
    local out_dir="./results_custom/"

    cd ~/MBA/MAB
    echo
    echo "=================================================================="
    echo "  RUN: ${tag}"
    echo "=================================================================="

    python3 train_mab_unified.py \
        --exp_name "$exp_name" \
        --now "$now" \
        --out_dir "$out_dir" \
        --debug \
        --device cuda:0 \
        --generate_model_type 't5-xl' \
        --lr 0.00005 \
        --epochs 3 \
        --warmup_ratio 0.05 \
        --accumulation_steps 1 \
        --explore_rate 0.1 \
        --action_policy decay_greedy \
        --loss_policy MSE \
        --model distilbert \
        --entropy_coef 0.10 \
        --reward_zero 4.49 \
        --reward_one 2.3 \
        --reward_multiple 2.1 \
        --optimistic_init_arm2 0.0 \
        "$@"

    cd ~/MBA
    python3 classifier/postprocess/predict_complexity_on_classification_results.py \
        --file_path "MAB/results_custom/${now}_${exp_name}/dict_id_pred_results.json" \
        --output_path "results_custom/${now}_${exp_name}"
    python3 evaluate_final_acc.py \
        --model_name MAB \
        --base_pred_path "results_custom/${now}_${exp_name}/" 2>&1 | tail -3
    echo "  done: ${tag}"
}

# ------------------------------------------------------------------
# A. LEARNING RATE SWEEP   (current default 5e-5)
# ------------------------------------------------------------------
run "lr_1e-5"   --lr 0.00001
run "lr_2e-5"   --lr 0.00002
run "lr_1e-4"   --lr 0.0001
run "lr_3e-4"   --lr 0.0003

# ------------------------------------------------------------------
# B. WARMUP SWEEP   (current default 0.05)
# ------------------------------------------------------------------
run "warmup_0"      --warmup_ratio 0.0
run "warmup_0.10"   --warmup_ratio 0.10
run "warmup_0.20"   --warmup_ratio 0.20

# ------------------------------------------------------------------
# C. ACTION POLICY  (current decay-greedy with explore_rate 0.1)
#    Try plain epsilon-greedy with various epsilons.
# ------------------------------------------------------------------
run "greedy_e0.2"   --action_policy greedy --explore_rate 0.2
run "greedy_e0.3"   --action_policy greedy --explore_rate 0.3
run "greedy_e0.5"   --action_policy greedy --explore_rate 0.5

# ------------------------------------------------------------------
# D. LOSS POLICY  (current MSE)
#    grad_ascent = REINFORCE with 0/1 baseline (already in code)
# ------------------------------------------------------------------
run "grad_ascent"   --loss_policy grad_ascent
run "MSE_GGC"       --loss_policy MSE_GGC

# ------------------------------------------------------------------
# E. REWARD SHAPE  (boost arm 2 to fight its structural disadvantage)
#    Default multi-hop: zero=4.49 one=2.3 multiple=2.1
# ------------------------------------------------------------------
run "rmult_2.5"     --reward_multiple 2.5
run "rmult_3.0"     --reward_multiple 3.0
run "rmult_3.5"     --reward_multiple 3.5
run "rzero_3.0"     --reward_zero 3.0      # weaker arm-0 (cheaper not to retrieve)

# ------------------------------------------------------------------
# F. ACCUMULATION STEPS  (current 1; try larger for smoother grads)
# ------------------------------------------------------------------
run "accum_4"       --accumulation_steps 4
run "accum_8"       --accumulation_steps 8

# ------------------------------------------------------------------
# G. LARGER MODEL  (BERT-large; slow ~5 min/run)
# ------------------------------------------------------------------
run "bertlarge"     --model bert-large

# ------------------------------------------------------------------
# H. COMBINED BEST-OF-EACH  (try stacking the most promising axes)
#    Update these once you see which axes win above.
# ------------------------------------------------------------------
run "combo_lrUp_warmup0"   --lr 0.0001 --warmup_ratio 0.0
run "combo_rmult3_lrUp"    --reward_multiple 3.0 --lr 0.0001
run "combo_kitchen"        --lr 0.0001 --warmup_ratio 0.0 --reward_multiple 3.0 --accumulation_steps 4

echo
echo "=================================================================="
echo "  ALL DONE. Read results with: python3 ~/MBA/read_custom.py"
echo "=================================================================="
