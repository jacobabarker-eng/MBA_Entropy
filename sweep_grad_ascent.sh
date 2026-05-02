#!/bin/bash
# Round 2: build on the grad_ascent winner.
# Stack grad_ascent with every other technique that worked or might work.
#
# Goal: push past 0.390 (current best) and ideally beat the paper's 0.394.
#
# Usage:  bash ~/MBA/sweep_grad_ascent.sh
# Read:   python3 ~/MBA/read_custom.py
set -e
cd ~/MBA/MAB
source ~/MBA/venv/bin/activate
mkdir -p results_custom

run() {
    local tag="$1"; shift
    local now=$(date +"%Y-%m-%d-%H-%M-%S")
    local exp_name="custom_ga_${tag}"
    local out_dir="./results_custom/"
    cd ~/MBA/MAB
    echo
    echo "=================================================================="
    echo "  RUN: ga_${tag}"
    echo "=================================================================="

    # base: grad_ascent + 3 epochs (the winner). Override anything via $@.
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
        --loss_policy grad_ascent \
        --model distilbert \
        --entropy_coef 0.0 \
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
        --model_name MAB --base_pred_path "results_custom/${now}_${exp_name}/" 2>&1 | tail -3
    echo "  done: ga_${tag}"
}

# ------------------------------------------------------------------
# A. grad_ascent baseline (sanity — should be ~0.390)
# ------------------------------------------------------------------
run "baseline_e3"

# ------------------------------------------------------------------
# B. grad_ascent + reward-shape boost (rmult worked alone with MSE; might help here too)
# ------------------------------------------------------------------
run "rmult_2.5"     --reward_multiple 2.5
run "rmult_3.0"     --reward_multiple 3.0
run "rmult_3.5"     --reward_multiple 3.5
run "rmult_4.0"     --reward_multiple 4.0

# ------------------------------------------------------------------
# C. grad_ascent + entropy reg (now that policy is direct, entropy might help differently)
# ------------------------------------------------------------------
run "entropy_0.05"  --entropy_coef 0.05
run "entropy_0.10"  --entropy_coef 0.10
run "entropy_0.20"  --entropy_coef 0.20

# ------------------------------------------------------------------
# D. grad_ascent + optimistic init for arm 2
# ------------------------------------------------------------------
run "optinit_1.0"   --optimistic_init_arm2 1.0
run "optinit_2.0"   --optimistic_init_arm2 2.0

# ------------------------------------------------------------------
# E. grad_ascent + epochs sweep (different loss → maybe different overfit point)
# ------------------------------------------------------------------
run "e1"            --epochs 1
run "e5"            --epochs 5
run "e7"            --epochs 7

# ------------------------------------------------------------------
# F. grad_ascent + LR sweep (different loss → different optimum)
# ------------------------------------------------------------------
run "lr_2e-5"       --lr 0.00002
run "lr_1e-4"       --lr 0.0001

# ------------------------------------------------------------------
# G. grad_ascent + replay buffer
# ------------------------------------------------------------------
run "replay"        --use_replay
run "replay_e0.05"  --use_replay --entropy_coef 0.05

# ------------------------------------------------------------------
# H. grad_ascent + greedy action (instead of decay_greedy)
# ------------------------------------------------------------------
run "greedy_e0.2"   --action_policy greedy --explore_rate 0.2
run "greedy_e0.3"   --action_policy greedy --explore_rate 0.3

# ------------------------------------------------------------------
# I. KITCHEN SINKS — combine the best things from MSE sweep
# ------------------------------------------------------------------
run "k_rmult3_lrUp"          --reward_multiple 3.0 --lr 0.0001
run "k_rmult3_e5"            --reward_multiple 3.0 --epochs 5
run "k_rmult3_optinit2"      --reward_multiple 3.0 --optimistic_init_arm2 2.0
run "k_rmult3_entropy"       --reward_multiple 3.0 --entropy_coef 0.05
run "k_rmult3_lrUp_e5"       --reward_multiple 3.0 --lr 0.0001 --epochs 5
run "k_full_kitchen"         --reward_multiple 3.0 --lr 0.0001 --warmup_ratio 0.0 --epochs 5 --entropy_coef 0.05

echo
echo "=================================================================="
echo "  ALL DONE. Read results with: python3 ~/MBA/read_custom.py"
echo "=================================================================="
