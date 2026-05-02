#!/bin/bash
# HER sweep — try the most promising configurations.
#
# Hypothesis 1: HER + grad_ascent will FIX the always-arm-2 collapse,
#   because every step now has gradient signal for all arms (including
#   arm 0 and arm 1 even when they weren't picked). Should give an
#   adaptive policy at high EM.
#
# Hypothesis 2: HER + MSE might modestly improve the entropy-regularized
#   baseline (0.372) by adding gradient signal on unseen arms.
#
# Hypothesis 3: HER + reward shape might compound — counterfactual
#   updates plus stronger arm-2 reward.
#
# Each run ~2-3 min (3x more gradient computations per step than baseline).
set -e
cd ~/MBA/MAB
source ~/MBA/venv/bin/activate

# Args:  entropy_coef  epochs  loss_policy  reward_multiple

# === HER + MSE (baseline + counterfactual updates) ===
echo "##### HER + MSE, no entropy"
bash train_her.sh 0.0 3 MSE 2.1
echo "##### HER + MSE + entropy 0.10"
bash train_her.sh 0.10 3 MSE 2.1

# === HER + grad_ascent (the big test — does HER fix the collapse?) ===
echo "##### HER + grad_ascent, no entropy"
bash train_her.sh 0.0 3 grad_ascent 2.1
echo "##### HER + grad_ascent + entropy 0.10"
bash train_her.sh 0.10 3 grad_ascent 2.1

# === HER + reward shape (compound improvements) ===
echo "##### HER + MSE + reward_multiple 3.0"
bash train_her.sh 0.0 3 MSE 3.0
echo "##### HER + MSE + entropy 0.10 + reward_multiple 3.0"
bash train_her.sh 0.10 3 MSE 3.0
echo "##### HER + grad_ascent + reward_multiple 3.0"
bash train_her.sh 0.0 3 grad_ascent 3.0

# === Different epochs (HER might converge differently) ===
echo "##### HER + MSE + entropy 0.10 + epochs 1"
bash train_her.sh 0.10 1 MSE 2.1
echo "##### HER + MSE + entropy 0.10 + epochs 5"
bash train_her.sh 0.10 5 MSE 2.1

echo "##### ALL HER SWEEPS DONE"
