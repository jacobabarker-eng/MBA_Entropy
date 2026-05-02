#!/bin/bash
# Train unified bandit with Hindsight Experience Replay.
#
# Args:
#   $1 = entropy_coef        (default 0.0; can use HER alone or with entropy)
#   $2 = epochs              (default 3)
#   $3 = loss_policy         (default MSE; "grad_ascent" is the other option)
#   $4 = reward_multiple     (default 2.1; the upstream value)
#
# Examples:
#   bash train_her.sh                       # MSE + HER, e=3
#   bash train_her.sh 0.10                  # MSE + HER + entropy 0.10
#   bash train_her.sh 0.0 3 grad_ascent     # grad_ascent + HER (counters arm-2 collapse)
#   bash train_her.sh 0.10 3 grad_ascent 3.0  # everything

set -e
lrs="0.00005"
ENTROPY_COEF=${1:-0.0}
EPOCHS=${2:-3}
LOSS_POLICY=${3:-MSE}
REWARD_MULT=${4:-2.1}

warmup_ratios="0.05"
accumulation_steps="1"
explore_rates="0.1"
random_gpu=0

echo "her_run: entropy_coef=$ENTROPY_COEF epochs=$EPOCHS loss=$LOSS_POLICY reward_mult=$REWARD_MULT"

now=$(date +"%Y-%m-%d-%H-%M-%S")
exp_name=her_${LOSS_POLICY}_b${ENTROPY_COEF}_e${EPOCHS}_rm${REWARD_MULT}

mkdir -p ./results_her/

python3 train_mab_unified.py \
    --exp_name $exp_name \
    --now $now \
    --lr $lrs \
    --epochs $EPOCHS \
    --warmup_ratio $warmup_ratios \
    --accumulation_steps $accumulation_steps \
    --explore_rate $explore_rates \
    --out_dir ./results_her/ \
    --debug \
    --device cuda:$random_gpu \
    --model distilbert \
    --loss_policy $LOSS_POLICY \
    --use_her \
    --entropy_coef $ENTROPY_COEF \
    --reward_zero 4.49 \
    --reward_one 2.3 \
    --reward_multiple $REWARD_MULT \
    --generate_model_type 't5-xl'

cd .. # go to MBA root
echo "predict complexity start"
python3 classifier/postprocess/predict_complexity_on_classification_results.py \
    --file_path MAB/results_her/${now}_${exp_name}/dict_id_pred_results.json \
    --output_path results_her/${now}_${exp_name}

echo "evaluate start"
python3 evaluate_final_acc.py \
    --model_name MAB \
    --base_pred_path results_her/${now}_${exp_name}/
echo "her_run: done -> results_her/${now}_${exp_name}/"
