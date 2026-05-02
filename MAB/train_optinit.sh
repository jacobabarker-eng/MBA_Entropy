#parameters
set -e
lrs="0.00005"
EPOCHS=${2:-1}
epochs="$EPOCHS"
warmup_ratios="0.05"
accumulation_steps="1"
explore_rates="0.1"
schedulers="linear cosine"

random_gpu=0
ENTROPY_COEF=${1:-0.1}
OPT_INIT=${3:-0.0}
echo "entropy_coef: $ENTROPY_COEF"
echo "opt_init: $OPT_INIT"
echo "random_gpu: $random_gpu"
# #parameters
# lrs="0.00003"
# epochs="1"
# warmup_ratios="0.05"
# accumulation_steps="1"
# explore_rates="0.1"
# schedulers="linear cosine"

echo "MAB MO training start"
now=$(date +"%Y-%m-%d-%H-%M-%S")
echo $now
exp_name=optinit_o${OPT_INIT}_b${ENTROPY_COEF}_e${EPOCHS}

skip_dataset="nq,trivia,squad"

python3 train_mab_unified.py \
    --exp_name $exp_name \
    --now $now \
    --lr $lrs\
    --epochs $epochs\
    --warmup_ratio $warmup_ratios\
    --accumulation_steps $accumulation_steps\
    --explore_rate $explore_rates\
    --out_dir ./results_optinit/ \
    --debug \
    --device cuda:$random_gpu \
    --model distilbert --entropy_coef $ENTROPY_COEF --optimistic_init_arm2 $OPT_INIT \
    --reward_zero 4.49\
    --reward_one 2.3 \
    --reward_multiple 2.1 \
    --generate_model_type 't5-xl' 


# # dataset:['musique', 'hotpotqa', '2wikimultihopqa','nq', 'trivia', 'squad']

echo "MAB MO training done"
cd .. # go to Adaptive-RAG
echo "predict complexity start"
python3 classifier/postprocess/predict_complexity_on_classification_results.py \
    --file_path MAB/results_optinit/${now}_${exp_name}/dict_id_pred_results.json \
    --output_path results_optinit/${now}_${exp_name}

echo "predict complexity done"


echo "MAB MO evaluate start"
python3 evaluate_final_acc.py \
    --model_name MAB \
    --base_pred_path results_optinit/${now}_${exp_name}/
echo "MAB MO evaluate done"


