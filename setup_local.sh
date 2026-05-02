#!/usr/bin/env bash
# setup_local.sh -- one-shot setup for MBA-RAG on Linux / WSL.
# Idempotent: safe to re-run, will skip already-done steps.
#
# Usage:
#   cd <mba-repo-root> && bash setup_local.sh
#
# Assumes:
#   - Ubuntu / Debian-based Linux (apt available)
#   - sudo access for system package install
#   - python3 + python3-venv module installed
#   - GPU with CUDA driver (for torch CUDA wheel)

set -euo pipefail

cd "$(dirname "$0")"
ROOT="$(pwd)"
echo "==> setting up MBA-RAG in $ROOT"
echo

# ------------------------------------------------------------------
# 1. system packages
# ------------------------------------------------------------------
echo "==> [1/8] system packages (unzip, dos2unix, wget)"
sudo apt-get update -qq
sudo apt-get install -y -qq unzip dos2unix wget python3-venv
echo

# ------------------------------------------------------------------
# 2. CRLF -> LF on shell scripts (repo often checked out on Windows)
# ------------------------------------------------------------------
echo "==> [2/8] fixing CRLF line endings on shell scripts"
find . -name '*.sh' -not -path './venv/*' -exec dos2unix -q {} +
echo

# ------------------------------------------------------------------
# 3. python venv
# ------------------------------------------------------------------
echo "==> [3/8] python venv"
if [ ! -x "venv/bin/python3" ]; then
    python3 -m venv venv
fi
# shellcheck disable=SC1091
source venv/bin/activate
pip install --upgrade pip -q
echo

# ------------------------------------------------------------------
# 4. python deps
# ------------------------------------------------------------------
echo "==> [4/8] python deps (this can take a few minutes the first time)"
# torch with CUDA 12.1 wheel; change the index URL if you need a different CUDA
pip install -q torch --index-url https://download.pytorch.org/whl/cu121
pip install -q transformers numpy tqdm matplotlib pandas requests gdown \
    jsonlines jsonnet rapidfuzz ftfy scipy nltk ujson
echo

# ------------------------------------------------------------------
# 5. extract cached LLM predictions (in repo as predictions.tar.gz)
# ------------------------------------------------------------------
echo "==> [5/8] extracting cached LLM predictions"
if [ ! -d "predictions" ]; then
    tar -xzf predictions.tar.gz
    echo "    extracted predictions/"
else
    echo "    predictions/ already extracted, skipping"
fi
echo

# ------------------------------------------------------------------
# 6. dataset downloads (multi-hop only -- single-hop ground truth is
#    not in any of the upstream download scripts)
# ------------------------------------------------------------------
echo "==> [6/8] dataset downloads"
mkdir -p .temp raw_data/musique raw_data/hotpotqa raw_data/2wikimultihopqa

# 6a. processed_data: ground-truth question/answer files (multi-hop)
if [ ! -f "processed_data/musique/test_subsampled.jsonl" ]; then
    echo "    downloading processed_data (~550 MB)"
    gdown "1t2BjJtsejSIUZI54PKObMFG6_wMMG3bC&confirm=t" -O .temp/processed_data.zip
    unzip -o .temp/processed_data.zip -x "*.DS_Store" >/dev/null
    rm -f .temp/processed_data.zip
else
    echo "    processed_data/ already present, skipping"
fi

# 6b. raw_data: original dataset metadata files needed by official_evaluate_by_dicts
if [ ! -f "raw_data/musique/musique_ans_v1.0_dev.jsonl" ]; then
    echo "    downloading musique raw_data"
    gdown "1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h&confirm=t" -O .temp/musique.zip
    unzip -jo .temp/musique.zip -d raw_data/musique -x "*.DS_Store" >/dev/null
    rm -f .temp/musique.zip
fi

if [ ! -f "raw_data/2wikimultihopqa/dev.json" ]; then
    echo "    downloading 2wikimultihopqa raw_data"
    wget -q "https://www.dropbox.com/s/7ep3h8unu2njfxv/data_ids.zip?dl=0" -O .temp/2wiki.zip
    unzip -jo .temp/2wiki.zip -d raw_data/2wikimultihopqa -x "*.DS_Store" >/dev/null
    rm -f .temp/2wiki.zip
fi

if [ ! -f "raw_data/hotpotqa/hotpot_dev_distractor_v1.json" ]; then
    echo "    downloading hotpotqa raw_data"
    wget -q http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json \
        -P raw_data/hotpotqa/ \
        || echo "    !! hotpot CMU URL failed (mirror may be needed -- see HuggingFace datasets)"
fi

# .temp/ kept alive: hotpot/2wiki official eval writes there
echo

# ------------------------------------------------------------------
# 7. code patches (each sed is a no-op if pattern already changed)
# ------------------------------------------------------------------
echo "==> [7/8] code patches"

# 7a. hardcoded Tencent-cloud path -> relative
sed -i 's|/apdcephfs_cq10/share_1567347/share_info/zivtang/code/Adaptive-RAG/predictions/test/ircot_qa_flan_t5_xl/total/stepNum.json|predictions/test/ircot_qa_flan_t5_xl/total/stepNum.json|' \
    classifier/postprocess/predict_complexity_on_classification_results.py

# 7b. select_gpu(10) demands 20 GB VRAM; force cuda:0 instead
sed -i 's|args.device = select_gpu(10).*|args.device = "cuda:0"|' MAB/train_mab_mo_multiple.py

# 7c. random GPU 0..7 -> 0 for single-GPU machines
sed -i 's|random_gpu=$((RANDOM % 8))|random_gpu=0|' MAB/train_multiple.sh

# 7d. read_json('foo.json') -> read_json('data/foo.json') (script bug)
sed -i "s|read_json('train.json')|read_json('data/train.json')|"     MAB/train_mab_mo_multiple.py
sed -i "s|read_json('valid.json')|read_json('data/valid.json')|"     MAB/train_mab_mo_multiple.py
sed -i "s|read_json('predict.json')|read_json('data/predict.json')|" MAB/train_mab_mo_multiple.py

# 7e. set -e in train_multiple.sh so post-train doesn't run on failure
if ! grep -q '^set -e' MAB/train_multiple.sh; then
    sed -i '2i set -e' MAB/train_multiple.sh
fi

# 7f. skip single-hop eval loop (no ground truth files for nq/trivia/squad)
sed -i "s|for data_name in \['nq', 'trivia', 'squad'\]:|for data_name in []:  # patched: no single-hop ground truth|" \
    evaluate_final_acc.py

# 7g. musique missing ../../ prefix on temp_output_file_path -> file written wrong place
sed -i 's|temp_output_file_path = os.path.join(base_pred_path, ".temp", uuid.uuid4().hex)|temp_output_file_path = os.path.join(os.pardir, os.pardir, base_pred_path, ".temp", uuid.uuid4().hex)|' \
    evaluate_final_acc.py

echo "    done"
echo

# ------------------------------------------------------------------
# 8. verify
# ------------------------------------------------------------------
echo "==> [8/8] verification"
python3 -c "import torch; print('    torch', torch.__version__, '| cuda:', torch.cuda.is_available(), '| device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
echo "    processed_data/: $(ls processed_data/ 2>/dev/null | tr '\n' ' ')"
echo "    raw_data/:       $(ls raw_data/ 2>/dev/null | tr '\n' ' ')"
echo "    predictions/:    $(ls predictions/ 2>/dev/null | tr '\n' ' ')"
echo

cat <<'EOF'
==> setup complete

Run training:
    cd MAB && bash train_multiple.sh

Read latest run's eval numbers:
    RUN=$(ls -t results_xxl/ | head -1)
    for d in musique hotpotqa 2wikimultihopqa; do
      echo "=== $d ==="
      cat results_xxl/$RUN/$d/eval_metic_result_acc.json
      echo
    done
EOF
