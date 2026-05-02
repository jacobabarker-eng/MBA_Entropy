"""Compute the oracle (upper-bound) EM if the bandit always picked the right arm.

For each question, look up the cached LLM answers for arm A (no retrieval),
arm B (single retrieval), and arm C (multi-step retrieval). Compute EM of each
against the gold answer. Mark the question as "correctly answerable" if ANY arm
got it right. The oracle picks that best arm; tiebreak by retrieval cost
(prefer A > B > C since lower cost).

This is the absolute ceiling on what any router (bandit, supervised classifier,
LLM-internal, anything) can achieve given these cached LLM predictions. No
amount of routing improvement can exceed it.
"""
import json
import jsonlines
import os
import re
import string
from collections import defaultdict

BASE = '/home/main/MBA'
DATASETS = ['nq', 'trivia', 'squad', 'musique', 'hotpotqa', '2wikimultihopqa']

def normalize(s):
    if isinstance(s, list):
        s = s[0] if s else ""
    if not isinstance(s, str):
        s = str(s)
    s = s.lower()
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    s = ''.join(c for c in s if c not in string.punctuation)
    s = ' '.join(s.split())
    return s

def em_score(pred, gold_list):
    pred_n = normalize(pred)
    return int(any(normalize(g) == pred_n for g in gold_list))

import sys
LLM = sys.argv[1] if len(sys.argv) > 1 else 'flan_t5_xl'

def arm_paths(d):
    p = f'{BASE}/predictions/test'
    return {
        'A': f'{p}/nor_qa_{LLM}_{d}____prompt_set_1/prediction__{d}_to_{d}__test_subsampled.json',
        'B': f'{p}/oner_qa_{LLM}_{d}____prompt_set_1___bm25_retrieval_count__15___distractor_count__1/prediction__{d}_to_{d}__test_subsampled.json',
        'C': f'{p}/ircot_qa_{LLM}_{d}____prompt_set_1___bm25_retrieval_count__6___distractor_count__1/prediction__{d}_to_{d}__test_subsampled.json',
    }

per_dataset = {}
total_correct = 0
total_count = 0
arm_picks_total = defaultdict(int)

for d in DATASETS:
    gold = {}
    with jsonlines.open(f'{BASE}/processed_data/{d}/test_subsampled.jsonl') as f:
        for line in f:
            qid = line['question_id']
            gold[qid] = line['answers_objects'][0]['spans']

    paths = arm_paths(d)
    arm_preds = {}
    for arm, fp in paths.items():
        if os.path.exists(fp):
            arm_preds[arm] = json.load(open(fp))
        else:
            print(f'  !! MISSING: {fp}')

    correct = 0
    arm_picks = defaultdict(int)
    arm_correct_when_picked = defaultdict(int)
    arm_alone_correct = defaultdict(int)
    n_evaluated = 0
    for qid, gold_list in gold.items():
        ems = {}
        for arm, preds in arm_preds.items():
            if qid not in preds:
                continue
            p = preds[qid]
            ems[arm] = em_score(p, gold_list)
        if not ems:
            continue
        n_evaluated += 1
        if any(ems.values()):
            correct += 1
        # tiebreak: prefer cheaper arm
        for arm in ('A', 'B', 'C'):
            if ems.get(arm, 0) == 1:
                arm_picks[arm] += 1
                break
        else:
            arm_picks['none'] += 1
        # what's solvable by exactly each arm alone?
        for arm in 'ABC':
            if ems.get(arm, 0) == 1:
                arm_correct_when_picked[arm] += 1

    em_oracle = correct / n_evaluated if n_evaluated else 0
    per_dataset[d] = {
        'em_oracle': em_oracle,
        'n': n_evaluated,
        'arm_picks_oracle': dict(arm_picks),
        'arm_solvable': dict(arm_correct_when_picked),
    }
    total_correct += correct
    total_count += n_evaluated
    for k, v in arm_picks.items():
        arm_picks_total[k] += v

    print(f'{d:20s}  oracle EM = {em_oracle:.3f}  ({correct}/{n_evaluated})  picks: {dict(arm_picks)}')
    print(f'{"":20s}  solvable by arm A: {arm_correct_when_picked["A"]}, B: {arm_correct_when_picked["B"]}, C: {arm_correct_when_picked["C"]}')

print()
print('=' * 60)
single = ['nq', 'trivia', 'squad']
multi = ['musique', 'hotpotqa', '2wikimultihopqa']
single_em = sum(per_dataset[d]['em_oracle'] for d in single) / len(single)
multi_em = sum(per_dataset[d]['em_oracle'] for d in multi) / len(multi)
total_em = total_correct / total_count if total_count else 0
print(f'  Oracle single-hop avg EM: {single_em:.3f}')
print(f'  Oracle multi-hop  avg EM: {multi_em:.3f}')
print(f'  Oracle 6-dataset  avg EM: {total_em:.3f}')
print(f'  Oracle picks total:       {dict(arm_picks_total)}')
