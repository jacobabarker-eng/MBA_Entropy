"""Aggregate entropy-family final sweep results from shipped eval summaries."""
import csv
import json
import os
from collections import defaultdict

SUMMARY_DIR = "/home/main/MBA/results_entropy_final"
PRED_DIR = "/home/main/MBA/MAB/results_entropy_final"
OUT_CSV = "/mnt/c/Users/main/Desktop/RL_Proj/entropy_final_results.csv"
DATASETS = ["nq", "trivia", "squad", "musique", "hotpotqa", "2wikimultihopqa"]


def arm_pcts(pred_path):
    if not os.path.exists(pred_path):
        return {"A": 0.0, "B": 0.0, "C": 0.0,
                "A_multi": 0.0, "B_multi": 0.0, "C_multi": 0.0}
    preds = json.load(open(pred_path))
    overall = defaultdict(int); multi = defaultdict(int)
    for qid, info in preds.items():
        ds = info.get("dataset_name", "?")
        a = info.get("prediction", "?")
        overall[a] += 1
        if ds in {"musique", "hotpotqa", "2wikimultihopqa"}:
            multi[a] += 1
    t = sum(overall.values()) or 1
    mt = sum(multi.values()) or 1
    return {
        "A": 100 * overall["A"] / t, "B": 100 * overall["B"] / t, "C": 100 * overall["C"] / t,
        "A_multi": 100 * multi["A"] / mt, "B_multi": 100 * multi["B"] / mt, "C_multi": 100 * multi["C"] / mt,
    }


rows = []
if os.path.exists(SUMMARY_DIR):
    for d in sorted(os.listdir(SUMMARY_DIR)):
        summary = f"{SUMMARY_DIR}/{d}/eval_metic_result_acc_summary.json"
        pred = f"{PRED_DIR}/{d}/dict_id_pred_results.json"
        if not os.path.exists(summary):
            continue
        s = json.load(open(summary))
        td = s["total_data"]; mh = s["multi_step_data"]; sh = s["single_step_data"]
        steps = s["total_avg_step"]
        arm = arm_pcts(pred)
        tag = d[20:] if len(d) > 20 and d[19] == "_" else d
        rows.append({
            "config": tag,
            "total_em": td["em"], "total_f1": td["f1"], "total_acc": td["acc"],
            "multi_em": mh["em"], "multi_f1": mh["f1"], "multi_acc": mh["acc"],
            "single_em": sh["em"], "single_f1": sh["f1"], "single_acc": sh["acc"],
            "avg_steps": steps,
            "em_per_step": td["em"] / steps if steps > 0 else 0,
            **arm,
        })

# References for context
references = [
    {"config": "REF: paper MBA-RAG (DistilBERT) headline",
     "total_em": 0.388, "total_f1": 0.4861, "total_acc": 0.4357, "avg_steps": 1.80,
     "multi_em": 0.379, "multi_f1": 0.4956, "multi_acc": 0.4087,
     "single_em": 0.397, "single_f1": 0.4767, "single_acc": 0.4627,
     "em_per_step": 0.388 / 1.80,
     "A": 0, "B": 0, "C": 0, "A_multi": 0, "B_multi": 0, "C_multi": 0},
    {"config": "REF: naive unified (no improvements)",
     "total_em": 0.322, "total_f1": 0.0, "total_acc": 0.0, "avg_steps": 0.87,
     "multi_em": 0.253, "multi_f1": 0.0, "multi_acc": 0.0,
     "single_em": 0.390, "single_f1": 0.0, "single_acc": 0.0,
     "em_per_step": 0.322 / 0.87,
     "A": 12.6, "B": 87.4, "C": 0.0, "A_multi": 23.3, "B_multi": 76.7, "C_multi": 0.0},
]

# Sort by total EM desc
rows.sort(key=lambda r: -r["total_em"])
for i, r in enumerate(rows, 1):
    r["rank_em"] = i

# Print to console
print(f"{'#':>2} {'config':<32} {'EM':>6} {'F1':>6} {'Acc':>6} {'mEM':>6} {'mF1':>6} {'sEM':>6} {'sF1':>6} {'step':>5} {'EM/st':>5} {'C%mu':>5}")
print("-" * 130)
for i, r in enumerate(rows, 1):
    print(f"{i:>2} {r['config']:<32} {r['total_em']:>6.3f} {r['total_f1']:>6.3f} "
          f"{r['total_acc']:>6.3f} {r['multi_em']:>6.3f} {r['multi_f1']:>6.3f} "
          f"{r['single_em']:>6.3f} {r['single_f1']:>6.3f} {r['avg_steps']:>5.2f} "
          f"{r['em_per_step']:>5.3f} {r['C_multi']:>5.1f}%")

# Write CSV
fieldnames = [
    "rank_em", "config",
    "total_em", "total_f1", "total_acc",
    "multi_em", "multi_f1", "multi_acc",
    "single_em", "single_f1", "single_acc",
    "avg_steps", "em_per_step",
    "A", "B", "C", "A_multi", "B_multi", "C_multi",
]
with open(OUT_CSV, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader()
    for r in rows + references:
        w.writerow({k: round(r.get(k, ""), 4) if isinstance(r.get(k), float) else r.get(k, "") for k in fieldnames})

print(f"\nWrote {len(rows)} sweep runs + {len(references)} references to {OUT_CSV}")
