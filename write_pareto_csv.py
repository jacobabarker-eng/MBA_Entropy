"""Write the pareto sweep results to a CSV, sorted by total EM."""
import csv
import json
import os
from collections import defaultdict

BASE = "/home/main/MBA"
PARETO_DIR = f"{BASE}/results_pareto"
PRED_DIR = f"{BASE}/MAB/results_pareto"
OUT_CSV = "/mnt/c/Users/main/Desktop/RL_Proj/pareto_results.csv"

SINGLE_HOP = {"nq", "trivia", "squad"}
MULTI_HOP = {"musique", "hotpotqa", "2wikimultihopqa"}

def arm_pcts(pred_path):
    if not os.path.exists(pred_path):
        return {k: float("nan") for k in (
            "A_pct", "B_pct", "C_pct",
            "A_pct_multi", "B_pct_multi", "C_pct_multi",
            "A_pct_single", "B_pct_single", "C_pct_single")}
    preds = json.load(open(pred_path))
    counts = defaultdict(lambda: defaultdict(int))
    for qid, info in preds.items():
        ds = info.get("dataset_name", "?")
        a = info.get("prediction", "?")
        counts[ds][a] += 1
    overall = defaultdict(int); multi = defaultdict(int); single = defaultdict(int)
    for ds, c in counts.items():
        for arm in ("A", "B", "C"):
            overall[arm] += c[arm]
            if ds in MULTI_HOP: multi[arm] += c[arm]
            elif ds in SINGLE_HOP: single[arm] += c[arm]
    t = sum(overall.values()) or 1
    mt = sum(multi.values()) or 1
    st = sum(single.values()) or 1
    return {
        "A_pct": 100*overall["A"]/t, "B_pct": 100*overall["B"]/t, "C_pct": 100*overall["C"]/t,
        "A_pct_multi": 100*multi["A"]/mt, "B_pct_multi": 100*multi["B"]/mt, "C_pct_multi": 100*multi["C"]/mt,
        "A_pct_single": 100*single["A"]/st, "B_pct_single": 100*single["B"]/st, "C_pct_single": 100*single["C"]/st,
    }

rows = []
for d in sorted(os.listdir(PARETO_DIR)):
    summary_path = f"{PARETO_DIR}/{d}/eval_metic_result_acc_summary.json"
    pred_path = f"{PRED_DIR}/{d}/dict_id_pred_results.json"
    if not os.path.exists(summary_path):
        continue
    a = json.load(open(summary_path))
    try:
        t_em = a["total_data"]["em"]; t_f1 = a["total_data"]["f1"]
        m_em = a["multi_step_data"]["em"]; m_f1 = a["multi_step_data"]["f1"]
        s_em = a["single_step_data"]["em"]; s_f1 = a["single_step_data"]["f1"]
        steps = a["total_avg_step"]
    except KeyError:
        continue
    # strip timestamp prefix "YYYY-MM-DD-HH-MM-SS_" (20 chars) to get readable config name
    config_clean = d[20:] if len(d) > 20 and d[19] == "_" else d
    arm = arm_pcts(pred_path)
    rows.append({
        "rank_em": 0,
        "config": config_clean,
        "run_dir": d,
        "total_em": round(t_em, 4),
        "total_f1": round(t_f1, 4),
        "multi_em": round(m_em, 4),
        "multi_f1": round(m_f1, 4),
        "single_em": round(s_em, 4),
        "single_f1": round(s_f1, 4),
        "avg_steps": round(steps, 3),
        "em_per_step": round(t_em/steps, 4) if steps > 0 else 0,
        **{k: round(v, 1) for k, v in arm.items()},
    })

# add reference rows (from prior runs and the literature)
reference_rows = [
    {"config": "REFERENCE: naive unified (no improvements)", "run_dir": "results_unified",
     "total_em": 0.322, "total_f1": None, "multi_em": 0.253, "multi_f1": None,
     "single_em": 0.390, "single_f1": None, "avg_steps": 0.87, "em_per_step": 0.370,
     "A_pct": 12.6, "B_pct": 87.4, "C_pct": 0.0,
     "A_pct_multi": 23.3, "B_pct_multi": 76.7, "C_pct_multi": 0.0,
     "A_pct_single": 1.9, "B_pct_single": 98.1, "C_pct_single": 0.0},
    {"config": "REFERENCE: prior champion entropy beta=0.10 e=3", "run_dir": "results_entropy",
     "total_em": 0.372, "total_f1": None, "multi_em": 0.346, "multi_f1": None,
     "single_em": 0.397, "single_f1": None, "avg_steps": 2.32, "em_per_step": 0.160,
     "A_pct": 14.0, "B_pct": 58.0, "C_pct": 28.0,
     "A_pct_multi": None, "B_pct_multi": None, "C_pct_multi": None,
     "A_pct_single": None, "B_pct_single": None, "C_pct_single": None},
    {"config": "REFERENCE: paper-style two-bandit (oracle dispatch)", "run_dir": "paper",
     "total_em": 0.394, "total_f1": None, "multi_em": 0.391, "multi_f1": None,
     "single_em": 0.397, "single_f1": None, "avg_steps": 1.80, "em_per_step": 0.219,
     "A_pct": None, "B_pct": 50.0, "C_pct": 50.0,
     "A_pct_multi": 0.0, "B_pct_multi": 0.0, "C_pct_multi": 100.0,
     "A_pct_single": 0.0, "B_pct_single": 100.0, "C_pct_single": 0.0},
    {"config": "REFERENCE: oracle ceiling (FLAN-T5-XL)", "run_dir": "oracle",
     "total_em": 0.450, "total_f1": None, "multi_em": 0.430, "multi_f1": None,
     "single_em": 0.470, "single_f1": None, "avg_steps": None, "em_per_step": None,
     "A_pct": None, "B_pct": None, "C_pct": 7.0,
     "A_pct_multi": None, "B_pct_multi": None, "C_pct_multi": None,
     "A_pct_single": None, "B_pct_single": None, "C_pct_single": None},
]

# rank by total_em
rows.sort(key=lambda r: -r["total_em"])
for i, r in enumerate(rows, 1):
    r["rank_em"] = i

all_rows = rows + reference_rows

fieldnames = [
    "rank_em", "config", "run_dir",
    "total_em", "total_f1",
    "multi_em", "multi_f1",
    "single_em", "single_f1",
    "avg_steps", "em_per_step",
    "A_pct", "B_pct", "C_pct",
    "A_pct_multi", "B_pct_multi", "C_pct_multi",
    "A_pct_single", "B_pct_single", "C_pct_single",
]

with open(OUT_CSV, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader()
    for r in all_rows:
        w.writerow({k: r.get(k, "") for k in fieldnames})

print(f"Wrote {len(rows)} sweep runs + {len(reference_rows)} references = {len(all_rows)} rows to:")
print(f"  {OUT_CSV}")
