"""Aggregate the pareto sweep results into a ranked table.

Reads each run's:
  - eval_metic_result_acc_summary.json  (EM, F1, avg steps)
  - dict_id_pred_results.json            (arm distribution)

Prints a single ranked Pareto table and writes it to PARETO_RESULTS.md.
"""
import json
import os
from collections import defaultdict

BASE = "/home/main/MBA"
# eval pipeline writes summaries to /home/main/MBA/results_pareto/<run>/
# but training writes dict_id_pred_results.json to MAB/results_pareto/<run>/
PARETO_DIR = f"{BASE}/results_pareto"
PRED_DIR = f"{BASE}/MAB/results_pareto"

SINGLE_HOP = {"nq", "trivia", "squad"}
MULTI_HOP = {"musique", "hotpotqa", "2wikimultihopqa"}

def arm_dist(pred_path):
    if not os.path.exists(pred_path):
        return None
    preds = json.load(open(pred_path))
    counts = defaultdict(lambda: defaultdict(int))
    for qid, info in preds.items():
        ds = info.get("dataset_name", "unknown")
        a = info.get("prediction", "?")
        counts[ds][a] += 1
    overall = defaultdict(int)
    multi = defaultdict(int)
    single = defaultdict(int)
    for ds, c in counts.items():
        for arm in ("A", "B", "C"):
            overall[arm] += c[arm]
            if ds in MULTI_HOP:
                multi[arm] += c[arm]
            elif ds in SINGLE_HOP:
                single[arm] += c[arm]
    total = sum(overall.values()) or 1
    multi_t = sum(multi.values()) or 1
    single_t = sum(single.values()) or 1
    return {
        "overall_C_pct": 100.0 * overall["C"] / total,
        "overall_B_pct": 100.0 * overall["B"] / total,
        "overall_A_pct": 100.0 * overall["A"] / total,
        "multi_C_pct": 100.0 * multi["C"] / multi_t,
        "single_C_pct": 100.0 * single["C"] / single_t,
    }

rows = []
for d in sorted(os.listdir(PARETO_DIR)):
    summary_path = f"{PARETO_DIR}/{d}/eval_metic_result_acc_summary.json"
    pred_path = f"{PRED_DIR}/{d}/dict_id_pred_results.json"
    if not os.path.exists(summary_path):
        continue
    a = json.load(open(summary_path))
    try:
        t_em = a["total_data"]["em"]
        t_f1 = a["total_data"]["f1"]
        m_em = a["multi_step_data"]["em"]
        m_f1 = a["multi_step_data"]["f1"]
        s_em = a["single_step_data"]["em"]
        s_f1 = a["single_step_data"]["f1"]
        steps = a["total_avg_step"]
    except KeyError:
        continue
    arm = arm_dist(pred_path) or {}
    rows.append({
        "name": d,
        "t_em": t_em, "t_f1": t_f1,
        "m_em": m_em, "m_f1": m_f1,
        "s_em": s_em, "s_f1": s_f1,
        "steps": steps,
        "em_per_step": t_em / steps if steps > 0 else 0,
        "overall_C_pct": arm.get("overall_C_pct", float("nan")),
        "multi_C_pct": arm.get("multi_C_pct", float("nan")),
        "single_C_pct": arm.get("single_C_pct", float("nan")),
    })

# rank by EM, then by EM/step
rows_by_em = sorted(rows, key=lambda r: -r["t_em"])
rows_by_eff = sorted(rows, key=lambda r: -r["em_per_step"])

def pretty(rs, key_label, key_func, top=12):
    print(f"\n=== Ranked by {key_label} ===")
    print(f"{'#':>2}  {'tot_em':>6} {'tot_f1':>6}  {'mul_em':>6} {'mul_f1':>6}  {'sgl_em':>6} {'sgl_f1':>6}  {'steps':>5}  {'em/st':>5}  {'C%':>5}  {'C%mul':>5}  {'C%sgl':>5}  config")
    print("-" * 145)
    for i, r in enumerate(rs[:top], 1):
        print(f"{i:>2}  {r['t_em']:>6.3f} {r['t_f1']:>6.3f}  {r['m_em']:>6.3f} {r['m_f1']:>6.3f}  "
              f"{r['s_em']:>6.3f} {r['s_f1']:>6.3f}  {r['steps']:>5.2f}  {r['em_per_step']:>5.3f}  "
              f"{r['overall_C_pct']:>4.1f}%  {r['multi_C_pct']:>4.1f}%  {r['single_C_pct']:>4.1f}%  {r['name']}")

pretty(rows_by_em, "Total EM", lambda r: r["t_em"])
pretty(rows_by_eff, "EM per step (cost-efficient)", lambda r: r["em_per_step"])

# include the prior champion as a reference if present
ref_paths = [
    f"{BASE}/MAB/results_entropy/2026-04-28-21-13-32_entropy_b0.10_e3",  # known champion
    f"{BASE}/MAB/results_unified",  # baseline
]

# write markdown
md_path = f"{BASE}/PARETO_RESULTS.md"
with open(md_path, "w") as f:
    f.write("# Pareto sweep results\n\n")
    f.write("All runs use entropy regularization on the unified bandit (DistilBERT, 6-dataset training).\n")
    f.write("Reward defaults: r_zero=4.49 (A), r_one=2.3 (B), r_multiple=2.1 (C) — multi-hop only;\n")
    f.write("single-hop rewards are fixed at 1.0/0.9/(1−step/10) for A/B/C.\n\n")
    f.write("## Ranked by Total EM\n\n")
    f.write("| # | Tot EM | Tot F1 | Multi EM | Multi F1 | Single EM | Single F1 | Steps | EM/step | C% (overall) | C% (multi) | C% (single) | Config |\n")
    f.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n")
    for i, r in enumerate(rows_by_em, 1):
        f.write(f"| {i} | {r['t_em']:.3f} | {r['t_f1']:.3f} | {r['m_em']:.3f} | {r['m_f1']:.3f} | "
                f"{r['s_em']:.3f} | {r['s_f1']:.3f} | {r['steps']:.2f} | {r['em_per_step']:.3f} | "
                f"{r['overall_C_pct']:.1f}% | {r['multi_C_pct']:.1f}% | {r['single_C_pct']:.1f}% | "
                f"`{r['name']}` |\n")
    f.write("\n## Ranked by EM-per-step (cost efficiency)\n\n")
    f.write("| # | Tot EM | Tot F1 | Steps | EM/step | C% (overall) | Config |\n")
    f.write("|---|---:|---:|---:|---:|---:|---|\n")
    for i, r in enumerate(rows_by_eff, 1):
        f.write(f"| {i} | {r['t_em']:.3f} | {r['t_f1']:.3f} | {r['steps']:.2f} | "
                f"{r['em_per_step']:.3f} | {r['overall_C_pct']:.1f}% | `{r['name']}` |\n")
    f.write("\n## Reference points (from earlier runs)\n\n")
    f.write("| System | Total EM | Total F1 | Multi EM | Steps | C% overall |\n")
    f.write("|---|---:|---:|---:|---:|---:|\n")
    f.write("| Naive unified (no improvements) | 0.322 | — | 0.253 | 0.87 | 0.0% |\n")
    f.write("| Entropy β=0.10 e=3 (prior champion) | 0.372 | — | 0.346 | 2.32 | ~28% |\n")
    f.write("| Paper two-bandit | 0.394 | — | 0.391 | ~1.80 | 50.0% |\n")
    f.write("| Oracle ceiling | 0.450 | — | 0.430 | — | ~7% |\n")

print(f"\nResults written to {md_path}")
