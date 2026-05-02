"""Read all results from the custom sweep, ranked by total EM.

Includes the prior best (entropy β=0.10 epochs=3 = 0.372) at the top
for comparison.
"""
import json, os

PRIOR_BEST = ("BASELINE: entropy β=0.10 e=3 (current best)",
              0.397, 0.346, 0.372, 2.32)

base = "/home/main/MBA/results_custom"
rows = []
if os.path.exists(base):
    for d in sorted(os.listdir(base)):
        s = os.path.join(base, d, "eval_metic_result_acc_summary.json")
        if not os.path.exists(s):
            continue
        a = json.load(open(s))
        try:
            te = a["total_data"]["em"]
            me = a["multi_step_data"]["em"]
            se = a["single_step_data"]["em"]
            st = a["total_avg_step"]
        except KeyError:
            continue
        # extract tag from dir name (custom_<tag> after timestamp)
        parts = d.split("_custom_", 1)
        tag = parts[1] if len(parts) == 2 else d
        rows.append((te, me, se, st, tag))

rows.sort(key=lambda r: -r[0])

print(f"{'rank':>4}  {'total':>6}  {'multi':>6}  {'single':>6}  {'steps':>5}  configuration")
print("-" * 80)
print(f"{'--':>4}  {PRIOR_BEST[3]:>6.3f}  {PRIOR_BEST[2]:>6.3f}  {PRIOR_BEST[1]:>6.3f}  {PRIOR_BEST[4]:>5.2f}  {PRIOR_BEST[0]}")
print("-" * 80)
for i, r in enumerate(rows, 1):
    marker = " ** new best" if r[0] > PRIOR_BEST[3] else ""
    print(f"{i:>4}  {r[0]:>6.3f}  {r[1]:>6.3f}  {r[2]:>6.3f}  {r[3]:>5.2f}  {r[4]}{marker}")

if rows:
    best = rows[0]
    print()
    if best[0] > PRIOR_BEST[3]:
        print(f"NEW BEST: {best[4]} -> total_em={best[0]:.3f} (+{(best[0]-PRIOR_BEST[3])*100:.1f} EM over prior)")
    else:
        print(f"No improvement over prior best ({PRIOR_BEST[3]:.3f}). Top of this sweep: {best[4]} = {best[0]:.3f}")
