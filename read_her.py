"""Read HER sweep results and rank them, comparing to prior baselines."""
import json, os

PRIOR_RESULTS = [
    ("BASELINE: unified, no improvements",          0.390, 0.253, 0.322, 0.87),
    ("BASELINE: entropy MSE β=0.10 e=3",            0.397, 0.346, 0.372, 2.32),
    ("BASELINE: grad_ascent (degenerate, all-arm2)",0.389, 0.391, 0.390, 4.69),
    ("PAPER:    two-checkpoint (Table 1)",          0.397, 0.391, 0.394, 1.80),
    ("ORACLE:   ceiling (XL)",                      0.470, 0.430, 0.450, 0.0),
]

base = "/home/main/MBA/results_her"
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
        # extract tag (after timestamp + _her_)
        parts = d.split("_her_", 1)
        tag = parts[1] if len(parts) == 2 else d
        rows.append((tag, se, me, te, st))

print(f"{'config':<38} {'single':>7} {'multi':>7} {'total':>7} {'steps':>6}")
print("-" * 75)
for label, se, me, te, st in PRIOR_RESULTS:
    print(f"{label:<38} {se:>7.3f} {me:>7.3f} {te:>7.3f} {st:>6.2f}")
print("-" * 75)

rows.sort(key=lambda r: -r[3])
for tag, se, me, te, st in rows:
    print(f"HER: {tag:<33} {se:>7.3f} {me:>7.3f} {te:>7.3f} {st:>6.2f}")

if rows:
    best = rows[0]
    prior_best_em = max(r[3] for r in PRIOR_RESULTS if 'BASELINE' in r[0])
    print()
    print(f"Best HER config: {best[0]} -> total_em={best[3]:.3f}")
    if best[3] > prior_best_em:
        print(f"  +{(best[3]-prior_best_em)*100:.1f} EM over prior best ({prior_best_em:.3f})")
    if best[3] > 0.394:
        print(f"  ** BEATS THE PAPER ({best[3]:.3f} > 0.394) **")
