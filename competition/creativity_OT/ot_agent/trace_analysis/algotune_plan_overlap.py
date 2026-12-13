"""Measures how alike the three models' plans are on the same task and step, against a different-task control."""
import json, re, statistics, sys, random
root = sys.argv[1]
arms = ("nem-untouched", "nem-v2-dapo", "v5-rw-emb-ot-merged")
tasks = sorted({p.split("__")[2][:-5] for p in __import__("glob").glob(f"{root}/runs/algotune/per_task_fixed/*.json")})
def plan_words(response):
    return set(re.findall(r"[a-z]{4,}", response.split("```")[0].lower()))
def jac(a, b):
    return len(a & b) / len(a | b) if a | b else 1.0
plans = {(arm, task): [plan_words(s["response"]) for s in json.load(open(f"{root}/runs/algotune/per_task_fixed/{arm}__s11__{task}.json"))["steps"]] for arm in arms for task in tasks}
for other in arms[1:]:
    same = [jac(plans[("nem-untouched", t)][0], plans[(other, t)][0]) for t in tasks]
    rng = random.Random(0); shuffled = tasks[:]; rng.shuffle(shuffled)
    control = [jac(plans[("nem-untouched", t)][0], plans[(other, u)][0]) for t, u in zip(tasks, shuffled) if t != u]
    later = [jac(plans[("nem-untouched", t)][k], plans[(other, t)][k]) for t in tasks for k in range(1, 5)]
    print(f"base vs {other}: step-1 plan word overlap, same task {statistics.mean(same):.2f}; different tasks (control) {statistics.mean(control):.2f}; steps 2-5 same task {statistics.mean(later):.2f}")
# Within one model, step 1 versus later steps on the same task
for arm in arms:
    drift = [jac(plans[(arm, t)][0], plans[(arm, t)][k]) for t in tasks for k in range(1, 5)]
    print(f"{arm}: overlap of later plans with its own step-1 plan {statistics.mean(drift):.2f}")
