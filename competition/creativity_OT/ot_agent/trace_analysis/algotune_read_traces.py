"""Prints each model's five attempts on chosen tasks: feedback outcome and the opening of its plan."""
import json, re, sys
root, tasks = sys.argv[1], sys.argv[2:]
for task in tasks:
    print(f"\n######## {task}")
    for arm in ("nem-untouched", "nem-v2-dapo", "v5-rw-emb-ot-merged"):
        record = json.load(open(f"{root}/runs/algotune/per_task_fixed/{arm}__s11__{task}.json"))
        test = json.load(open(f"{root}/runs/algotune/test_fixed/{arm}__s11__{task}.json"))
        print(f"== {arm}: best step {record['best_step']}, test speedup {test.get('speedup')}")
        for step in record["steps"]:
            plan = step["response"].split("```")[0]
            plan = re.sub(r"\s+", " ", plan).strip()[:260]
            outcome = f"{step['dev_speedup']:.2f}x" if step["dev_speedup"] is not None else f"invalid ({step['dev_valid']}/{step['dev_evaluated']}, {step['dev_critical_error']})"
            print(f"   step {step['step']} [{outcome}, {step['new_tokens']} tok]: {plan}")
