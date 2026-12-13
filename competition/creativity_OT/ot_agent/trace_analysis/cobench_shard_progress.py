"""Prints finished tasks per shard for each checkpoint and seed."""
import json, pathlib, sys
tasks = sorted(json.load(open("/scratch/gpfs/ARORA/NETID/cobench/tasks.json")))
slug = lambda t: "".join(c if c.isalnum() else "_" for c in t)
root = pathlib.Path(sys.argv[1]) / "per_task"
for seed in (11, 23):
    for arm in ("nem-untouched", "nem-v2-dapo", "v5-rw-emb-ot-merged", "v5-rw-grad-ot-merged"):
        counts = [sum((root / f"{arm}__s{seed}__{slug(t)}.json").is_file() for t in tasks[s::3]) for s in range(3)]
        print(f"s{seed} {arm:22s} " + " ".join(f"{c}/12" for c in counts))
