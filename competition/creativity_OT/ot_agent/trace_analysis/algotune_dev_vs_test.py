"""Shows the test outcome of every best solver that was at least 1.1x faster on the feedback problems."""
import collections, glob, json
outcome = collections.Counter()
for path in sorted(glob.glob("runs/algotune/per_task/*.json")):
    record = json.load(open(path))
    if record["best_step"] is None:
        continue
    dev = next(step["dev_speedup"] for step in record["steps"] if step["step"] == record["best_step"])
    if dev < 1.1:
        continue
    test = json.load(open(f"runs/algotune/test/{record['arm']}__s11__{record['task']}.json"))
    speedup = test.get("speedup")
    kind = "test speedup >= 1.1" if speedup and speedup >= 1.1 else ("test valid but < 1.1" if speedup else "test invalid or error")
    outcome[kind] += 1
    shown = "none" if speedup is None else f"{speedup:.2f}"
    detail = "" if speedup else str(test.get("error"))[:90]
    print(f"{record['arm'][:12]:12s} {record['task'][:30]:30s} dev {dev:7.2f} test {shown} {detail}")
print(dict(outcome))
