"""Checks the runner's pure functions; the prompt check runs the benchmark's own agent with a stubbed model call."""
import pathlib, sys, types
sys.path.insert(0, sys.argv[1])  # folder holding cobench_runner.py
import cobench_runner as runner

# Invariant: the highest development score wins, the latest on a tie, and a reply without code is never chosen.
steps = [{"step": 1, "code": "a", "dev_score": 0.0}, {"step": 2, "code": "", "dev_score": 0.0}, {"step": 3, "code": "c", "dev_score": 0.0}]
assert runner.best_step(steps)["step"] == 3
assert runner.best_step(steps + [{"step": 4, "code": "d", "dev_score": 0.4}, {"step": 5, "code": "e", "dev_score": 0.2}])["step"] == 4
assert runner.best_step([{"step": 1, "code": "", "dev_score": 0.0}]) is None
assert runner.best_step([]) is None
# Invariant: shards are disjoint and cover every task.
tasks = [f"t{i:02d}" for i in range(36)]
parts = [runner.shard_of(tasks, i, 5) for i in range(5)]
assert sorted(sum(parts, [])) == tasks and all(len(set(a) & set(b)) == 0 for i, a in enumerate(parts) for b in parts[i + 1:])
try:
    runner.shard_of(tasks, 5, 5); raise AssertionError("an out-of-range shard index was accepted")
except SystemExit:
    pass
# Invariant: both prompts equal the benchmark agent's prompts character for character.
if len(sys.argv) > 2:
    source = pathlib.Path(sys.argv[2], "agents", "greedy_refine.py").read_text()
    head = "from agents.utils import call_llm, extract_code_blocks, textwrap\n"
    assert source.startswith(head)
    seen = []
    namespace = {"__name__": "greedy_refine_under_test"}
    stub = "import textwrap\ndef call_llm(prompt, model=None, reasoning_effort=None):\n    SEEN.append(prompt)\n    return '```python\\ndef solve(**kwargs):\\n    return {}\\n```'\ndef extract_code_blocks(response):\n    return ['def solve(**kwargs):\\n    return {}']\n"
    namespace["SEEN"] = seen
    module = types.ModuleType("greedy_refine_under_test"); module.__dict__.update(namespace); sys.modules["greedy_refine_under_test"] = module
    exec(compile(stub + source[len(head):], "greedy_refine.py", "exec"), module.__dict__)
    agent = module.GreedyRefine(problem_description="DESCRIPTION X", timeout=10)
    code = agent.step(); agent.feedback(0.25, "case -> Scores: ['0.250']\nAvg Score 0.25"); agent.step()
    assert seen[0] == runner.first_prompt("DESCRIPTION X"), (seen[0][-200:], runner.first_prompt("DESCRIPTION X")[-200:])
    assert seen[1] == runner.refinement_prompt("DESCRIPTION X", code, "case -> Scores: ['0.250']\nAvg Score 0.25")
    # Control: a one-character change in the description must break the equality.
    assert seen[0] != runner.first_prompt("DESCRIPTION Y")
    print("prompts match the benchmark agent")
print("runner checks passed")
