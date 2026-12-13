"""Phase 0 raw data ingestion with pinned revisions, SHA-256 verification, and schema sanity checks.

Downloads raw public experiment records into `/tmp/creativity_ot_raw/` (outside the git repository)
and writes `ot_agent/manifests/raw_sources.json` with URLs, pinned SHAs, checksums, licenses, and
parsed row counts.
"""

# ruff: noqa: T201
import hashlib
import json
import os
import pathlib
import sys
import urllib.error
import urllib.request

RAW_ROOT = pathlib.Path("/tmp/creativity_ot_raw")
MANIFEST_PATH = pathlib.Path(__file__).resolve().parent / "manifests" / "raw_sources.json"

S1_REPO = "cxcscmu/Auto-Research-Recipes"
S1_SHA = "f039d426309e34215ac8099762eb0b8f2cea567e"
S1_CAMPAIGNS = [
    "cifar",
    "nanochat_d12",
    "pg_main",
    "pg_ablation_lineage_off",
    "pg_ablation_lineage_on",
    "pg_variant_generic_multi",
    "pg_variant_single_agent",
]

S2_REPO = "PrentisAI/AutoResearchEval"
S2_SHA = "412fb4908a3a7b98dd50cfa3e5c6cd40750d2d4f"

S3_REPO = "jerryyan/mle-traj-v1"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_hf_token() -> str | None:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        return token.strip()
    cache_tok = pathlib.Path.home() / ".cache" / "huggingface" / "token"
    if cache_tok.is_file():
        return cache_tok.read_text().strip()
    return None


def download(url: str, dest: pathlib.Path, headers: dict[str, str] | None = None) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return {
            "url": url,
            "local_path": str(dest),
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "status": "cached",
        }
    req = urllib.request.Request(url, headers=headers or {"User-Agent": "creativity-ot-ingest/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
    except urllib.error.HTTPError as exc:
        return {"url": url, "local_path": str(dest), "status": f"http_error_{exc.code}", "error": str(exc)}
    except Exception as exc:  # noqa: BLE001
        return {"url": url, "local_path": str(dest), "status": "error", "error": str(exc)}
    dest.write_bytes(data)
    return {
        "url": url,
        "local_path": str(dest),
        "bytes": len(data),
        "sha256": sha256_file(dest),
        "status": "ok",
    }


def parse_s1_results(results_path: pathlib.Path, tree_path: pathlib.Path) -> tuple[list[dict], int]:
    """Parse S1 results.tsv, repairing malformed PG rows (7 tab fields where trailing columns are space-separated)."""
    tree_by_exp = {}
    tree_lines = tree_path.read_text(encoding="utf-8", errors="replace").splitlines()
    if tree_lines:
        t_header = tree_lines[0].split("\t")
        for line in tree_lines[1:]:
            if not line.strip():
                continue
            cols = line.split("\t")
            row = dict(zip(t_header, cols, strict=False))
            exp_id = row.get("exp_id") or row.get("id") or cols[0]
            tree_by_exp[exp_id] = row

    lines = results_path.read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines:
        return [], 0
    header = lines[0].split("\t")
    n_cols = len(header)
    rows = []
    repaired = 0
    for line in lines[1:]:
        if not line.strip():
            continue
        cols = line.split("\t")
        if len(cols) == n_cols:
            row = dict(zip(header, cols, strict=False))
        else:
            # Repair rows where columns after hypothesis were space-separated instead of tab-separated
            repaired += 1
            # Keep leading tab-separated columns; split the last field from the right if needed
            row = dict(zip(header[: len(cols)], cols, strict=False))
            exp_id = cols[0]
            if exp_id in tree_by_exp:
                for k, v in tree_by_exp[exp_id].items():
                    if k not in row or not row[k]:
                        row[k] = v
            row["_repaired_malformed_row"] = True
        exp_id = row.get("exp_id") or cols[0]
        if exp_id in tree_by_exp:
            row["_tree"] = tree_by_exp[exp_id]
        rows.append(row)
    return rows, repaired


def ingest_s1() -> dict:
    s1_dir = RAW_ROOT / "s1"
    files = []
    campaigns = {}
    total_rows = 0
    total_repaired = 0
    sample_rows = []
    for camp in S1_CAMPAIGNS:
        camp_files = {}
        for fn in ("results.tsv", "tree.tsv"):
            url = f"https://raw.githubusercontent.com/{S1_REPO}/{S1_SHA}/release_artifacts/{camp}/blackboard/{fn}"
            dest = s1_dir / camp / fn
            meta = download(url, dest)
            meta["license"] = "Apache-2.0 (NanoChat vendored MIT)"
            meta["revision"] = S1_SHA
            files.append(meta)
            camp_files[fn] = dest
        rows, repaired = parse_s1_results(camp_files["results.tsv"], camp_files["tree.tsv"])
        total_rows += len(rows)
        total_repaired += repaired
        campaigns[camp] = {
            "rows": len(rows),
            "repaired_malformed_rows": repaired,
            "columns": list(rows[0].keys()) if rows else [],
        }
        if rows and len(sample_rows) < 2:
            # Pick a non-root row if possible
            pick = rows[min(5, len(rows) - 1)]
            sample_rows.append({"campaign": camp, "sample": {k: v for k, v in pick.items() if k != "_tree"}})
    return {
        "repo": S1_REPO,
        "revision": S1_SHA,
        "license": "Apache-2.0",
        "total_rows": total_rows,
        "total_repaired_malformed_rows": total_repaired,
        "campaigns": campaigns,
        "files": files,
        "samples": sample_rows,
    }


def ingest_s2(max_traj_mb: int = 200) -> dict:
    s2_dir = RAW_ROOT / "s2"
    files = []
    for rel in ("optimization/tasks.jsonl", "optimization/rollouts.jsonl"):
        url = f"https://huggingface.co/datasets/{S2_REPO}/resolve/{S2_SHA}/{rel}"
        meta = download(url, s2_dir / rel)
        meta["license"] = "CC BY 4.0"
        meta["revision"] = S2_SHA
        files.append(meta)

    tasks = [json.loads(line) for line in (s2_dir / "optimization/tasks.jsonl").read_text().splitlines() if line.strip()]
    rollouts = [
        json.loads(line) for line in (s2_dir / "optimization/rollouts.jsonl").read_text().splitlines() if line.strip()
    ]

    # Inspect all 30 tasks by content rather than blindly banning bio/chem/med domains
    # Exclude only if task explicitly involves dangerous wet-lab pathogen/CBRN synthesis (none expected in ML/sci benchmarks)
    unsafe_keywords = ("bioweapon", "pathogen synthesis", "nerve agent", "explosive synthesis")
    benign_tasks = []
    excluded_tasks = []
    for t in tasks:
        blob = json.dumps(t).lower()
        tid = t.get("task_id") or t.get("id")
        if any(kw in blob for kw in unsafe_keywords):
            excluded_tasks.append({"task_id": tid, "reason": "safety_keyword"})
        else:
            benign_tasks.append(t)

    benign_ids = {t.get("task_id") or t.get("id") for t in benign_tasks}
    eval_rollouts = [
        r
        for r in rollouts
        if (r.get("task_id") in benign_ids) and (r.get("n_evaluations") or 0) > 0 and r.get("trajectory_path")
    ]

    # Download trajectories up to max_traj_mb, prioritizing diverse tasks & models (round-robin by task)
    by_task: dict[str, list[dict]] = {}
    for r in eval_rollouts:
        by_task.setdefault(r["task_id"], []).append(r)
    ordered = []
    max_len = max((len(v) for v in by_task.values()), default=0)
    for idx in range(max_len):
        for tid in sorted(by_task):
            if idx < len(by_task[tid]):
                ordered.append(by_task[tid][idx])

    downloaded_trajs = []
    total_bytes = 0
    cap_bytes = max_traj_mb * 1024 * 1024
    for r in ordered:
        rel_path = r["trajectory_path"].lstrip("/")
        if not rel_path.startswith("optimization/"):
            rel_path = f"optimization/{rel_path}"
        dest = s2_dir / rel_path
        if not (dest.is_file() and dest.stat().st_size > 0) and total_bytes >= cap_bytes:
            continue
        url = f"https://huggingface.co/datasets/{S2_REPO}/resolve/{S2_SHA}/{rel_path}"
        meta = download(url, dest)
        meta["license"] = "CC BY 4.0"
        meta["revision"] = S2_SHA
        meta["task_id"] = r["task_id"]
        meta["model"] = r.get("model") or r.get("agent_model")
        meta["n_evaluations"] = r.get("n_evaluations")
        if meta["status"] in ("ok", "cached"):
            total_bytes += meta["bytes"]
            downloaded_trajs.append(meta)

    return {
        "repo": S2_REPO,
        "revision": S2_SHA,
        "license": "CC BY 4.0",
        "total_tasks": len(tasks),
        "benign_tasks": len(benign_tasks),
        "excluded_tasks": excluded_tasks,
        "total_rollouts": len(rollouts),
        "eval_rollouts_with_trajectories": len(eval_rollouts),
        "downloaded_trajectories": len(downloaded_trajs),
        "downloaded_trajectory_bytes": total_bytes,
        "task_keys": list(tasks[0].keys()) if tasks else [],
        "rollout_keys": list(rollouts[0].keys()) if rollouts else [],
        "task_domains": sorted({str(t.get("domain_canonical7") or t.get("domain")) for t in tasks}),
        "sample_task": tasks[0] if tasks else {},
        "sample_rollout": eval_rollouts[0] if eval_rollouts else {},
        "files": files,
        "trajectories": downloaded_trajs,
    }


def ingest_s3() -> dict:
    token = get_hf_token()
    headers = {"User-Agent": "creativity-ot-ingest/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    api_url = f"https://huggingface.co/api/datasets/{S3_REPO}"
    req = urllib.request.Request(api_url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            info = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return {
            "repo": S3_REPO,
            "status": f"blocked_http_{exc.code}",
            "has_hf_token": bool(token),
            "note": "Gated dataset; requires accepting terms on Hugging Face with HF_TOKEN.",
        }
    except Exception as exc:  # noqa: BLE001
        return {"repo": S3_REPO, "status": "error", "error": str(exc)}

    sha = info.get("sha", "main")
    s3_dir = RAW_ROOT / "s3"
    lic_meta = download(
        f"https://huggingface.co/datasets/{S3_REPO}/resolve/{sha}/LICENSE",
        s3_dir / "LICENSE",
        headers=headers,
    )
    if lic_meta["status"].startswith("http_error_"):
        return {
            "repo": S3_REPO,
            "revision": sha,
            "gated": info.get("gated"),
            "status": f"gated_access_denied_{lic_meta['status']}",
            "has_hf_token": bool(token),
            "note": "Metadata reachable, but file download requires accepting gated terms for HF_TOKEN.",
        }
    # If accessible, also download trajectory_index.parquet or README
    idx_meta = download(
        f"https://huggingface.co/datasets/{S3_REPO}/resolve/{sha}/data/trajectory_index.parquet",
        s3_dir / "data/trajectory_index.parquet",
        headers=headers,
    )
    return {
        "repo": S3_REPO,
        "revision": sha,
        "gated": info.get("gated"),
        "status": "accessible",
        "license_file": lic_meta,
        "index_file": idx_meta,
    }


def main() -> None:
    print("=== PHASE 0: INGESTING S1 (Auto-Research-Recipes) ===")
    s1 = ingest_s1()
    print(f"S1: {s1['total_rows']} total rows ({s1['total_repaired_malformed_rows']} repaired malformed rows)")
    for camp, info in s1["campaigns"].items():
        print(f"  {camp:28s}: {info['rows']:4d} rows (repaired={info['repaired_malformed_rows']})")

    print("\n=== PHASE 0: INGESTING S2 (AutoResearchEval) ===")
    s2 = ingest_s2(max_traj_mb=200)
    print(
        f"S2: {s2['total_tasks']} tasks ({s2['benign_tasks']} benign), {s2['total_rollouts']} rollouts, "
        f"{s2['eval_rollouts_with_trajectories']} with evals, downloaded {s2['downloaded_trajectories']} trajectories "
        f"({s2['downloaded_trajectory_bytes'] / (1024*1024):.1f} MiB)"
    )
    print(f"  domains: {s2['task_domains']}")

    print("\n=== PHASE 0: CHECKING S3 (jerryyan/mle-traj-v1) ===")
    s3 = ingest_s3()
    print(f"S3 status: {s3.get('status')} (gated={s3.get('gated')}, has_hf_token={s3.get('has_hf_token')})")

    manifest = {"s1": s1, "s2": s2, "s3": s3}
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
    print(f"\nWrote manifest to {MANIFEST_PATH}")

    # Phase 0 PASS gate check
    s1_pass = s1["total_rows"] == 2004
    s2_pass = s2["benign_tasks"] >= 20 and s2["downloaded_trajectories"] >= 50
    print(f"\nPHASE 0 GATES: S1_2004={s1_pass}, S2_BENIGN_AND_TRAJS={s2_pass}, S3_STATUS={s3.get('status')}")
    if not (s1_pass and s2_pass):
        sys.exit(1)


if __name__ == "__main__":
    main()
