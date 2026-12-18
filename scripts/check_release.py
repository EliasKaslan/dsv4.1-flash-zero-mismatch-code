"""Offline check of the published DQ source changes and historical summaries.

Python 3.12, standard library only. Does not load the model or execute its code.
"""
from collections import Counter
from hashlib import sha1
import json
import math
from pathlib import Path
from statistics import fmean
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def require(ok, reason):
    if not ok:
        raise SystemExit(f"FAIL: {reason}")


def read_json(relative):
    return json.loads((ROOT / relative).read_bytes())


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def verify_code():
    changes = read_json("changes.json")
    files = changes["files"]
    require(Counter(row["path"].split("/")[1] for row in files) ==
            {"verl": 65, "FSDPTurbo": 24, "vllm-ascend": 49, "vllm": 1}, "change counts")
    require(len(set(row["path"] for row in files)) == len(files), "duplicate source path")
    py = original = 0
    for row in files:
        path = ROOT / row["path"]
        require(path.resolve().is_relative_to(ROOT / "trees"), "unexpected path")
        data = path.read_bytes()
        blob = sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        require(blob == row["published_blob"], row["path"])
        original += blob == row["archived_blob"]
        if path.suffix == ".py":
            require(blob == row["archived_blob"], f"archive mismatch in {path}")
            compile(data, str(path), "exec")
            py += 1
    require(py == 130 and original == 138, "archive coverage")
    for script in (ROOT / "scripts").glob("*.py"):
        compile(script.read_bytes(), str(script), "exec")
    print(f"Checked {len(files)} changed files, {py} Python files match the archive byte for byte.")
    if not (ROOT / ".git").exists() or git("rev-parse", "--is-shallow-repository") == "true":
        print("Full Git history unavailable. Skipped Git comparison.")
        return
    a, b = changes["baseline"], changes["aligned"]
    require(git("rev-parse", b + "^") == a, "comparison parent")
    actual = git("diff", "--raw", "--no-abbrev", "--no-renames", a, b, "--", "trees")
    rows = {}
    for line in actual.splitlines():
        meta, path = line.split("\t")
        _, _, before, after, status = meta.split()
        rows[path] = (status, before, after)
    expected = {r["path"]: (r["status"], r["base_blob"] or "0"*40, r["published_blob"]) for r in files}
    require(rows == expected, "Git diff differs from changes.json")
    require(git("rev-parse", "HEAD:trees") == git("rev-parse", b + ":trees"), "published tree")
    require(not git("status", "--porcelain", "--untracked-files=no", "--", "trees", "scripts", "ops",
                    "reports", "changes.json", "code-pins.json"), "local modifications")
    print("Git comparison and tracked files OK.")


def verify_reports():
    summary = read_json("reports/verification.json")
    strict = read_json("reports/strict.json")
    rows = summary["steps"]
    require([r["step"] for r in rows] == [1, 2, 3, 4], "steps")
    require(all(r["trajectories"] == 96 and r["tokens"] == 96 * 2048
                and r["bit_mismatches"] == 0 and r["changed_optimizer_samples"] > 0
                for r in rows), "step totals or mismatch")
    total = sum(r["tokens"] for r in rows)
    require(strict["finite_bitwise_equal_tokens"] == total == summary["total_generated_tokens"]
            and summary["bit_mismatches"] == 0 and strict["trajectories"] == 384
            and strict["negative_controls_passed"] == 3, "verification totals")
    require(summary["versions"] == dict(mode="sync", warmup_batches=0, max_policy_lag=0, trajectories=384),
            "version audit")
    timers = [json.loads(line) for line in (ROOT / "reports/wall.jsonl").read_bytes().splitlines()]
    require([r["step"] for r in timers] == [1, 2, 3, 4], "timing order")
    wall = fmean(row["wall_s"] for row in timers[1:])
    require(math.isclose(wall, 297.536, abs_tol=0.0005), "wall time")
    print(f"Archive summaries: {total:,} tokens, 0 bit mismatches, steps 2-4 mean wall {wall:.3f} s.")
    print("No training or raw tensor comparison was run by this offline check.")


if __name__ == "__main__":
    verify_code()
    verify_reports()
