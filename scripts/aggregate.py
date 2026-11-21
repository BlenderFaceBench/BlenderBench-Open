#!/usr/bin/env python3
"""Collect Harbor jobs into per-agent score tables.

    python scripts/aggregate.py jobs/qwen3vl8b-easy-* --out results/qwen3vl8b-easy
    python scripts/aggregate.py jobs/qwen3vl8b-easy-codex* --dataset datasets/... --missing codex

Every trial of every job is read; per (agent, sample) the latest trial that reached the
verifier wins, otherwise the latest trial (kind "error"). A sample without a submission
scores 0. Trials that are still running are skipped.

Per agent and subset (ict, facescape, flame, mpfb) the table reports F@0.5% (the main
metric), F@2%, the hidden-view silhouette IoU and the identity score
(F - F_other) / (1 - F_other), where F is F@0.5% and F_other is the mean F@0.5% of this
ground truth against the other identities of the same subset (reference/reference_lines_v1.2.json).
In the easy split the verifier also scores the starting mesh, so the table adds its
F@0.5%, the normalised gain (F - F_init) / (1 - F_init) and how many samples beat it.

Writes <out>/<agent>/scores.json (one row per sample) and <out>/summary.{json,md}.
--missing AGENT prints the samples of --dataset without a verified trial for AGENT.
"""
from pathlib import Path
import argparse
import datetime as dt
import json
import statistics

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("f005", "f01", "f02", "f05", "hidden_iou", "replay_success")
INIT_METRICS = ("init_f005", "init_f01", "init_f02", "init_f05")
SUBSETS = (("ict_", "ict"), ("fs_", "facescape"), ("flame_", "flame"), ("mpfb_", "mpfb"))


def subset_of(sample):
    return next((name for prefix, name in SUBSETS if sample.startswith(prefix)), "other")


def gain(score, init):
    """(F - F_init) / (1 - F_init): 0 = no better than the start, 1 = perfect, < 0 = worse."""
    if init is None or score is None or init >= 1:
        return None
    return (score - init) / (1 - init)


def parse_time(text):
    if not text:
        return None
    return dt.datetime.fromisoformat(text.replace("Z", "+00:00")).replace(tzinfo=None)


def load_trials(job_dirs, gateway_logs):
    trials = []
    for job in job_dirs:
        for result_file in sorted(job.glob("*/result.json")):
            try:
                result = json.loads(result_file.read_text())
            except ValueError:
                continue
            if not result.get("task_name"):
                continue
            started, finished = parse_time(result.get("started_at")), parse_time(result.get("finished_at"))
            usage = {}
            for usage_file in gateway_logs.glob(f"*/{result_file.parent.name}/usage.json"):
                usage = json.loads(usage_file.read_text())
            trials.append({
                "agent": (result.get("agent_info") or {}).get("name") or "?",
                "sample": result["task_name"].split("/")[-1],
                "trial": result_file.parent.name,
                "job": job.name,
                "rewards": (result.get("verifier_result") or {}).get("rewards"),
                "exception": (result.get("exception_info") or {}).get("exception_type"),
                "finished": finished,
                "wall_min": (finished - started).total_seconds() / 60 if started and finished else None,
                "usage": usage,
            })
    return trials


def pick(trials):
    best = {}
    for t in sorted(trials, key=lambda t: (t["rewards"] is not None, t["finished"] or dt.datetime.min)):
        best[(t["agent"], t["sample"])] = t
    return best


def row(t, ref):
    r = t["rewards"] or {}
    kind = "error" if t["rewards"] is None else "submitted" if r.get("submitted") else "not_submitted"
    out = {"sample": t["sample"], "subset": subset_of(t["sample"]), "kind": kind}
    out.update({m: float(r.get(m) or 0.0) for m in METRICS})
    # The starting mesh is scored even when nothing was submitted, so a missing submission in
    # the easy split still reports the baseline it failed to beat.
    out.update({m: (float(r[m]) if r.get(m) is not None else None) for m in INIT_METRICS})
    out["gain_f005"] = gain(out["f005"], out["init_f005"])
    other = ((ref.get(t["sample"]) or {}).get("other_mean") or {}).get("f@0.005")
    out["identity"] = (out["f005"] - other) / (1 - other) if other is not None else None
    usage = t["usage"]
    out.update(exception=t["exception"], trial=t["trial"], job=t["job"], wall_min=t["wall_min"],
               requests=usage.get("requests"), prompt_tokens=usage.get("prompt_tokens"),
               completion_tokens=usage.get("completion_tokens"),
               total_tokens=(usage.get("prompt_tokens") or 0) + (usage.get("completion_tokens") or 0) if usage else None,
               images_removed=usage.get("images_removed"))
    return out


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def summarise(agent, subset, rows):
    easy = any(r["init_f005"] is not None for r in rows)
    return {"agent": agent, "subset": subset, "n": len(rows),
            "submitted": sum(r["kind"] == "submitted" for r in rows),
            "errors": sum(r["kind"] == "error" for r in rows),
            "timeouts": sum(r.get("exception") == "AgentTimeoutError" for r in rows),
            "f005": mean(r["f005"] for r in rows), "f02": mean(r["f02"] for r in rows),
            "hidden_iou": mean(r["hidden_iou"] for r in rows),
            "identity": mean(r["identity"] for r in rows),
            "identity_positive": sum((r["identity"] or 0) > 0 for r in rows) if any(r["identity"] is not None for r in rows) else None,
            "init_f005": mean(r["init_f005"] for r in rows) if easy else None,
            "gain_f005": mean(r["gain_f005"] for r in rows) if easy else None,
            "beats_init": sum((r["gain_f005"] or 0) > 0 for r in rows) if easy else None,
            "wall_median_min": median(r["wall_min"] for r in rows),
            "requests_median": median(r["requests"] for r in rows),
            "total_tokens_median": median(r["total_tokens"] for r in rows)}


def fmt(value, digits=3, signed=False):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"
    return str(value)


def markdown(table):
    easy = any(s["init_f005"] is not None for s in table)
    head = ("| Agent | Subset | N | Submitted | Errors | Timeouts | F@0.5% | F@2% | Hidden IoU | Identity | Identity > 0 |"
            + (" Init F@0.5% | Gain | Beats init |" if easy else "")
            + " Median wall (min) | Median requests | Median tokens (M) |")
    lines = [head, "|" + "---|" * 2 + "---:|" * (head.count("|") - 3)]
    for s in table:
        line = (f"| {s['agent']} | {s['subset']} | {s['n']} | {s['submitted']} | {s['errors']} | {s['timeouts']} "
                f"| {fmt(s['f005'])} | {fmt(s['f02'])} | {fmt(s['hidden_iou'])} | {fmt(s['identity'], signed=True)} "
                f"| {fmt(s['identity_positive'])}/{s['n']} |")
        if easy:
            line += (f" {fmt(s['init_f005'])} | {fmt(s['gain_f005'], signed=True)} "
                     f"| {fmt(s['beats_init'])}/{s['n']} |")
        tokens = s["total_tokens_median"]
        line += (f" {fmt(s['wall_median_min'], 1)} | {fmt(s['requests_median'], 0)} "
                 f"| {fmt(tokens / 1e6 if tokens else None, 2)} |")
        lines.append(line)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("jobs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dataset", type=Path, default=ROOT / "datasets/blenderfacebench-v1.2-easy",
                        help="the task directory (only for --missing)")
    parser.add_argument("--gateway-logs", type=Path, default=ROOT / "jobs/gateway")
    parser.add_argument("--ref", type=Path, default=ROOT / "reference/reference_lines_v1.2.json")
    parser.add_argument("--missing", metavar="AGENT")
    args = parser.parse_args()

    best = pick(load_trials([j for j in args.jobs if j.is_dir()], args.gateway_logs))
    if args.missing:
        samples = sorted(p.parent.name for p in args.dataset.glob("*/task.toml"))
        print(" ".join(s for s in samples if (t := best.get((args.missing, s))) is None or t["rewards"] is None))
        return

    ref = json.loads(args.ref.read_text())["per_sample"] if args.ref.exists() else {}
    agents = {}
    for (agent, _), t in sorted(best.items()):
        agents.setdefault(agent, []).append(row(t, ref))
    order = [name for _, name in SUBSETS] + ["other"]
    table = [summarise(agent, subset, [r for r in rows if r["subset"] == subset])
             for agent, rows in agents.items() for subset in order if any(r["subset"] == subset for r in rows)]
    text = markdown(table) if table else "no finished trials"
    print(text)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        for agent, rows in agents.items():
            (args.out / agent).mkdir(exist_ok=True)
            (args.out / agent / "scores.json").write_text(json.dumps(rows, indent=2) + "\n")
        (args.out / "summary.json").write_text(json.dumps(
            {"jobs": [j.name for j in args.jobs], "table": table}, indent=2) + "\n")
        (args.out / "summary.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
