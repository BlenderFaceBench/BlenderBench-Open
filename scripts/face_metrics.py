#!/usr/bin/env python3
"""Face-part scores (blenderfacebench.face_regions) for the trials of Harbor jobs.

    python scripts/face_metrics.py jobs/qwen3vl8b-main-* --data data --out results/qwen3vl8b-main/face

Picks the same trial per (agent, sample) as scripts/aggregate.py and scores, against
<data>/private/<sample>, the replayed submission the verifier leaves at
<trial>/verifier/replay/evaluation_mesh.npz. In the easy split the starting mesh is the
task's tests/gt/init_mesh.npz (as in the paper), or the verifier's replay of the starting
script if the task directory is gone. A trial without a replayed mesh scores 0 in every
region, as it does for the whole head; normal errors are averaged over replayed trials only.

Reports, per agent and subset: face F@0.5% (the union of the five parts), the face gain
over the starting mesh, F@0.5% per part (brow_eyes, nose, mouth, jaw, ears) and the mean
face normal error in degrees. Writes <out>/<agent>/face_scores.json and <out>/summary.{json,md}.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from aggregate import SUBSETS, gain, load_trials, mean, pick, subset_of  # noqa: E402
from blenderfacebench.face_regions import REGIONS, prepare_ground_truth, score_mesh  # noqa: E402

PARTS = ("face", *REGIONS)
_GT = {}


def score(task):
    sample, private, mesh, init = task
    if sample not in _GT:
        _GT[sample] = prepare_ground_truth(private, sample)
    out = {}
    for name, path in (("prediction", mesh), ("init", init)):
        if path is not None:
            regions = score_mesh(path, sample, _GT[sample])
            out[name] = {part: regions[part] for part in ("global", *PARTS) if regions.get(part)}
    return out


def task_dir(job: Path, trial: str):
    """The trial's task directory; Harbor records it relative to where `harbor run` ran."""
    relative = Path(json.loads((job / trial / "config.json").read_text())["task"]["path"])
    for base in (ROOT, *job.resolve().parents):
        if (base / relative / "task.toml").is_file():
            return base / relative
    return None


def row_for(trial, scored):
    pred, init = scored.get("prediction"), scored.get("init")
    row = {"sample": trial["sample"], "subset": subset_of(trial["sample"]), "trial": trial["trial"],
           "job": trial["job"], "replayed": pred is not None}
    for part in PARTS:
        f = (pred or {}).get(part, {}).get("f005", 0.0)
        f_init = (init or {}).get(part, {}).get("f005")
        row[f"{part}_f005"] = f
        row[f"{part}_init_f005"] = f_init
        row[f"{part}_gain"] = gain(f, f_init)
    row["face_normal_deg"] = (pred or {}).get("face", {}).get("normal_deg")
    row["global_f005"] = (pred or {}).get("global", {}).get("f005", 0.0)
    return row


def summarise(agent, subset, rows):
    out = {"agent": agent, "subset": subset, "n": len(rows), "replayed": sum(r["replayed"] for r in rows),
           "face_f005": mean(r["face_f005"] for r in rows), "face_gain": mean(r["face_gain"] for r in rows),
           "face_init_f005": mean(r["face_init_f005"] for r in rows),
           "face_normal_deg": mean(r["face_normal_deg"] for r in rows)}
    out.update({f"{part}_f005": mean(r[f"{part}_f005"] for r in rows) for part in REGIONS})
    return out


def fmt(value, digits=3, signed=False):
    if value is None:
        return "—"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def markdown(table):
    head = ("| Agent | Subset | N | Replayed | Face F@0.5% | Init face F@0.5% | Face gain | "
            + " | ".join(REGIONS) + " | Face normal (°) |")
    lines = [head, "|" + "---|" * 2 + "---:|" * (head.count("|") - 3)]
    for s in table:
        lines.append(f"| {s['agent']} | {s['subset']} | {s['n']} | {s['replayed']} | {fmt(s['face_f005'])} "
                     f"| {fmt(s['face_init_f005'])} | {fmt(s['face_gain'], signed=True)} | "
                     + " | ".join(fmt(s[f'{part}_f005']) for part in REGIONS)
                     + f" | {fmt(s['face_normal_deg'], 1)} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("jobs", type=Path, nargs="+")
    parser.add_argument("--data", type=Path, default=ROOT / "data", help="`fetch --with-private` output")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4))
    args = parser.parse_args()

    best = pick(load_trials([j for j in args.jobs if j.is_dir()], ROOT / "jobs/gateway"))
    trials = [t for _, t in sorted(best.items()) if t["rewards"] is not None]
    tasks = []
    for t in trials:
        job = next(job for job in args.jobs if job.name == t["job"])
        verifier = job / t["trial"] / "verifier"
        mesh = verifier / "replay/evaluation_mesh.npz"
        task = task_dir(job, t["trial"])
        init = task / "tests/gt/init_mesh.npz" if task else None
        if init is None or not init.is_file():
            init = verifier / "init_replay/evaluation_mesh.npz"
        tasks.append((t["sample"], args.data / "private" / t["sample"],
                      mesh if mesh.is_file() else None, init if init.is_file() else None))
    with ProcessPoolExecutor(args.workers) as pool:
        scored = list(pool.map(score, tasks, chunksize=1))

    agents = {}
    for t, s in zip(trials, scored):
        agents.setdefault(t["agent"], []).append(row_for(t, s))
    order = [name for _, name in SUBSETS] + ["other"]
    table = [summarise(agent, subset, [r for r in rows if r["subset"] == subset])
             for agent, rows in agents.items() for subset in order if any(r["subset"] == subset for r in rows)]
    text = markdown(table) if table else "no verified trials"
    print(text)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        for agent, rows in agents.items():
            (args.out / agent).mkdir(exist_ok=True)
            (args.out / agent / "face_scores.json").write_text(json.dumps(rows, indent=2) + "\n")
        (args.out / "summary.json").write_text(json.dumps({"regions": list(REGIONS), "table": table}, indent=2) + "\n")
        (args.out / "summary.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
