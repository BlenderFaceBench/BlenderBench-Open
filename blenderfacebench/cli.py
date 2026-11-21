"""Command line: python -m blenderfacebench {fetch,list,score} ..."""
from pathlib import Path
import argparse
import json

from . import hub


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m blenderfacebench", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in (("fetch", "download a pinned dataset revision"), ("list", "list the samples of a revision")):
        op = sub.add_parser(name, help=text)
        op.add_argument("--repo", help=f"dataset repo (default $BFB_HF_REPO or {hub.DEFAULT_REPO})")
        op.add_argument("--revision", help=f"tag, branch or commit (default $BFB_HF_REVISION or {hub.DEFAULT_REVISION})")
        op.add_argument("--subset", action="append", choices=hub.SUBSETS, help="repeatable; default all")
        op.add_argument("--sample", action="append", help="repeatable; default all samples of the subsets")
    sub.choices["fetch"].add_argument("--dest", type=Path, required=True,
                                      help="directory that receives public/<id> (and private/<id>)")
    sub.choices["fetch"].add_argument("--with-private", action="store_true",
                                      help="also fetch the ground truth; needed to build gradable tasks")
    score = sub.add_parser("score", help="score a mesh (.npz with vertices/faces) against a sample's ground truth")
    score.add_argument("prediction", type=Path, help="npz with float vertices (N,3) and int faces (M,3), canonical frame")
    score.add_argument("private_dir", type=Path, help="<data>/private/<sample_id>")
    args = parser.parse_args(argv)

    if args.command == "fetch":
        info = hub.fetch(args.dest, args.repo, args.revision, args.subset, args.sample, private=args.with_private)
        print(json.dumps({k: v for k, v in info.items() if k != "samples"} | {"count": len(info["samples"])}, indent=2))
    elif args.command == "list":
        manifest = hub.load_manifest(args.repo, args.revision)
        ids = hub.select(manifest, args.subset, args.sample)
        print(json.dumps({"version": manifest["version"], "count": len(ids), "samples": ids}, indent=2))
    elif args.command == "score":
        from .geometry import evaluate_mesh
        gt = json.loads((args.private_dir / "gt.json").read_text())
        result = evaluate_mesh(args.prediction, args.private_dir / gt["evaluation"]["mesh"], gt["sample_id"],
                               gt["evaluation"].get("surface_samples", 100000), gt["evaluation"]["roi_min_z"])
        print(json.dumps(result, indent=2))
    return 0
