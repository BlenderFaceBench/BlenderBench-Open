"""BlenderFaceBench on the Hugging Face Hub.

The dataset repo stores each sample as `<subset>/<sample_id>/{public,private,source}`
plus a top-level `manifest.json` with the SHA256 of every file. `fetch` downloads a
pinned revision and links it into the local layout the task builder reads:

    <dest>/public/<sample_id>/     task.json, references/view_000.png   (what the agent sees)
    <dest>/private/<sample_id>/    gt.json, gt.blend, evaluation_mesh.npz, ...  (verifier only)
    <dest>/hub.json                repo, revision, commit and the fetched sample ids

Agents only ever need `public/`. Pass `private=True` on the machine that grades.
"""
from pathlib import Path
import hashlib
import json
import os

DEFAULT_REPO = "VectorZhao/BlenderFaceBench"
DEFAULT_REVISION = "v1.2"
SUBSETS = ("ict", "facescape", "flame", "mpfb")
PRIVATE_FILES = ("gt.json", "gt.blend", "evaluation_mesh.npz", "passes.npz", "metadata.json",
                 "references/*.png", "novel_views/*.png")
SOURCE_FILES = ("annotation.json", "provenance.json")


def subset_of(sample_id: str) -> str:
    if sample_id.startswith("ict_"):
        return "ict"
    if sample_id.startswith("fs_"):
        return "facescape"
    if sample_id.startswith("flame_"):
        return "flame"
    if sample_id.startswith("mpfb_"):
        return "mpfb"
    raise ValueError(f"No BlenderFaceBench subset for {sample_id}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _repo(repo, revision):
    return (repo or os.environ.get("BFB_HF_REPO", DEFAULT_REPO),
            revision or os.environ.get("BFB_HF_REVISION", DEFAULT_REVISION))


def load_manifest(repo=None, revision=None, token=None) -> dict:
    from huggingface_hub import hf_hub_download
    repo, revision = _repo(repo, revision)
    path = hf_hub_download(repo, "manifest.json", repo_type="dataset", revision=revision, token=token)
    return json.loads(Path(path).read_text())


def select(manifest: dict, subsets=None, samples=None) -> list[str]:
    wanted = set(subsets or manifest["subsets"])
    unknown = wanted - set(manifest["subsets"])
    if unknown:
        raise ValueError(f"Unknown subsets {sorted(unknown)}; available {sorted(manifest['subsets'])}")
    ids = [s for name in manifest["subsets"] if name in wanted for s in manifest["subsets"][name]]
    if samples:
        missing = set(samples) - set(ids)
        if missing:
            raise ValueError(f"Samples not in the selected subsets: {sorted(missing)}")
        ids = [s for s in ids if s in set(samples)]
    return ids


def _link(target: Path, link: Path):
    """Point link at target with a relative symlink, so the data directory can be moved."""
    if link.is_symlink():
        link.unlink()
    elif link.exists():
        raise ValueError(f"{link} exists and is not a hub link; use an empty data directory")
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(os.path.relpath(target.resolve(), link.parent.resolve()), target_is_directory=True)


def fetch(dest: Path, repo=None, revision=None, subsets=None, samples=None,
          private=False, token=None, verify=True) -> dict:
    """Download a pinned revision and link it under dest/public and dest/private.

    Files are materialised under dest/.hub/<commit> (plain files, not links into the HF
    cache) and checked against the manifest's SHA256.
    """
    from huggingface_hub import HfApi, snapshot_download
    repo, revision = _repo(repo, revision)
    commit = HfApi(token=token).repo_info(repo, repo_type="dataset", revision=revision).sha
    manifest = load_manifest(repo, commit, token)
    ids = select(manifest, subsets, samples)
    parts = ("public", "source", "private") if private else ("public", "source")
    patterns = ["manifest.json"] + [f"{subset_of(s)}/{s}/{part}/**" for s in ids for part in parts]
    local = Path(dest) / ".hub" / commit

    def mismatches():
        bad = []
        for sample in ids:
            for rel, digest in manifest["samples"][sample]["files"].items():
                path = local / subset_of(sample) / sample / rel
                if rel.split("/", 1)[0] in parts and (not path.is_file() or (verify and sha256(path) != digest)):
                    bad.append(f"{sample}/{rel}")
        return bad

    # The Hub rate-limits per-file requests (1000 per 5 minutes), so skip the
    # download entirely when this commit is already materialised and checks out.
    if mismatches():
        snapshot_download(repo, repo_type="dataset", revision=commit, allow_patterns=patterns,
                          token=token, local_dir=local)
        bad = mismatches()
        if bad:
            raise ValueError(f"SHA256 mismatch or missing file for {bad[0]} ({len(bad)} total)")
    dest = Path(dest)
    for sample in ids:
        for part in parts:
            if part != "source":
                _link(local / subset_of(sample) / sample / part, dest / part / sample)
    info = {"repo": repo, "revision": revision, "commit": commit, "version": manifest["version"],
            "private": private, "samples": ids}
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "hub.json").write_text(json.dumps(info, indent=2) + "\n")
    return info
