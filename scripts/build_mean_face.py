#!/usr/bin/env python3
"""Build the ICT mean faces that the `easy` split (init = mean face) starts from.

    git clone https://github.com/USC-ICT/ICT-FaceKit third_party/ICT-FaceKit
    python scripts/build_mean_face.py --facekit third_party/ICT-FaceKit --data data

The ground-truth `evaluation_mesh.npz` files cannot be averaged: `canonical_mesh` sorts
vertices by coordinate, so index i is a different anatomical point on each identity. The
mean is therefore rebuilt from ICT-FaceKit with the identity weights of
configs/ict_manifest.json:

    shape = neutral + sum_m weights[m] * identity_delta[m]
    canonical = shape[head_index] @ R.T + t

and averaged with the target identity left out (`mean_loo` in the reference lines).

For a non-ICT sample (FaceScape, FLAME, MPFB) there is nothing to leave out: the subject is
not one of the 100 ICT identities, so the mean of all 100 is already independent of the
target. Those samples get the mean of all identities.

Emits, per sample:
    <out>/<sample>/init_solution.py   a self-contained bpy script (the agent's start)
    <out>/<sample>/init_mesh.npz      the same mesh, for the verifier's baseline score
    <out>/manifest.json               provenance, sha256, vertex/face counts
"""
from pathlib import Path
import argparse
import base64
import hashlib
import io
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from blenderfacebench.canonical import canonical_transform  # noqa: E402

HEAD_MATERIALS = ("M_Face", "M_BackHead")
UP_AXIS = 1
IBUG = {"chin": 8, "nose_tip": 30, "eye_outer_a": 36, "eye_outer_b": 45}


def read_obj(path):
    """Vertices and per-material polygon groups of an ICT .obj."""
    verts, groups, current = [], {}, None
    for line in path.read_text().splitlines():
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("usemtl "):
            current = line.split(None, 1)[1].strip()
            groups.setdefault(current, [])
        elif line.startswith("f "):
            groups[current].append([int(t.split("/")[0]) - 1 for t in line.split()[1:]])
    return np.array(verts), groups


def head_topology(model: Path):
    """Vertex subset and remapped polygons for the head surface materials."""
    verts, groups = read_obj(model / "generic_neutral_mesh.obj")
    missing = [m for m in HEAD_MATERIALS if m not in groups]
    if missing:
        raise SystemExit(f"materials absent from the neutral mesh: {missing}")
    polygons = [f for name in HEAD_MATERIALS for f in groups[name]]
    used = sorted({v for f in polygons for v in f})
    remap = {old: new for new, old in enumerate(used)}
    return verts, np.array(used), [[remap[v] for v in f] for f in polygons]


def triangulate(polygons) -> np.ndarray:
    return np.array([(p[0], p[k], p[k + 1]) for p in polygons for k in range(1, len(p) - 1)],
                    dtype=np.int64)


def landmarks_for(shape, head_index, landmark_verts):
    """ICT's own iBUG landmarks, with the crown as the topmost head vertex.

    The eye labels are chosen so the canonical frame's nose-direction check passes,
    rather than reflecting the frame.
    """
    head = shape[head_index]
    base = {"crown": head[int(np.argmax(head[:, UP_AXIS]))].tolist(),
            "chin": shape[landmark_verts[IBUG["chin"]]].tolist(),
            "nose_tip": shape[landmark_verts[IBUG["nose_tip"]]].tolist()}
    a = shape[landmark_verts[IBUG["eye_outer_a"]]]
    b = shape[landmark_verts[IBUG["eye_outer_b"]]]
    for right, left in ((b, a), (a, b)):
        marks = {**base, "left_eye_outer": left.tolist(), "right_eye_outer": right.tolist()}
        try:
            canonical_transform(marks)
        except ValueError:
            continue
        return marks
    raise RuntimeError("neither eye labelling satisfies the nose-direction check")


INIT_SCRIPT = '''\
"""Starting point for {sample}: the ICT mean face ({variant}), in the canonical frame.

This is a complete, self-contained bpy script. It builds {described} from an empty
factory scene, so it already sits on the target surface's scale and pose. Rewrite it
to move this head toward the subject in the reference image; whatever is in this file
when the session ends is the answer.
"""
import base64
import io

import bpy
import numpy as np

DATA = """
{data}
"""

with np.load(io.BytesIO(base64.b64decode(DATA)), allow_pickle=False) as npz:
    vertices, faces = npz["vertices"], npz["faces"]
mesh = bpy.data.meshes.new("mean_face")
mesh.vertices.add(len(vertices))
mesh.vertices.foreach_set("co", vertices.astype(np.float32).ravel())
mesh.loops.add(faces.size)
mesh.loops.foreach_set("vertex_index", faces.astype(np.int32).ravel())
mesh.polygons.add(len(faces))
mesh.polygons.foreach_set("loop_start", np.arange(0, faces.size, 3, dtype=np.int32))
mesh.polygons.foreach_set("loop_total", np.full(len(faces), 3, dtype=np.int32))
mesh.update()
bpy.context.scene.collection.objects.link(bpy.data.objects.new("mean_face", mesh))
'''


def encode(vertices, faces) -> tuple[str, str]:
    buffer = io.BytesIO()
    np.savez(buffer, vertices=np.asarray(vertices, np.float64), faces=np.asarray(faces, np.int64))
    raw = buffer.getvalue()
    return base64.b64encode(raw).decode("ascii"), hashlib.sha256(raw).hexdigest()


def wrap(text, width=100):
    return "\n".join(text[i:i + width] for i in range(0, len(text), width))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--facekit", type=Path, required=True, help="a clone of github.com/USC-ICT/ICT-FaceKit")
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs" / "ict_manifest.json")
    parser.add_argument("--data", type=Path, help="`fetch` output; builds a start for every sample in its hub.json")
    parser.add_argument("--out", type=Path, default=ROOT / "init-mean-face")
    parser.add_argument("--samples", nargs="*", help="default: the samples of --data, else every ICT sample")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    samples = manifest["samples"]
    if args.samples:
        ids = args.samples
    elif args.data:
        ids = json.loads((args.data / "hub.json").read_text())["samples"]
    else:
        ids = sorted(samples)
    if not (args.facekit / "FaceXModel" / "generic_neutral_mesh.obj").is_file():
        sys.exit(f"{args.facekit}/FaceXModel/generic_neutral_mesh.obj not found; is --facekit an ICT-FaceKit clone?")
    model = args.facekit / "FaceXModel"
    neutral, head_index, polygons = head_topology(model)
    faces = triangulate(polygons)
    n_weights = len(samples[ids[0]]["weights"])

    # Identity deltas are the same for every sample; read them once.
    deltas = np.stack([read_obj(model / f"identity{i:03d}.obj")[0] - neutral for i in range(n_weights)])
    print(f"{neutral.shape[0]} neutral vertices, {len(faces)} triangles, {n_weights} identity modes")

    # Canonicalised head shape of every identity, in manifest order.
    shapes, names = [], []
    for sample in sorted(samples):
        shape = neutral + np.einsum("m,mvc->vc", np.array(samples[sample]["weights"]), deltas)
        marks = landmarks_for(shape, head_index, json.loads(
            (model / "vertex_indices.json").read_text())["idx_to_landmark_verts"])
        transform = canonical_transform(marks)
        head = shape[head_index]
        shapes.append(head @ transform[:3, :3].T + transform[:3, 3])
        names.append(sample)
    canonical = np.stack(shapes)
    total = canonical.sum(axis=0)
    print(f"{len(names)} identities canonicalised; diagonal "
          f"{np.linalg.norm(canonical[0].max(0) - canonical[0].min(0)):.4f}")

    index = {name: i for i, name in enumerate(names)}
    args.out.mkdir(parents=True, exist_ok=True)
    entries = {}
    for sample in ids:
        if sample in index:
            # Leave the target out, so the starting mesh carries no information about it.
            n = index[sample]
            mean = (total - canonical[n]) / (len(names) - 1)
            variant, described = "leave-one-out", f"the average of the other {len(names) - 1} ICT identities"
            source = f"leave-one-out mean of the other {len(names) - 1} ICT identities"
        elif sample.startswith("ict_"):
            sys.exit(f"{sample} looks like an ICT sample but is not in {args.manifest}")
        else:
            # Not an ICT identity at all, so the full mean is already target-independent.
            mean = total / len(names)
            variant, described = "all identities", f"the average of all {len(names)} ICT identities"
            source = f"mean of all {len(names)} ICT identities (target is not an ICT identity)"
        data, digest = encode(mean, faces)
        target = args.out / sample
        target.mkdir(parents=True, exist_ok=True)
        (target / "init_solution.py").write_text(
            INIT_SCRIPT.format(sample=sample, variant=variant, described=described, data=wrap(data)))
        np.savez(target / "init_mesh.npz", vertices=np.asarray(mean, np.float64), faces=faces)
        entries[sample] = {"sha256": digest, "vertices": int(mean.shape[0]), "triangles": int(faces.shape[0]),
                           "variant": variant, "source": source, "n_identities": len(names)}
        print(f"  {sample:12} {variant:14} diag={np.linalg.norm(mean.max(0) - mean.min(0)):.4f}  sha={digest[:16]}")

    (args.out / "manifest.json").write_text(json.dumps({
        "kind": "ict_mean_face_loo", "facekit": "https://github.com/USC-ICT/ICT-FaceKit",
        "manifest": args.manifest.name,
        "weight_scale": manifest.get("weight_scale"), "head_materials": list(HEAD_MATERIALS),
        "identity_vertices": int(neutral.shape[0]), "samples": entries}, indent=2) + "\n")
    print(f"{len(ids)} init meshes -> {args.out}")


if __name__ == "__main__":
    main()
