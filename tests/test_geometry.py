"""Surface metrics on small synthetic meshes (no Blender, no data)."""
import numpy as np
import pytest

from blenderfacebench.canonical import canonical_transform
from blenderfacebench.geometry import evaluate_mesh
from blenderfacebench.surface import canonical_mesh, clip_roi, seed_for


def sphere(radius=1.0, rings=24, segments=48):
    """A UV sphere as a triangle mesh."""
    vertices = [[0, 0, radius]]
    for i in range(1, rings):
        theta = np.pi * i / rings
        for j in range(segments):
            phi = 2 * np.pi * j / segments
            vertices.append([radius * np.sin(theta) * np.cos(phi), radius * np.sin(theta) * np.sin(phi),
                             radius * np.cos(theta)])
    vertices.append([0, 0, -radius])
    faces = [[0, 1 + j, 1 + (j + 1) % segments] for j in range(segments)]
    for i in range(rings - 2):
        a, b = 1 + i * segments, 1 + (i + 1) * segments
        for j in range(segments):
            k = (j + 1) % segments
            faces += [[a + j, b + j, b + k], [a + j, b + k, a + k]]
    last = len(vertices) - 1
    faces += [[1 + (rings - 2) * segments + j, last, 1 + (rings - 2) * segments + (j + 1) % segments]
              for j in range(segments)]
    return np.array(vertices, float), np.array(faces, np.int64)


def save(path, vertices, faces):
    np.savez(path, vertices=vertices, faces=faces)
    return path


def test_identical_mesh_scores_one_and_moved_mesh_less(tmp_path):
    v, f = sphere()
    gt = save(tmp_path / "gt.npz", v, f)
    same = evaluate_mesh(save(tmp_path / "same.npz", v, f), gt, "ict_000", count=20000)
    assert same["f@0.005"]["fscore"] == 1.0 and same["chamfer_l2"] == 0.0
    moved = evaluate_mesh(save(tmp_path / "moved.npz", v + [0.0, 0.05, 0.0], f), gt, "ict_000", count=20000)
    assert moved["f@0.005"]["fscore"] < 0.5 < moved["f@0.05"]["fscore"]
    assert moved["chamfer_l2"] > 0


def test_sampling_is_deterministic_and_seeded_by_sample():
    assert seed_for("ict_000") == seed_for("ict_000") != seed_for("ict_001")


def test_roi_clip_and_canonical_indexing():
    v, f = sphere()
    cv, cf, outside = clip_roi(v, f, -0.5)
    assert cv[:, 2].min() >= -0.5 - 1e-12 and 0.1 < outside < 0.4
    shuffled = np.random.default_rng(0).permutation(len(f))
    a, b = canonical_mesh(v, f), canonical_mesh(v, np.roll(f[shuffled], 1, axis=1))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_canonical_transform():
    marks = {"crown": [0, 0, 3], "chin": [0, 0, 1], "nose_tip": [0, -1, 2],
             "left_eye_outer": [-1, 0, 2.5], "right_eye_outer": [1, 0, 2.5]}
    m = canonical_transform(marks)
    apply = lambda p: m[:3, :3] @ np.asarray(p, float) + m[:3, 3]
    assert np.allclose(apply(marks["crown"]), [0, 0, 1]) and np.allclose(apply(marks["chin"]), [0, 0, -1])
    assert apply(marks["nose_tip"])[1] < 0 and apply(marks["right_eye_outer"])[0] > 0
    with pytest.raises(ValueError):
        canonical_transform({**marks, "left_eye_outer": marks["right_eye_outer"], "right_eye_outer": marks["left_eye_outer"]})


def test_face_regions_identity_scores_one():
    from blenderfacebench.face_regions import REGIONS, score_regions
    v, f = sphere()
    from blenderfacebench.surface import sample_surface
    points, normals, _ = sample_surface(v, f, 5000, seed_for("ict_000"))
    labels = (np.arange(len(points)) % (len(REGIONS) + 1)).astype(np.int8)
    scores = score_regions(points, normals, points, normals, labels, 3.0)
    assert scores["global"]["f005"] == 1.0 and scores["face"]["f005"] == 1.0
    assert all(scores[name]["f005"] == 1.0 and scores[name]["normal_deg"] < 1e-3 for name in REGIONS)
    moved = score_regions(points + [0, 0.2, 0], normals, points, normals, labels, 3.0)
    assert moved["face"]["f005"] < 0.5
