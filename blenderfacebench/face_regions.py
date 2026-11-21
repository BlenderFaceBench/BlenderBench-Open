"""Face-part F-scores: brow/eyes, nose, mouth, jaw and ears, in the canonical frame.

Regions are boxes in the coordinate system already used for scoring (subject right +X,
face toward -Y, up +Z, crown at z=+1, chin at z=-1), derived per ground truth from its
five annotated landmarks (gt.json, mapped by the stored source-to-canonical matrix);
mouth and jaw depth limits are read off the ground-truth surface so a protruding nose
does not swallow the lips. Nothing is aligned.

A predicted point is not labelled on its own: it is assigned to the region of its nearest
ground-truth sample, which keeps a shifted nose in the nose bin instead of quietly
re-registering the part. Samples, seeds and thresholds are those of
geometry.evaluate_mesh (100k area samples, strict `<` on the diagonal-normalised
distance), so the "global" block reproduces the whole-head F-score.
"""
import json
from pathlib import Path

import numpy as np

from .geometry import load_mesh
from .nearest import KDTree
from .surface import clip_roi, sample_surface, seed_for

# 0 is everything else (cranium, neck, cheeks). Face is the union of 1..5.
REGIONS = ("brow_eyes", "nose", "mouth", "jaw", "ears")
REGION_ID = {name: i + 1 for i, name in enumerate(REGIONS)}


def canonical_landmarks(gt_json: Path) -> dict:
    gt = json.loads(Path(gt_json).read_text())
    matrix = np.asarray(gt["canonicalization"]["source_to_canonical"], dtype=float)
    raw = gt["canonicalization"]["landmarks"]
    out = {}
    for name, point in raw.items():
        out[name] = (matrix @ np.array([*point, 1.0], dtype=float))[:3]
    return out


def anchors_from_surface(vertices: np.ndarray, landmarks: dict) -> dict:
    """Thresholds for one ground-truth head. `vertices` are already ROI-clipped."""
    left = np.asarray(landmarks["left_eye_outer"], dtype=float)
    right = np.asarray(landmarks["right_eye_outer"], dtype=float)
    iod = float(np.linalg.norm(right - left))
    if not np.isfinite(iod) or iod < 1e-4:
        raise ValueError("Degenerate eye landmarks")
    xmid = float(0.5 * (left[0] + right[0]))
    zeye = float(0.5 * (left[2] + right[2]))
    yeye = float(0.5 * (left[1] + right[1]))
    xeye = float(max(abs(left[0] - xmid), abs(right[0] - xmid)))
    annotated = np.asarray(landmarks["nose_tip"], dtype=float)
    # MPFB's stored nose index sits on the brow. Every other source has the
    # tip below the eyes; fall back to the most anterior midface vertex.
    if -0.85 < annotated[2] < zeye - 0.12:
        nose_z, nose_y = float(annotated[2]), float(annotated[1])
        nose_source = "annotation"
    else:
        band = vertices[
            (np.abs(vertices[:, 0] - xmid) < 0.14 * iod)
            & (vertices[:, 2] < zeye - 0.18)
            & (vertices[:, 2] > max(-0.85, zeye - 0.62))
        ]
        if len(band) == 0:
            raise ValueError("No anterior midface vertex for the nose")
        tip = band[int(np.argmin(band[:, 1]))]
        nose_z, nose_y = float(tip[2]), float(tip[1])
        nose_source = "anterior"
    mouth_hi = nose_z - 0.02 * iod
    mouth_lo = max(nose_z - 0.36 * iod, nose_z + 0.38 * (-1.0 - nose_z))
    if mouth_hi - mouth_lo < 0.05:
        mouth_lo = mouth_hi - 0.07
    mouth_half_width = 0.50 * iod
    mouth_column = (
        (np.abs(vertices[:, 0] - xmid) < mouth_half_width)
        & (vertices[:, 2] > mouth_lo)
        & (vertices[:, 2] < mouth_hi)
        & (vertices[:, 1] < nose_y + 0.35)
    )
    if int(mouth_column.sum()) >= 12:
        mouth_y = float(np.quantile(vertices[mouth_column, 1], 0.15) + 0.06)
    else:
        mouth_y = nose_y + 0.18
    jaw_hi = mouth_lo
    jaw_lo = max(-1.0, mouth_lo - 0.28)
    jaw_column = (
        (np.abs(vertices[:, 0] - xmid) < max(xeye, 0.45 * iod))
        & (vertices[:, 2] > jaw_lo)
        & (vertices[:, 2] <= jaw_hi)
        & (vertices[:, 1] < 0.2)
    )
    if int(jaw_column.sum()) >= 12:
        jaw_y = float(np.quantile(vertices[jaw_column, 1], 0.12) + 0.08)
    else:
        jaw_y = nose_y + 0.30
    return {
        "iod": iod, "xmid": xmid, "zeye": zeye, "yeye": yeye, "xeye": xeye,
        "nose_z": nose_z, "nose_y": nose_y, "nose_source": nose_source,
        "mouth_hi": float(mouth_hi), "mouth_lo": float(mouth_lo), "mouth_y": float(mouth_y),
        "mouth_half_width": float(mouth_half_width),
        "jaw_hi": float(jaw_hi), "jaw_lo": float(jaw_lo), "jaw_y": float(jaw_y),
    }


def label_points(points: np.ndarray, anchors: dict) -> np.ndarray:
    """Integer labels aligned with REGIONS. 0 is outside the face parts."""
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    iod, xmid = anchors["iod"], anchors["xmid"]
    zeye, yeye, xeye = anchors["zeye"], anchors["yeye"], anchors["xeye"]
    nose_z, nose_y = anchors["nose_z"], anchors["nose_y"]
    lateral = np.abs(x - xmid)
    labels = np.zeros(len(points), dtype=np.int8)
    ears = (
        (lateral > xeye + 0.22 * iod)
        & (y > yeye + 0.06)
        & (z > zeye - 0.50 * iod)
        & (z < zeye + 0.38 * iod)
        & (y < yeye + 0.85 * iod)
    )
    nose = (
        (lateral < 0.20 * iod)
        & (z > nose_z - 0.04 * iod)
        & (z < min(zeye - 0.015, nose_z + 0.55 * iod))
        & (y < nose_y + 0.16 * iod)
    )
    # Keep the nose bridge out of the brow box.
    brow = (
        (lateral < xeye + 0.02)
        & (z > zeye - 0.10 * iod)
        & (z < zeye + 0.22 * iod)
        & (y < yeye + 0.14 * iod)
        & ~((lateral < 0.12 * iod) & (z < zeye - 0.02))
    )
    mouth = (
        (lateral < anchors["mouth_half_width"])
        & (z > anchors["mouth_lo"])
        & (z < anchors["mouth_hi"])
        & (y < anchors["mouth_y"])
        & (y > nose_y - 0.05)
    )
    jaw = (
        (lateral < max(xeye, 0.46 * iod))
        & (z > anchors["jaw_lo"])
        & (z <= anchors["jaw_hi"])
        & (y < anchors["jaw_y"])
    )
    labels[ears] = REGION_ID["ears"]
    labels[brow] = REGION_ID["brow_eyes"]
    labels[nose] = REGION_ID["nose"]
    labels[jaw] = REGION_ID["jaw"]
    labels[mouth] = REGION_ID["mouth"]
    return labels


def _fscore(precision: float, recall: float) -> float:
    total = precision + recall
    return 2.0 * precision * recall / total if total else 0.0


def _pack(pred_dist, gt_dist, pred_angle, gt_angle, gt_mask, pred_mask, diagonal):
    if not np.any(gt_mask):
        return None
    gt_norm = gt_dist[gt_mask] / diagonal
    recall = float((gt_norm < 0.005).mean())
    recall_02 = float((gt_norm < 0.02).mean())
    n_pred = int(np.count_nonzero(pred_mask))
    if n_pred:
        pred_norm = pred_dist[pred_mask] / diagonal
        precision = float((pred_norm < 0.005).mean())
        precision_02 = float((pred_norm < 0.02).mean())
        normal = float(0.5 * (gt_angle[gt_mask].mean() + pred_angle[pred_mask].mean()))
    else:
        precision = precision_02 = 0.0
        normal = float(gt_angle[gt_mask].mean())
    return {
        "f005": _fscore(precision, recall),
        "f02": _fscore(precision_02, recall_02),
        "precision": precision,
        "recall": recall,
        "normal_deg": normal,
        "n_gt": int(np.count_nonzero(gt_mask)),
        "n_pred": n_pred,
    }


def score_regions(pred_points, pred_normals, gt_points, gt_normals, gt_labels, diagonal):
    """Bidirectional nearest neighbours, then one F-score per part.

    Precision for a part counts predicted samples whose nearest ground-truth
    sample lies in that part. Recall counts ground-truth samples in the part.
    Normal error is the mean angle between those pairs, with the sign removed
    so a globally flipped shell is not mistaken for a crease.
    """
    if diagonal <= 0 or not np.isfinite(diagonal):
        raise ValueError("Invalid GT diagonal")
    pred_dist, pred_nn = KDTree(gt_points).query(pred_points)
    gt_dist, gt_nn = KDTree(pred_points).query(gt_points)
    pred_dot = np.clip(np.abs((pred_normals * gt_normals[pred_nn]).sum(axis=1)), 0.0, 1.0)
    gt_dot = np.clip(np.abs((gt_normals * pred_normals[gt_nn]).sum(axis=1)), 0.0, 1.0)
    pred_angle = np.degrees(np.arccos(pred_dot))
    gt_angle = np.degrees(np.arccos(gt_dot))
    labels = np.asarray(gt_labels)
    assigned = labels[pred_nn]
    out = {
        "global": _pack(
            pred_dist, gt_dist, pred_angle, gt_angle,
            np.ones(len(gt_points), dtype=bool), np.ones(len(pred_points), dtype=bool), diagonal,
        )
    }
    for index, name in enumerate(REGIONS, start=1):
        out[name] = _pack(
            pred_dist, gt_dist, pred_angle, gt_angle, labels == index, assigned == index, diagonal,
        )
    out["face"] = _pack(
        pred_dist, gt_dist, pred_angle, gt_angle, labels > 0, assigned > 0, diagonal,
    )
    return out


def prepare_ground_truth(private_dir: Path, sample_id: str, count=100000, roi_min_z=-1.05) -> dict:
    """Samples, normals and region labels of one ground truth (<data>/private/<sample_id>)."""
    private_dir = Path(private_dir)
    gt = json.loads((private_dir / "gt.json").read_text())
    vertices, faces = load_mesh(private_dir / gt["evaluation"]["mesh"])
    vertices, faces, _ = clip_roi(vertices, faces, roi_min_z)
    anchors = anchors_from_surface(vertices, canonical_landmarks(private_dir / "gt.json"))
    points, normals, _ = sample_surface(vertices, faces, count, seed_for(sample_id))
    return {"points": points, "normals": normals, "labels": label_points(points, anchors),
            "diagonal": float(np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0))), "anchors": anchors}


def score_mesh(mesh: Path, sample_id: str, prepared: dict, count=100000, roi_min_z=-1.05) -> dict:
    """Region scores of a predicted mesh (.npz with vertices/faces) against prepare_ground_truth()."""
    vertices, faces = load_mesh(mesh)
    vertices, faces, _ = clip_roi(vertices, faces, roi_min_z)
    points, normals, _ = sample_surface(vertices, faces, count, seed_for(sample_id))
    return score_regions(points, normals, prepared["points"], prepared["normals"], prepared["labels"],
                         prepared["diagonal"])
