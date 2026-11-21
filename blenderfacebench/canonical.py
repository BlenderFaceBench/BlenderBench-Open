"""The canonical head frame: +X subject right, +Z up, -Y forward, crown-to-chin height 2."""
import numpy as np

LANDMARKS = ("crown", "chin", "nose_tip", "left_eye_outer", "right_eye_outer")


def canonical_transform(landmarks):
    """4x4 similarity that maps five head landmarks into the canonical frame.

    Z points from chin to crown, X along the eye line (orthogonalised against Z), and the
    nose must end up on the -Y side; a mislabeled annotation is rejected rather than
    silently reflected. Crown-to-chin is scaled to 2 and its midpoint moved to the origin.
    """
    def unit(x):
        length = np.linalg.norm(x)
        if not np.isfinite(length) or length < 1e-8:
            raise ValueError("Degenerate landmarks")
        return x/length
    crown, chin, nose, left, right = [np.asarray(landmarks[k], float) for k in LANDMARKS]
    if any(p.shape != (3,) or not np.isfinite(p).all() for p in (crown, chin, nose, left, right)):
        raise ValueError("Invalid landmarks")
    z = unit(crown-chin)
    eye = right-left
    x = unit(eye-np.dot(eye, z)*z)
    y = unit(np.cross(z, x))
    center = (crown+chin)/2
    if np.dot(nose-center, y) >= -1e-8:
        raise ValueError("Nose must face -Y; check subject-left/right landmark labels")
    rotation = np.stack((x, y, z))
    transform = np.eye(4)
    transform[:3, :3] = rotation * (2/np.linalg.norm(crown-chin))
    transform[:3, 3] = -transform[:3, :3] @ center
    return transform
