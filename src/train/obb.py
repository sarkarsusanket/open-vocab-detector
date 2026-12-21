"""Oriented-rectangle (OBB) helpers — the 3-corner representation.

A tilted rectangle is represented by its **three consecutive corners**
``(p0, p1, p2)`` of size (3, 2); the fourth corner is implied:
``p3 = p0 + p2 - p1``. This is the head output format (6 numbers) and the
target format everywhere (datasets, losses, eval).

Canonical ordering (so predicted and GT corners correspond 1:1 in the L1 loss,
and the representation is unique per rectangle):

  * ``p0`` = the corner with the lexicographically smallest ``(x, y)``
  * the remaining corners follow in the cyclic order of the rectangle,
    with the direction fixed so the (signed) shoelace area is positive.

``poly_to_obb3`` reduces a polygon (the dataset's per-object contours) to its
min-area rotated rectangle:

  * 4-point polygons that are already proper rectangles are used as-is
    (~88% of the data, pure numpy — no cv2 per call);
  * anything else (triangles, 5+ point contours, non-rectangular quads)
    goes through a convex-hull min-area-rect (scipy + numpy).

Axis-aligned boxes are a special case (their own min-area rectangle), so the
datav0 mask boxes work with the same representation.
"""
from __future__ import annotations

import numpy as np


def signed_area(c4: np.ndarray) -> float:
    """Shoelace signed area of (4,2) corners (cyclic order, either direction)."""
    c4 = np.asarray(c4, dtype=np.float64)
    x, y = c4[:, 0], c4[:, 1]
    return float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def canonical_rect(corners: np.ndarray) -> np.ndarray:
    """(4,2) rectangle corners in ANY cyclic order/direction -> canonical (4,2)."""
    c = np.asarray(corners, dtype=np.float64)
    i0 = int(np.lexsort((c[:, 1], c[:, 0]))[0])
    fwd = c[np.array([i0, (i0 + 1) % 4, (i0 + 2) % 4, (i0 + 3) % 4])]
    if signed_area(fwd) < 0:
        return c[np.array([i0, (i0 + 3) % 4, (i0 + 2) % 4, (i0 + 1) % 4])]
    return fwd


def obb3_to_4(p3: np.ndarray) -> np.ndarray:
    """(3,2) three corners -> (4,2) full rectangle."""
    p3 = np.asarray(p3, dtype=np.float64)
    return np.stack([p3[0], p3[1], p3[2], p3[0] + p3[2] - p3[1]])


def _is_rectangle(pts: np.ndarray, tol: float = 2.0) -> bool:
    """True if (4,2) points (any cyclic order) form a rectangle (within `tol` px)."""
    p = np.asarray(pts, dtype=np.float64)
    e = [p[(i + 1) % 4] - p[i] for i in range(4)]
    for i in range(4):
        # adjacent edges perpendicular, opposite edges parallel & equal length
        if abs(float(np.dot(e[i], e[(i + 1) % 4]))) > tol * (np.linalg.norm(e[i]) + 1e-9) * max(1.0, np.linalg.norm(e[(i + 1) % 4])):
            return False
        if np.linalg.norm(e[i] + e[(i + 2) % 4]) > tol:
            return False
    return True


def _min_area_rect(pts: np.ndarray) -> np.ndarray:
    """Min-area enclosing rectangle of (N>=3,2) points -> (4,2) corners (cyclic)."""
    from scipy.spatial import ConvexHull
    pts = np.asarray(pts, dtype=np.float64)
    if pts.shape[0] < 4:  # triangle: its min-area rect
        pass
    try:
        hull = ConvexHull(pts)
        hp = pts[hull.vertices]
    except Exception:
        hp = pts
    best_corners, best_area = None, np.inf
    n = len(hp)
    for i in range(n):
        v = hp[(i + 1) % n] - hp[i]
        nv = np.linalg.norm(v)
        if nv < 1e-12:
            continue
        v /= nv
        w = np.array([-v[1], v[0]])
        u = hp @ v
        s = hp @ w
        u0, u1, s0, s1 = u.min(), u.max(), s.min(), s.max()
        area = (u1 - u0) * (s1 - s0)
        if area < best_area:
            best_area = area
            cx, cy = 0.5 * (u0 + u1), 0.5 * (s0 + s1)
            hx, hy = 0.5 * (u1 - u0), 0.5 * (s1 - s0)
            corners = np.stack([
                (cx - hx) * v + (cy - hy) * w,
                (cx + hx) * v + (cy - hy) * w,
                (cx + hx) * v + (cy + hy) * w,
                (cx - hx) * v + (cy + hy) * w,
            ])
            best_corners = corners
    if best_corners is None:  # degenerate (collinear) fallback: axis-aligned box
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        best_corners = np.array([[x0, y0], [x0, y1], [x1, y1], [x1, y0]])
    return best_corners


def poly_to_obb3(points: np.ndarray) -> np.ndarray:
    """Polygon (N>=3, 2) in pixel space -> 3 canonical OBB corners (same space)."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape[0] < 3:
        raise ValueError(f"need >=3 polygon points, got {pts.shape[0]}")
    if pts.shape[0] == 4 and _is_rectangle(pts):
        corners = pts
    else:
        corners = _min_area_rect(pts)
    return canonical_rect(corners)[:3]


def quad_area(c4: np.ndarray) -> float:
    c4 = np.asarray(c4, dtype=np.float64)
    x, y = c4[:, 0], c4[:, 1]
    return abs(float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))


def quad_iou(a4: np.ndarray, b4: np.ndarray) -> float:
    """IoU of two quads (4,2) each (shapely — exact, for eval only)."""
    from shapely.geometry import Polygon
    pa, pb = Polygon(np.asarray(a4, float)), Polygon(np.asarray(b4, float))
    if not pa.is_valid:
        pa = pa.buffer(0)
    if not pb.is_valid:
        pb = pb.buffer(0)
    inter = pa.intersection(pb).area
    union = pa.area + pb.area - inter
    return float(inter / union) if union > 1e-12 else 0.0
