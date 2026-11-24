"""Reference line: the route centre smoothed with a uniform cubic B-spline, in arc length s.

Frenet convention: s along the line, d to the LEFT of it (map frame, counter-clockwise yaw).
"""
import math

import numpy as np

# Uniform cubic B-spline basis: point(u) = [u^3 u^2 u 1] @ B @ [P0 P1 P2 P3], u in [0, 1).
_B = np.array([[-1.0, 3.0, -3.0, 1.0],
               [3.0, -6.0, 3.0, 0.0],
               [-3.0, 0.0, 3.0, 0.0],
               [1.0, 4.0, 1.0, 0.0]]) / 6.0


def resample(xy, step):
    """Polyline -> points every `step` metres of arc (end point kept)."""
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    seg = np.hypot(*np.diff(xy, axis=0).T)
    keep = np.concatenate([[True], seg > 1e-6])          # drop duplicate points
    xy = xy[keep]
    if len(xy) < 2:
        return xy
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    n = max(int(math.ceil(s[-1] / step)), 1)
    t = np.linspace(0.0, s[-1], n + 1)
    return np.stack([np.interp(t, s, xy[:, 0]), np.interp(t, s, xy[:, 1])], 1)


def bspline(ctrl, per_segment=4):
    """Approximating uniform cubic B-spline through control points (end points clamped by
    repeating them, so the curve starts and ends on them)."""
    p = np.concatenate([ctrl[:1], ctrl[:1], ctrl, ctrl[-1:], ctrl[-1:]])
    u = np.linspace(0.0, 1.0, per_segment, endpoint=False)
    U = np.stack([u ** 3, u ** 2, u, np.ones_like(u)], 1) @ _B          # (per_segment, 4)
    idx = np.arange(len(p) - 3)[:, None] + np.arange(4)[None]           # (segments, 4)
    out = np.einsum("uk,skd->sud", U, p[idx]).reshape(-1, 2)
    return np.concatenate([out, p[-1:]])


class RefLine:
    """Smoothed reference line sampled every `ds` metres: s, x, y, theta (tangent), kappa."""

    def __init__(self, xy, ctrl_step=2.0, ds=0.5):
        ctrl = resample(xy, ctrl_step)
        if len(ctrl) < 2:
            raise ValueError("reference line needs at least two distinct points")
        pts = resample(bspline(ctrl), ds)
        d = np.diff(pts, axis=0)
        seg = np.hypot(d[:, 0], d[:, 1])
        self.s = np.concatenate([[0.0], np.cumsum(seg)])
        self.x, self.y = pts[:, 0], pts[:, 1]
        theta_seg = np.arctan2(d[:, 1], d[:, 0])
        theta = np.concatenate([theta_seg[:1], theta_seg])
        theta[1:-1] = theta_seg[:-1] + 0.5 * _wrap(theta_seg[1:] - theta_seg[:-1])
        self.theta = np.unwrap(theta)
        kappa = np.zeros_like(self.s)
        if len(seg) >= 2:
            kappa[1:-1] = _wrap(theta_seg[1:] - theta_seg[:-1]) / (0.5 * (seg[1:] + seg[:-1]))
            kappa[0], kappa[-1] = kappa[1], kappa[-2]
        self.kappa = kappa
        self.length = float(self.s[-1])

    def at(self, s):
        """(x, y, theta, kappa) at arc length s (array), clamped to the line."""
        s = np.clip(s, 0.0, self.length)
        return (np.interp(s, self.s, self.x), np.interp(s, self.s, self.y),
                np.interp(s, self.s, self.theta), np.interp(s, self.s, self.kappa))

    def to_xy(self, s, d):
        """Frenet (s, d) -> map (x, y). Past the end the line is extended along its last tangent."""
        s = np.asarray(s, dtype=np.float64)
        x, y, th, _ = self.at(s)
        over = np.maximum(s - self.length, 0.0) + np.minimum(s, 0.0)
        x = x + over * np.cos(th) - d * np.sin(th)
        y = y + over * np.sin(th) + d * np.cos(th)
        return x, y

    def project(self, x, y):
        """Map point -> (s, d): nearest segment, left of the line = +d."""
        px, py = self.x, self.y
        ax, ay = px[:-1], py[:-1]
        bx, by = px[1:] - ax, py[1:] - ay
        L2 = np.maximum(bx * bx + by * by, 1e-12)
        t = np.clip(((x - ax) * bx + (y - ay) * by) / L2, 0.0, 1.0)
        qx, qy = ax + t * bx, ay + t * by
        dist2 = (x - qx) ** 2 + (y - qy) ** 2
        i = int(np.argmin(dist2))
        s = self.s[i] + t[i] * math.sqrt(L2[i])
        cross = bx[i] * (y - ay[i]) - by[i] * (x - ax[i])
        return float(s), math.copysign(math.sqrt(dist2[i]), cross)


def _wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi
