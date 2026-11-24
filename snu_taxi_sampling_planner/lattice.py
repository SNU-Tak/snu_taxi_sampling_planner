"""Candidate paths: quintic lateral offsets d(s) on the reference line (Frenet lattice)."""
import numpy as np


def quintic_offsets(d0, dd0, d_targets, lengths, s_rel):
    """Lateral offset d(s) per candidate.

    Each candidate moves from (d0, d0', d0''=0) to (d_T, 0, 0) over `length` metres of reference
    arc with a quintic polynomial, then holds d_T. Returns (N, K) offsets and the (N,) d_T, length
    of each candidate (N = len(d_targets) * len(lengths)).
    """
    dT, L = np.meshgrid(np.asarray(d_targets, float), np.asarray(lengths, float), indexing="ij")
    dT, L = dT.ravel(), np.maximum(L.ravel(), 1e-3)
    # d(s) = d0 + dd0 s + a3 s^3 + a4 s^4 + a5 s^5 with d(L) = dT, d'(L) = 0, d''(L) = 0
    M = np.stack([np.stack([L ** 3, L ** 4, L ** 5], -1),
                  np.stack([3 * L ** 2, 4 * L ** 3, 5 * L ** 4], -1),
                  np.stack([6 * L, 12 * L ** 2, 20 * L ** 3], -1)], 1)            # (N, 3, 3)
    rhs = np.stack([dT - d0 - dd0 * L, -dd0 * np.ones_like(L), np.zeros_like(L)], -1)
    a3, a4, a5 = np.linalg.solve(M, rhs[..., None])[..., 0].T
    s = np.minimum(s_rel[None, :], L[:, None])
    d = d0 + dd0 * s + a3[:, None] * s ** 3 + a4[:, None] * s ** 4 + a5[:, None] * s ** 5
    return d, dT, L


def candidate_paths(ref, s0, d0, dd0, d_targets, lengths, horizon_m, ds=0.5):
    """Map-frame candidate paths. Returns a dict of (N, K) arrays x, y, yaw, kappa, arc and the
    (N,) d_T, length."""
    s_rel = np.arange(0.0, horizon_m + 1e-9, ds)
    d, dT, L = quintic_offsets(d0, dd0, d_targets, lengths, s_rel)
    x, y = ref.to_xy(s0 + s_rel[None, :], d)
    dx, dy = np.diff(x, axis=1), np.diff(y, axis=1)
    seg = np.maximum(np.hypot(dx, dy), 1e-6)
    yaw_seg = np.arctan2(dy, dx)
    yaw = np.concatenate([yaw_seg[:, :1], yaw_seg], 1)
    arc = np.concatenate([np.zeros((len(dT), 1)), np.cumsum(seg, 1)], 1)
    dyaw = (np.diff(yaw_seg, axis=1) + np.pi) % (2 * np.pi) - np.pi
    kappa_mid = dyaw / (0.5 * (seg[:, 1:] + seg[:, :-1]))
    kappa = np.concatenate([kappa_mid[:, :1], kappa_mid, kappa_mid[:, -1:]], 1)
    return {"x": x, "y": y, "yaw": yaw, "kappa": kappa, "arc": arc, "d": d,
            "d_target": dT, "length": L, "s_rel": s_rel}


def footprint_corners(x, y, yaw, half_len, half_wid):
    """(..., 4, 2) corners of boxes centred at (x, y) with heading yaw."""
    c, s = np.cos(yaw)[..., None], np.sin(yaw)[..., None]
    lx = np.asarray(half_len, dtype=np.float64)[..., None] * np.array([1.0, 1.0, -1.0, -1.0])
    ly = np.asarray(half_wid, dtype=np.float64)[..., None] * np.array([1.0, -1.0, -1.0, 1.0])
    return np.stack([x[..., None] + c * lx - s * ly, y[..., None] + s * lx + c * ly], -1)


def speed_profile(kappa, arc, v0, v_max, a_up, a_down, a_lat):
    """Per candidate, along the path:
    limit - the speed allowed at each point: cruise and corner cap sqrt(a_lat / |kappa|), braked
            into at a_down (what the vehicle may aim for);
    v     - the expected speed: from v0, at most a_up faster per metre, never above the limit
            (used to time the path for the collision checks);
    t     - time from now along v.
    All (N, K)."""
    cap = np.minimum(v_max, np.sqrt(a_lat / np.maximum(np.abs(kappa), 1e-6)))
    ds = np.diff(arc, axis=1)
    limit = cap.copy()
    for k in range(cap.shape[1] - 2, -1, -1):
        limit[:, k] = np.minimum(limit[:, k], np.sqrt(limit[:, k + 1] ** 2 + 2.0 * a_down * ds[:, k]))
    v = np.empty_like(cap)
    v[:, 0] = v0                                                # the current speed is a fact
    for k in range(1, cap.shape[1]):
        v[:, k] = np.minimum(limit[:, k], np.sqrt(v[:, k - 1] ** 2 + 2.0 * a_up * ds[:, k - 1]))
    vm = np.maximum(0.5 * (v[:, 1:] + v[:, :-1]), 0.3)          # floor: a standstill still advances time
    t = np.concatenate([np.zeros((len(v), 1)), np.cumsum(ds / vm, 1)], 1)
    return limit, v, t
