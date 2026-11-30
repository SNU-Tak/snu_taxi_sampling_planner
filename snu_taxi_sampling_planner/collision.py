"""Time-aligned box collision checks between candidate paths and predicted obstacles."""
import numpy as np

from .lattice import footprint_corners


def predict(obstacles, t, horizon_s, road=None):
    """Obstacle poses at times t, frozen after horizon_s. -> (..., M) x, y, yaw.

    obstacles: (M, 7) [x, y, yaw, vx, vy, length, width]; t: (...,).
    Default: constant velocity in a straight line. road = (ref, fr) with fr (M, 6)
    [use, s, d, ds/dt, dd/dt, yaw - tangent]: rows with use = 1 move at constant speed in the
    reference's Frenet frame instead (along s, and sideways in d), so traffic on the road follows
    its curves (a straight line off a bend leaves the lane).
    """
    tc = np.minimum(t, horizon_s)[..., None]
    x = obstacles[:, 0] + obstacles[:, 3] * tc
    y = obstacles[:, 1] + obstacles[:, 4] * tc
    yaw = np.broadcast_to(obstacles[:, 2], x.shape)
    if road is not None and len(obstacles):
        ref, fr = road
        m = fr[:, 0] > 0.5
        if m.any():
            s = fr[m, 1] + fr[m, 3] * tc
            fx, fy = ref.to_xy(s, fr[m, 2] + fr[m, 4] * tc)
            yaw = yaw.copy()
            x[..., m], y[..., m] = fx, fy
            yaw[..., m] = ref.at(s)[2] + fr[m, 5]
    return x, y, yaw


def boxes_overlap(a, b):
    """Separating-axis test for convex quads a, b of shape (P, 4, 2) -> (P,) bool."""
    hit = np.ones(a.shape[0], dtype=bool)
    for poly in (a, b):
        for k in (0, 1):
            e = poly[:, k + 1] - poly[:, k]
            n = np.stack([-e[:, 1], e[:, 0]], -1)[:, None, :]
            pa = (a * n).sum(-1)
            pb = (b * n).sum(-1)
            hit &= ~((pa.max(1) < pb.min(1)) | (pb.max(1) < pa.min(1)))
    return hit


def check_paths(paths, t, obstacles, ego_half_len, ego_half_wid, clearance, horizon_s, dt_steps,
                road=None):
    """For every candidate: first colliding step (-1 = none) and the time spent within `clearance`
    (laterally inflated ego box) of an obstacle before that.

    paths: dict with (N, K) x, y, yaw; t: (N, K) times; obstacles: (M, 7).
    The first pose (the vehicle itself) is not checked. road: see predict().
    """
    N, K = paths["x"].shape
    first_hit = np.full(N, -1, dtype=np.int64)
    near_time = np.zeros(N)
    if len(obstacles) == 0:
        return first_hit, near_time
    ox, oy, oyaw = predict(obstacles, t, horizon_s, road)                   # (N, K, M)
    ex, ey = paths["x"][..., None], paths["y"][..., None]
    r_ego = np.hypot(ego_half_len, ego_half_wid + clearance)
    r_obs = 0.5 * np.hypot(obstacles[:, 5], obstacles[:, 6])
    near = np.hypot(ex - ox, ey - oy) < (r_ego + r_obs)                    # bounding circles
    near[:, 0, :] = False
    n_i, k_i, m_i = np.nonzero(near)
    if len(n_i) == 0:
        return first_hit, near_time
    yaw = paths["yaw"][n_i, k_i]
    obox = footprint_corners(ox[n_i, k_i, m_i], oy[n_i, k_i, m_i], oyaw[n_i, k_i, m_i],
                             0.5 * obstacles[m_i, 5], 0.5 * obstacles[m_i, 6])
    ex_, ey_ = paths["x"][n_i, k_i], paths["y"][n_i, k_i]
    hit = boxes_overlap(footprint_corners(ex_, ey_, yaw, ego_half_len, ego_half_wid), obox)
    close = boxes_overlap(
        footprint_corners(ex_, ey_, yaw, ego_half_len, ego_half_wid + clearance), obox)
    hit_grid = np.zeros((N, K), dtype=bool)
    hit_grid[n_i[hit], k_i[hit]] = True
    any_hit = hit_grid.any(1)
    first_hit[any_hit] = hit_grid[any_hit].argmax(1)
    close_grid = np.zeros((N, K), dtype=bool)
    close_grid[n_i[close], k_i[close]] = True
    limit = np.where(first_hit >= 0, first_hit, K)[:, None]
    before = np.arange(K)[None, :] < limit
    near_time = ((close_grid & before)[:, 1:] * dt_steps).sum(1)   # dt_steps: (N, K-1) step times
    return first_hit, near_time
