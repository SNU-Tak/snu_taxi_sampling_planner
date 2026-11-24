"""One planning cycle: reference -> lattice -> checks -> selection -> (accel, curvature).

Pure logic, no ROS (unit-tested). Overview in the package README.
"""
import math
from dataclasses import dataclass, field

import numpy as np
from snu_taxi_actuation.tracking import track     # pure pursuit (snu_taxi_actuation)

from .collision import check_paths
from .geometry import RefLine, wrap
from .lattice import candidate_paths, footprint_corners, speed_profile


@dataclass
class Params:
    v_nom: float = 5.56               # cruise [m/s]
    a_up: float = 1.5                 # max speed-up [m/s^2]
    a_brake: float = 2.0              # planned braking (stop / follow envelopes) [m/s^2]
    a_min: float = -8.0               # most negative command (shared actuation range) [m/s^2]
    jerk_up: float = 2.5              # the command rises at most this fast; braking is immediate [m/s^3]
    a_start: float = 0.6              # speed-up cap below v_start: the zoox's gear engages 0.5-1.3 s
    v_start: float = 1.0              # after a standing start and lurches if the throttle built up [m/s]
    a_lat: float = 2.0                # corner speed cap: v <= sqrt(a_lat / |kappa|) [m/s^2]
    kappa_max: float = 0.9 * 0.46     # 90 % of the steering limit 2 tan(30 deg) / 2.5 m [1/m]
    ego_length: float = 3.63
    ego_width: float = 1.90
    margin_lon: float = 0.3           # added to each end of the ego box in collision checks [m]
    margin_lat: float = 0.4           # added to each side [m] (0.2 passed a parked car at 0.35 m in CARLA)
    clearance: float = 1.0            # lateral distance below which proximity is penalised [m]
    d_targets: tuple = tuple(np.round(np.arange(-4.0, 4.01, 0.5), 2))
    lc_times: tuple = (1.5, 2.5, 4.0)  # lateral transition length = time x max(v, 2 m/s) [s]
    horizon_s: float = 8.0            # path length = max(horizon_s * v_nom, 40 m); prediction horizon
    standoff: float = 6.0             # stop this far before the first collision pose [m]
    follow_gap: float = 4.0           # minimum bumper gap to a lead vehicle [m]
    follow_headway: float = 1.0       # + this many seconds of own speed [s]
    tau: float = 1.0                  # speed feedback time constant and envelope preview [s]
    v_moving: float = 1.0             # an object at least this fast is moving [m/s]
    stopped_static_s: float = 3.0     # a stopped vehicle becomes an obstacle to pass after this [s]
    w_offset: float = 2.0             # cost per m^2 of target offset
    w_switch: float = 1.0             # cost per m^2 of change of target offset (vs last cycle)
    w_length: float = 5.0             # cost / transition time (prefer gentle transitions)
    w_close: float = 30.0             # cost per second within `clearance` of an obstacle
    off_route_m: float = 8.0          # hold (stop_request) when this far from the reference
    object_range: float = 60.0        # objects used: centre within this distance of the ego [m]
                                      # (perception sends every object in the world)


@dataclass
class Command:
    accel: float = 0.0
    curvature: float = 0.0
    stop_request: bool = False
    info: dict = field(default_factory=dict)
    path_xy: np.ndarray = None


class SamplingPlanner:
    def __init__(self, params=None, drivable=None):
        self.p = params or Params()
        self.drivable = drivable
        self.ref = None
        self.prev_target = 0.0
        self.last_moving = {}             # object id -> last time it moved [s]
        self.prev_accel = 0.0
        self.prev_time = None

    def set_route(self, xy):
        self.ref = RefLine(xy)

    # ------------------------------------------------------------------ objects
    def classify(self, ego_s, objects, now):
        """Split objects into (obstacles to avoid, vehicles to follow).

        objects: (M, 8) [id, x, y, yaw, vx, vy, length, width] in the map frame.
        Same-direction traffic ahead is followed, never steered around, unless it has been
        stopped for stopped_static_s; same-direction traffic behind is the follower's business.
        Everything else (parked, oncoming, crossing) is avoided.
        """
        p = self.p
        avoid, follow = [], []
        for oid, x, y, yaw, vx, vy, length, width in objects:
            speed = math.hypot(vx, vy)
            if speed >= p.v_moving:
                self.last_moving[int(oid)] = now
            s_o, d_o = self.ref.project(x, y)
            theta = float(self.ref.at(s_o)[2])
            heading = math.atan2(vy, vx) if speed >= 0.3 else yaw
            same_dir = math.cos(wrap(heading - theta)) > math.cos(math.radians(45.0))
            row = [x, y, yaw, vx, vy, length, width, s_o, d_o, speed * math.cos(wrap(heading - theta))]
            recently_moving = now - self.last_moving.get(int(oid), -1e9) < p.stopped_static_s
            if same_dir and recently_moving:
                if s_o >= ego_s:
                    follow.append(row)
                continue                                     # behind: the follower's responsibility
            avoid.append(row)
        return np.asarray(avoid, float).reshape(-1, 10), np.asarray(follow, float).reshape(-1, 10)

    # ------------------------------------------------------------------ one cycle
    def plan(self, ego, objects, now, goal_s=None):
        """ego = (x, y, yaw, v); objects as in classify(); goal_s = goal arc length on the
        reference (None = route end). Returns a Command."""
        p = self.p
        if self.ref is None:
            return Command(stop_request=True, info={"state": "no route"})
        x, y, yaw, v = ego
        s0, d0 = self.ref.project(x, y)
        if abs(d0) > p.off_route_m:
            return Command(stop_request=True, info={"state": f"{d0:.1f} m off the route"})
        _, _, theta0, kappa0 = self.ref.at(s0)
        dd0 = float(np.clip((1.0 - kappa0 * d0) * math.tan(wrap(yaw - theta0)), -1.0, 1.0))

        horizon_m = max(p.horizon_s * p.v_nom, 40.0)
        lengths = [t * max(v, 2.0) for t in p.lc_times]
        paths = candidate_paths(self.ref, s0, d0, dd0, p.d_targets, lengths, horizon_m)
        n_cand = len(paths["d_target"])

        # feasibility: curvature and footprint on the drivable area
        ok = np.abs(paths["kappa"]).max(1) <= p.kappa_max
        if self.drivable is not None:
            corners = footprint_corners(paths["x"], paths["y"], paths["yaw"],
                                        0.5 * p.ego_length, 0.5 * p.ego_width)
            ok &= self.drivable.contains(corners[..., 0], corners[..., 1]).all((1, 2))

        vlimit, _, t = speed_profile(paths["kappa"], paths["arc"], v, p.v_nom, p.a_up, p.a_brake, p.a_lat)
        objects = np.asarray(objects, dtype=np.float64).reshape(-1, 8)
        objects = objects[np.hypot(objects[:, 1] - x, objects[:, 2] - y) <= p.object_range]
        avoid, follow = self.classify(s0, objects, now)
        first_hit, near_time = check_paths(
            paths, t, avoid[:, :7], 0.5 * p.ego_length + p.margin_lon,
            0.5 * p.ego_width + p.margin_lat, p.clearance, p.horizon_s, np.diff(t, axis=1))
        free = np.where(first_hit >= 0, paths["arc"][np.arange(n_cand), np.maximum(first_hit, 0)], np.inf)

        cost = (p.w_offset * paths["d_target"] ** 2
                + p.w_switch * (paths["d_target"] - self.prev_target) ** 2
                + p.w_length / (paths["length"] / max(v, 2.0))
                + p.w_close * near_time)
        clear = ok & np.isinf(free)
        if clear.any():
            i = int(np.argmin(np.where(clear, cost, np.inf)))
            state = "clear"
        elif ok.any():
            # Every feasible path collides: take the cheapest (normally the own lane) and stop
            # before its first collision. The path that runs longest would often be a swerve into
            # the opposite lane that ends in front of oncoming traffic.
            i = int(np.argmin(np.where(ok, cost, np.inf)))
            state = "blocked"
        else:                             # nothing feasible (e.g. starting off the map): hold the lane
            i = int(np.argmin(np.abs(paths["d_target"]) + 1e-3 * cost))
            state = "infeasible"
        self.prev_target = float(paths["d_target"][i])

        # longitudinal: min of cruise / corner profile / stop envelope / follow envelope
        preview = v * p.tau
        arc_i = paths["arc"][i]
        v_target = min(p.v_nom, float(np.interp(preview, arc_i, vlimit[i])))
        s_stop = np.inf
        if np.isfinite(free[i]):
            s_stop = free[i] - p.standoff
        end_s = (goal_s if goal_s is not None else self.ref.length) - s0
        s_stop = min(s_stop, end_s - 0.5)
        reason = "cruise"
        if np.isfinite(s_stop):
            v_stop = math.sqrt(2.0 * p.a_brake * max(0.0, s_stop - preview))
            if v_stop < v_target:
                v_target, reason = v_stop, "stop" if s_stop < end_s - 0.5 else "goal"
        lead = self._lead(follow, s0, paths["d"][i], paths["s_rel"])
        if lead is not None:
            gap, v_lead = lead
            margin = gap - p.follow_gap - p.follow_headway * v - max(v - v_lead, 0.0) * p.tau
            v_follow = math.sqrt(max(0.0, v_lead ** 2 + 2.0 * p.a_brake * margin))
            if v_follow < v_target:
                v_target, reason = v_follow, "follow"
        accel = float(np.clip((v_target - v) / p.tau, p.a_min, p.a_up if v >= p.v_start else p.a_start))
        dt = now - self.prev_time if self.prev_time is not None else 0.2  # first cycle: one period
        accel = min(accel, self.prev_accel + p.jerk_up * max(dt, 0.0))   # rise limit (start-up jolt)
        self.prev_accel, self.prev_time = accel, now
        path_xy = np.stack([paths["x"][i], paths["y"][i]], 1)
        zeros = np.zeros(len(path_xy))
        _, curvature, _, _ = track(path_xy, zeros, zeros, paths["kappa"][i], (x, y, yaw), v)

        info = {"state": state, "reason": reason, "s": round(s0, 1), "d": round(d0, 2),
                "target_d": self.prev_target, "v": round(v, 2), "v_target": round(v_target, 2),
                "free": None if np.isinf(free[i]) else round(float(free[i]), 1),
                "n_ok": int(ok.sum()), "n_clear": int(clear.sum()), "n": n_cand,
                "avoid": len(avoid), "follow": len(follow),
                "lead_gap": None if lead is None else round(lead[0], 1),
                "kappa": round(curvature, 4)}
        return Command(accel=accel, curvature=float(curvature), info=info, path_xy=path_xy)

    def _lead(self, follow, s0, d_path, s_rel):
        """Nearest followed vehicle inside the selected path's corridor: (bumper gap, its speed
        along the reference)."""
        p = self.p
        best = None
        for row in follow:
            length, width, s_o, d_o, v_along = row[5], row[6], row[7], row[8], row[9]
            d_here = float(np.interp(s_o - s0, s_rel, d_path))
            if abs(d_o - d_here) > 0.5 * (p.ego_width + width) + 0.3:
                continue
            gap = s_o - s0 - 0.5 * (p.ego_length + length)
            if best is None or gap < best[0]:
                best = (gap, max(v_along, 0.0))
        return best
