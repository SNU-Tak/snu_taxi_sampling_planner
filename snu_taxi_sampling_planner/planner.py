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
    margin_lat_tight: float = 0.2     # when nothing is clear with margin_lat: retry with this and pass
    v_squeeze: float = 3.0            # at most this fast [m/s] (G2 D1 0.6 m: invading oncoming car
                                      # and parked cars leave 3.2 m, margin_lat needs 2.7 m + lattice steps)
    # road edge (user 2026-12-02: the ego hugged the curb to keep away from a bus, Bicee B / B301 dt
    # -6; the old flat cost 20 within 0.2 m lost to w_close). The edge is the outer edge of all
    # drivable lanes together (Driving + Shoulder + Parking), not the line between two lanes.
    edge_soft: float = 0.6            # [m] footprint (corners + side midpoints) closer than this costs
    w_edge: float = 400.0             # per (m below edge_soft)^2 per second: 0.2 m from the edge for
                                      # 3 s costs 192, more than 3 s within `clearance` of a car (90)
    edge_hard: float = 0.0            # [m] never planned closer; less when the ego already is closer.
                                      # 0 = corners on the road (as before): 0.1 removed the squeeze past
                                      # an invading oncoming car on the G4 curve (stopped, hit, 12-02),
                                      # 0.2 blocked G4 D1 0.6 (11-30). The soft cost does the rest.
    clearance: float = 1.0            # lateral distance below which proximity is penalised [m]
    # 0.5 m steps, 0.25 m within 1 m of the centre (squeezing between an invading oncoming car and
    # parked cars needs the finer offsets, 2026-11-30 G2 D1 0.6 m)
    d_targets: tuple = tuple(np.round(np.union1d(np.arange(-4.0, 4.01, 0.5), [-0.75, -0.25, 0.25, 0.75]), 2))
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
    # escape (user 2026-11-30): when every path collides at the cruise timing AND braking to a stop
    # on the chosen path is hit anyway (the threat comes to the ego), try every path again with a
    # hard speed-up to v_escape; take the cheapest one that is clear at that timing.
    escape: bool = True
    v_escape: float = 8.33            # 30 km/h, the road limit [m/s]
    a_escape: float = 2.5             # planned and commanded speed-up [m/s^2] (flat max ~3.1)
    jerk_escape: float = 5.0          # command rise limit while escaping [m/s^3]
    tau_escape: float = 0.3           # speed feedback time constant while escaping [s]
    a_stop_check: float = 3.0         # hardest braking assumed when checking whether stopping is
                                      # safe; the check stops where the blocked logic would (standoff
                                      # before the first collision), at this rate if that is closer [m/s^2]
    # evade (user 2026-11-30): when the escape timing is not clear either, shrink the horizon -
    # take the path (cruise or escape timing) whose first collision comes latest, if that is at
    # least evade_margin later than the collision of the stop, and re-plan the next cycle.
    evade_margin: float = 0.5         # [s]
    # prediction (user 2026-11-30): vehicles moving along the road (heading within road_angle of
    # the reference, either direction, within road_max_d of it) move at constant speed in the
    # Frenet frame (along s and sideways in d) so they follow its bends; others (crossing traffic,
    # pedestrians) in a straight line. A straight line off a bend missed an oncoming car (B301).
    # pedestrians (user 2026-12-01): never outrun (no escape / evade when one is involved); one on
    # the road (drivable area, crosswalks included) within ped_range ahead -> at most v_ped, and stop
    # ped_standoff before it (front bumper); one on the sidewalk only goes into the collision check
    ped_class: int = 8                # /perception/objects class id (nuScenes order, as the RL node)
    ped_range: float = 30.0           # [m] along the route, ahead of the ego centre
    v_ped: float = 2.78               # 10 km/h [m/s]
    ped_standoff: float = 7.0         # [m] front bumper to the pedestrian centre
    # (user 2026-12-02: the ego braked or stopped on the crosswalk when someone set off while it was
    # already crossing; stopped there, the next walkers walked into its side.) The rule applies only
    # to a walker ahead of the front bumper that reaches the ego's corridor (half width + ped_corridor)
    # before the ego's rear bumper has cleared its line + ped_clear_margin_s, and not when the ego
    # could stop before that line only harder than ped_commit_decel (unless the walker already is in
    # the corridor). The collision check still sees every walker.
    ped_corridor: float = 0.5         # [m] beside the ego body
    ped_clear_margin_s: float = 0.5   # [s]
    ped_commit_decel: float = 6.0     # [m/s^2] only when even this hard braking cannot stop before the
                                      # walker's line does the ego go on (3.0 let a walker hesitating at
                                      # the curb 4.7 m ahead run into it: P06 hesitate ttc 1, 12-03)
    ped_radius: float = 0.3           # [m]
    ped_start_speed: float = 1.25     # [m/s] at least this toward the corridor unless walking away
    # side / rear traffic (user 2026-12-01, junction rear / side merges): same-direction vehicles
    # alongside (overlapping along the road, any lateral distance) go into the normal collision
    # check; those behind only trigger escape when the chosen path at cruise timing would be hit by
    # one within rear_ttc (or the stop would be hit)
    alongside_m: float = 1.0          # [m] beyond bumper-to-bumper overlap that still counts as alongside
    rear_threat: bool = True
    rear_ttc: float = 3.0             # [s] a rear hit predicted later than this is left to the follower
    # merging in front of traffic from behind (user 2026-12-02: leaving a bus bay the ego pulled out
    # in front of buses, 4 collisions): a vehicle behind that is not in the ego's own corridor (the
    # lane it would enter) goes into every path's collision check, predicted rear_headway_s + rear_gap
    # further ahead (gap acceptance: it keeps at least that headway without braking). One already in
    # the ego's corridor is its follower and stays out (as before).
    rear_merge: bool = True
    rear_headway_s: float = 1.0       # [s]
    rear_gap: float = 2.0             # [m]
    rear_merge_dd: float = 0.25       # [m] a path counts as moving toward such a vehicle when it comes
                                      # this much closer to its lateral position than the ego is now
    road_prediction: bool = True
    road_angle_deg: float = 45.0
    road_max_d: float = 8.0           # [m]
    # objects used: centre inside the PlanT v9 range (user 2026-12-01, snu_taxi_eval README): the
    # PlanT ellipse - radius object_range behind / to the side, stretched by object_range_front_scale
    # ahead - AND within object_range_max of the ego centre (a circle), i.e. 64 m ahead, 50 m to the
    # side and behind. Was a +-64 m square (11-30), before that a 60 m circle. Perception sends
    # every object in the world.
    object_range: float = 50.0             # [m] ellipse radius behind / to the side (PlanT RANGE)
    object_range_front_scale: float = 2.0  # ellipse stretch ahead (PlanT FRONT)
    object_range_max: float = 64.0         # [m] circle around the ego centre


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
        if drivable is not None:
            drivable.clearance(0.0, 0.0)          # build the edge-distance field now, not in a cycle
        self.ref = None
        self.prev_target = 0.0
        self.last_moving = {}             # object id -> last time it moved [s]
        self.rear = np.zeros((0, 15))     # same-direction traffic behind (classify)
        self.prev_accel = 0.0
        self.prev_time = None

    def set_route(self, xy):
        self.ref = RefLine(xy)

    # ------------------------------------------------------------------ objects
    def classify(self, ego_s, objects, now):
        """Split objects into (obstacles to avoid, vehicles to follow).

        objects: (M, 9) [id, x, y, yaw, vx, vy, length, width, class] in the map frame.
        Same-direction traffic ahead is followed, never steered around, unless it has been
        stopped for stopped_static_s; same-direction traffic alongside (its centre less than half
        the two lengths + alongside_m behind the ego's) is avoided; the rest behind goes to
        self.rear: it is not planned around, only checked for hitting the ego (rear threat).
        Everything else (parked, oncoming, crossing) is avoided.
        Rows: [x, y, yaw, vx, vy, length, width, s, d, v along the reference,
               road (1 = Frenet prediction), ds/dt, dd/dt, yaw - tangent, pedestrian].
        Pedestrians are always avoided and predicted in a straight line.
        """
        p = self.p
        avoid, follow, rear = [], [], []
        objects = np.asarray(objects, dtype=np.float64)
        if objects.ndim == 2 and objects.shape[1] == 8:             # no class column: vehicles
            objects = np.hstack([objects, np.zeros((len(objects), 1))])
        for oid, x, y, yaw, vx, vy, length, width, cls in objects.reshape(-1, 9):
            ped = int(round(cls)) == p.ped_class
            speed = math.hypot(vx, vy)
            if speed >= p.v_moving:
                self.last_moving[int(oid)] = now
            s_o, d_o = self.ref.project(x, y)
            theta = float(self.ref.at(s_o)[2])
            heading = math.atan2(vy, vx) if speed >= 0.3 else yaw
            same_dir = math.cos(wrap(heading - theta)) > math.cos(math.radians(45.0))
            rel = wrap(heading - theta)
            kappa_o = float(self.ref.at(s_o)[3])
            on_road = (p.road_prediction and not ped and speed >= 0.3 and abs(d_o) <= p.road_max_d
                       and abs(math.cos(rel)) > math.cos(math.radians(p.road_angle_deg))
                       and 0.0 < s_o < self.ref.length)
            row = [x, y, yaw, vx, vy, length, width, s_o, d_o, speed * math.cos(rel),
                   float(on_road), speed * math.cos(rel) / max(1.0 - kappa_o * d_o, 0.5),
                   speed * math.sin(rel), wrap(yaw - theta), float(ped)]
            recently_moving = now - self.last_moving.get(int(oid), -1e9) < p.stopped_static_s
            if same_dir and recently_moving and not ped:
                if s_o >= ego_s:
                    follow.append(row)
                elif s_o > ego_s - 0.5 * (p.ego_length + length) - p.alongside_m:
                    avoid.append(row)                        # alongside (a side merge): avoided
                else:
                    rear.append(row)                         # behind: only rear-threat checks
                continue
            avoid.append(row)
        self.rear = np.asarray(rear, float).reshape(-1, 15)
        return np.asarray(avoid, float).reshape(-1, 15), np.asarray(follow, float).reshape(-1, 15)

    def _merge_threats(self, d0):
        """Moving vehicles behind (self.rear) outside the ego's own corridor, moved
        rear_headway_s * v + rear_gap ahead along their motion (a merge must leave them that gap)."""
        p = self.p
        rows = self.rear
        if not p.rear_merge or not len(rows):
            return np.zeros((0, 15))
        speed = np.hypot(rows[:, 3], rows[:, 4])
        rows = rows[(speed >= p.v_moving)
                    & (np.abs(rows[:, 8] - d0) >= 0.5 * (p.ego_width + rows[:, 6]))]
        if not len(rows):
            return rows
        rows = rows.copy()
        speed = np.hypot(rows[:, 3], rows[:, 4])
        lead = p.rear_headway_s * speed + p.rear_gap                    # [m] along its motion
        rows[:, 0] += rows[:, 3] / speed * lead
        rows[:, 1] += rows[:, 4] / speed * lead
        rows[:, 7] += lead * np.sign(rows[:, 9])                        # Frenet s (road prediction)
        return rows

    def _road(self, rows):
        """Frenet prediction input for check_paths (see collision.predict)."""
        return self.ref, rows[:, [10, 7, 8, 11, 12, 13]]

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

        vlimit, _, t = speed_profile(paths["kappa"], paths["arc"], v, p.v_nom, p.a_up, p.a_brake, p.a_lat)
        # feasibility: curvature and footprint on the drivable area, clear of the road edge
        ok = np.abs(paths["kappa"]).max(1) <= p.kappa_max
        edge_cost = np.zeros(n_cand)
        if self.drivable is not None:
            corners = footprint_corners(paths["x"], paths["y"], paths["yaw"],
                                        0.5 * p.ego_length, 0.5 * p.ego_width)       # (N, K, 4, 2)
            pts = np.concatenate([corners, 0.5 * (corners + np.roll(corners, -1, axis=2))], 2)
            ok &= self.drivable.contains(corners[..., 0], corners[..., 1]).all((1, 2))
            dist = self.drivable.clearance(pts[..., 0], pts[..., 1]).min(2)            # (N, K)
            need = min(p.edge_hard, max(0.0, float(dist[0, 0]) - 0.05))
            ok &= dist[:, 1:].min(1) >= need
            dt_k = np.diff(np.minimum(t, p.horizon_s), axis=1)
            edge_cost = p.w_edge * (np.maximum(0.0, p.edge_soft - dist[:, 1:]) ** 2 * dt_k).sum(1)
            extra_edge = round(float(dist[0, 0]), 2)
        else:
            extra_edge = None
        objects = np.asarray(objects, dtype=np.float64)
        objects = objects.reshape(-1, objects.shape[-1] if objects.size else 9)
        if objects.shape[1] == 8:                                   # no class column: vehicles
            objects = np.hstack([objects, np.zeros((len(objects), 1))])
        dx, dy = objects[:, 1] - x, objects[:, 2] - y
        fwd = dx * math.cos(yaw) + dy * math.sin(yaw)              # ego frame: forward, left
        left = -dx * math.sin(yaw) + dy * math.cos(yaw)
        ell = np.where(fwd > 0.0, fwd / p.object_range_front_scale, fwd) ** 2 + left ** 2
        objects = objects[(ell <= p.object_range ** 2) & (fwd ** 2 + left ** 2 <= p.object_range_max ** 2)]
        avoid, follow = self.classify(s0, objects, now)
        # pedestrians on the road ahead (the drivable area, crosswalks included)
        peds = avoid[avoid[:, 14] > 0.5]
        front = 0.5 * p.ego_length
        gap = peds[:, 7] - s0 - front                         # walker ahead of the front bumper [m]
        ahead = (gap > -p.ped_radius) & (peds[:, 7] - s0 <= p.ped_range)
        if self.drivable is not None and len(peds):
            ahead &= self.drivable.contains(peds[:, 0], peds[:, 1])
        lat = np.abs(peds[:, 8] - d0) - (0.5 * p.ego_width + p.ped_corridor)
        toward = -np.sign(peds[:, 8] - d0) * peds[:, 12]      # lateral speed toward the corridor
        # unless clearly walking away, assume at least ped_start_speed toward the corridor: a walker
        # standing may set off, a slow one may speed up (P302 dash ttc 0.5 walks 0.8 m/s across the
        # bay, then runs at 3.5 m/s; at 0.8 m/s it looked like the ego would be gone first, 12-02)
        away = toward < -0.3
        toward = np.where(away, toward, np.maximum(toward, p.ped_start_speed))
        t_in = np.where(lat <= 0.0, 0.0, np.where(toward > 0.1, lat / np.maximum(toward, 0.1), np.inf))
        t_clear = (peds[:, 7] - s0 + front + p.ped_radius) / max(v, 0.1)
        conflict = t_in < t_clear + p.ped_clear_margin_s
        committed = (v * v / (2.0 * p.ped_commit_decel) > gap - p.ped_radius) & (t_in > 0.0)
        peds_on_road = peds[ahead & conflict & ~committed]
        half_l, half_w = 0.5 * p.ego_length + p.margin_lon, 0.5 * p.ego_width + p.margin_lat
        first_hit, near_time = check_paths(paths, t, avoid[:, :7], half_l, half_w, p.clearance,
                                           p.horizon_s, np.diff(t, axis=1), self._road(avoid))
        # traffic from behind a lateral move must yield to: only paths that move toward it (a lane
        # change, leaving a bay). Staying in the lane while a car merges in from behind is its job;
        # stopping for it got the ego rear-ended (J17 dt +1.5, smoke 12-02): the rear-threat escape
        # below handles that case.
        merge_rows = self._merge_threats(d0)
        extra_merge = int(len(merge_rows))
        merge_mask = np.zeros((n_cand, 0), dtype=bool)
        if len(merge_rows):
            # a path moves toward the vehicle if it comes laterally closer to its lane than the ego
            # is now (by rear_merge_dd)
            now_gap = np.abs(d0 - merge_rows[:, 8])                                       # (M,)
            closest = np.abs(paths["d"][:, :, None] - merge_rows[None, None, :, 8]).min(1)  # (N, M)
            merge_mask = closest < now_gap[None, :] - p.rear_merge_dd
            for j in range(len(merge_rows)):
                rows_j = merge_rows[j:j + 1]
                hit_j, _ = check_paths(paths, t, rows_j[:, :7], half_l, half_w, 0.0, p.horizon_s,
                                       np.diff(t, axis=1), self._road(rows_j))
                hit_j = np.where(merge_mask[:, j], hit_j, -1)
                both = (first_hit >= 0) & (hit_j >= 0)
                first_hit = np.where(both, np.minimum(first_hit, hit_j), np.maximum(first_hit, hit_j))
        free = np.where(first_hit >= 0, paths["arc"][np.arange(n_cand), np.maximum(first_hit, 0)], np.inf)

        cost = (p.w_offset * paths["d_target"] ** 2
                + p.w_switch * (paths["d_target"] - self.prev_target) ** 2
                + p.w_length / (paths["length"] / max(v, 2.0))
                + p.w_close * near_time + edge_cost)
        clear = ok & np.isinf(free)
        squeeze = False
        if not clear.any() and ok.any() and p.margin_lat_tight < p.margin_lat:
            # nothing clear with the full side margin: try the tight one, passed slowly
            hit_t, _ = check_paths(paths, t, avoid[:, :7], half_l, 0.5 * p.ego_width + p.margin_lat_tight,
                                   p.clearance, p.horizon_s, np.diff(t, axis=1), self._road(avoid))
            for j in range(len(merge_rows)):                 # the merge yield holds when squeezing too
                rows_j = merge_rows[j:j + 1]
                hit_j, _ = check_paths(paths, t, rows_j[:, :7], half_l,
                                       0.5 * p.ego_width + p.margin_lat_tight, 0.0, p.horizon_s,
                                       np.diff(t, axis=1), self._road(rows_j))
                hit_t = np.where(merge_mask[:, j] & (hit_j >= 0) & ((hit_t < 0) | (hit_j < hit_t)), hit_j, hit_t)
            clear_t = ok & (hit_t < 0)
            if clear_t.any():
                squeeze, clear = True, clear_t
                free = np.where(clear_t, np.inf, free)
        pool = ok                         # blocked: candidates to wait on (see below)
        if merge_mask.shape[1]:
            keep = ok & ~merge_mask.any(1)
            if keep.any():
                pool = keep
        if clear.any():
            i = int(np.argmin(np.where(clear, cost, np.inf)))
            state = "squeeze" if squeeze else "clear"
        elif ok.any():
            # Every feasible path collides: take the cheapest (normally the own lane) and stop
            # before its first collision. The path that runs longest would often be a swerve into
            # the opposite lane that ends in front of oncoming traffic. While traffic from behind
            # has to pass first, wait on a path that does not edge toward it (leaving a bay: no
            # creeping out with the nose into the lane, 12-02).
            i = int(np.argmin(np.where(pool, cost, np.inf)))
            state = "blocked"
        else:                             # nothing feasible (e.g. starting off the map): hold the lane
            i = int(np.argmin(np.abs(paths["d_target"]) + 1e-3 * cost))
            state = "infeasible"
        mode, extra = None, {"edge": extra_edge}   # mode None: cruise logic; "escape" / "evade"
        if extra_merge:
            extra["merge_threats"] = extra_merge
        evade_free = np.inf               # evade: arc to the first static obstacle on the path
        if state == "blocked" and p.escape and not len(peds_on_road):
            # stop on the cheapest path whose stop (standoff before its first collision) is not
            # hit; if every stop is hit, keep the one hit latest and look for a way out
            # (only moving objects can hit a stopped ego)
            movers = np.concatenate([avoid, self.rear], 0)
            movers = movers[np.hypot(movers[:, 3], movers[:, 4]) >= p.v_moving]
            t_stop, i_stop = -np.inf, i
            for j in np.argsort(np.where(pool, cost, np.inf))[:int(pool.sum())]:
                tj = self._stop_hit_time(paths, j, v, movers, free[j] - p.standoff)
                if tj > t_stop:
                    t_stop, i_stop = tj, int(j)
                if np.isinf(tj):
                    break
            i = i_stop
            walkers = movers[movers[:, 14] > 0.5]
            if np.isfinite(t_stop) and np.isfinite(
                    self._stop_hit_time(paths, i, v, walkers, free[i] - p.standoff)):
                state = "blocked_stop_hit"      # a pedestrian is involved: brake, never outrun
                extra["t_stop_hit"] = round(float(t_stop), 2)
            elif np.isfinite(t_stop):
                # the stop is hit too: check every path at the escape timing, against the followed
                # vehicles as well (the follow envelope is not applied while escaping)
                both = np.concatenate([avoid, follow, self.rear], 0)
                vlim_e, _, t_e = speed_profile(paths["kappa"], paths["arc"], v, p.v_escape,
                                               p.a_escape, p.a_brake, p.a_lat)
                hit_e, near_e = check_paths(paths, t_e, both[:, :7], half_l, half_w, p.clearance,
                                            p.horizon_s, np.diff(t_e, axis=1), self._road(both))
                clear_e = ok & (hit_e < 0)
                extra["t_stop_hit"] = round(float(t_stop), 2)
                if clear_e.any():
                    cost_e = cost - p.w_close * near_time + p.w_close * near_e
                    i = int(np.argmin(np.where(clear_e, cost_e, np.inf)))
                    state, mode, mode_lim = "escape", "escape", vlim_e
                else:
                    # shrink the horizon: the path whose first collision with a MOVING object comes
                    # latest, either timing (static ones are stopped for on the way, see below)
                    mov = both[np.hypot(both[:, 3], both[:, 4]) >= p.v_moving]
                    hit_n, _ = check_paths(paths, t, mov[:, :7], half_l, half_w, p.clearance,
                                           p.horizon_s, np.diff(t, axis=1), self._road(mov))
                    hit_e, _ = check_paths(paths, t_e, mov[:, :7], half_l, half_w, p.clearance,
                                           p.horizon_s, np.diff(t_e, axis=1), self._road(mov))
                    rows = np.arange(n_cand)
                    th_n = np.where(hit_n >= 0, t[rows, np.maximum(hit_n, 0)], np.inf)
                    th_e = np.where(hit_e >= 0, t_e[rows, np.maximum(hit_e, 0)], np.inf)
                    th = np.where(ok, np.maximum(th_n, th_e), -np.inf)
                    j = int(np.argmax(np.minimum(th, 1e6) - 1e-3 * cost))
                    if th[j] >= t_stop + p.evade_margin:
                        i, state = j, "evade"
                        mode = "escape" if th_e[j] > th_n[j] else "evade"
                        mode_lim = vlim_e if mode == "escape" else vlimit
                        extra["t_hit"] = round(float(th[j]), 2) if np.isfinite(th[j]) else None
                        static = both[np.hypot(both[:, 3], both[:, 4]) < p.v_moving]
                        one = {k: paths[k][i:i + 1] for k in ("x", "y", "yaw")}
                        hs, _ = check_paths(one, t[i:i + 1], static[:, :7], half_l, half_w,
                                            p.clearance, p.horizon_s, np.diff(t[i:i + 1], axis=1))
                        if hs[0] >= 0:
                            evade_free = float(paths["arc"][i, hs[0]])
                    else:
                        state = "blocked_stop_hit"
        if (state in ("clear", "squeeze") and p.escape and p.rear_threat and len(self.rear)
                and not len(peds_on_road)):
            movers_r = self.rear[np.hypot(self.rear[:, 3], self.rear[:, 4]) >= p.v_moving]
            one = {k: paths[k][i:i + 1] for k in ("x", "y", "yaw")}
            hr, _ = check_paths(one, t[i:i + 1], movers_r[:, :7], half_l, half_w, p.clearance,
                                p.horizon_s, np.diff(t[i:i + 1], axis=1), self._road(movers_r))
            if hr[0] >= 0 and t[i, hr[0]] <= p.rear_ttc:
                # a vehicle from behind would hit the ego soon at cruise: speed up out of its way
                both = np.concatenate([avoid, follow, self.rear], 0)
                vlim_e, _, t_e = speed_profile(paths["kappa"], paths["arc"], v, p.v_escape,
                                               p.a_escape, p.a_brake, p.a_lat)
                hit_e, near_e = check_paths(paths, t_e, both[:, :7], half_l, half_w, p.clearance,
                                            p.horizon_s, np.diff(t_e, axis=1), self._road(both))
                clear_e = ok & (hit_e < 0)
                extra["rear_hit_s"] = round(float(t[i, hr[0]]), 2)
                if clear_e.any():
                    cost_e = cost - p.w_close * near_time + p.w_close * near_e
                    i = int(np.argmin(np.where(clear_e, cost_e, np.inf)))
                    state, mode, mode_lim = "escape", "escape", vlim_e
        self.prev_target = float(paths["d_target"][i])

        # longitudinal: min of cruise / corner profile / stop envelope / follow envelope
        preview = v * p.tau
        arc_i = paths["arc"][i]
        lead = None
        if mode is not None:              # escape / evade: no stop or follow envelope
            fast = mode == "escape"
            v_target = min(p.v_escape if fast else p.v_nom, float(np.interp(preview, arc_i, mode_lim[i])))
            if np.isfinite(evade_free):   # stop before a static obstacle on the evade path
                v_target = min(v_target, math.sqrt(2.0 * p.a_brake * max(0.0, evade_free - p.standoff - preview)))
            a_hi = p.a_escape if fast else p.a_up
            accel = float(np.clip((v_target - v) / (p.tau_escape if fast else p.tau), p.a_min,
                                  a_hi if v >= p.v_start else p.a_start))
            return self._finish(accel, p.jerk_escape if fast else p.jerk_up, now, paths, i, x, y,
                                yaw, v, s0, d0, state, mode, v_target, np.inf, ok, clear, n_cand,
                                avoid, follow, lead, extra)
        v_target = min(p.v_squeeze if squeeze else p.v_nom, float(np.interp(preview, arc_i, vlimit[i])))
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
        if len(peds_on_road):
            if p.v_ped < v_target:
                v_target, reason = p.v_ped, "ped_slow"
            s_ped = float((peds_on_road[:, 7] - s0).min()) - p.ped_standoff - 0.5 * p.ego_length
            v_stop = math.sqrt(2.0 * p.a_brake * max(0.0, s_ped - preview))
            if v_stop < v_target:
                v_target, reason = v_stop, "ped_stop"
            extra["ped_gap"] = round(float((peds_on_road[:, 7] - s0).min()), 1)
        lead = self._lead(follow, s0, paths["d"][i], paths["s_rel"])
        if lead is not None:
            gap, v_lead = lead
            margin = gap - p.follow_gap - p.follow_headway * v - max(v - v_lead, 0.0) * p.tau
            v_follow = math.sqrt(max(0.0, v_lead ** 2 + 2.0 * p.a_brake * margin))
            if v_follow < v_target:
                v_target, reason = v_follow, "follow"
        accel = float(np.clip((v_target - v) / p.tau, p.a_min, p.a_up if v >= p.v_start else p.a_start))
        return self._finish(accel, p.jerk_up, now, paths, i, x, y, yaw, v, s0, d0, state, reason,
                            v_target, free[i], ok, clear, n_cand, avoid, follow, lead, extra)

    def _finish(self, accel, jerk, now, paths, i, x, y, yaw, v, s0, d0, state, reason, v_target,
                free_i, ok, clear, n_cand, avoid, follow, lead, extra):
        dt = now - self.prev_time if self.prev_time is not None else 0.2  # first cycle: one period
        accel = min(accel, self.prev_accel + jerk * max(dt, 0.0))         # rise limit (start-up jolt)
        self.prev_accel, self.prev_time = accel, now
        path_xy = np.stack([paths["x"][i], paths["y"][i]], 1)
        zeros = np.zeros(len(path_xy))
        _, curvature, _, _ = track(path_xy, zeros, zeros, paths["kappa"][i], (x, y, yaw), v)

        info = {"state": state, "reason": reason, "s": round(s0, 1), "d": round(d0, 2),
                "target_d": self.prev_target, "v": round(v, 2), "v_target": round(v_target, 2),
                "free": None if np.isinf(free_i) else round(float(free_i), 1),
                "n_ok": int(ok.sum()), "n_clear": int(clear.sum()), "n": n_cand,
                "avoid": len(avoid), "follow": len(follow),
                "lead_gap": None if lead is None else round(lead[0], 1),
                "kappa": round(curvature, 4), **extra}
        return Command(accel=accel, curvature=float(curvature), info=info, path_xy=path_xy)

    def _stop_hit_time(self, paths, i, v, rows, s_stop, dt=0.2):
        """Time of the first collision when braking to a standstill along path i at s_stop
        (or at a_stop_check if that is closer) and waiting there for the rest of the horizon;
        inf if none."""
        p = self.p
        if len(rows) == 0:
            return np.inf
        t = np.arange(0.0, p.horizon_s + 1e-9, dt)
        a = min(p.a_stop_check, max(v * v / (2.0 * max(s_stop, 0.1)), 0.3))
        s = np.where(t < v / a, v * t - 0.5 * a * t ** 2, 0.5 * v * v / a)
        arc = paths["arc"][i]
        traj = {"x": np.interp(s, arc, paths["x"][i])[None],
                "y": np.interp(s, arc, paths["y"][i])[None],
                "yaw": np.interp(s, arc, np.unwrap(paths["yaw"][i]))[None]}
        hit, _ = check_paths(traj, t[None], rows[:, :7], 0.5 * p.ego_length + p.margin_lon,
                             0.5 * p.ego_width + p.margin_lat, p.clearance, p.horizon_s,
                             np.diff(t)[None], self._road(rows))
        return float(t[hit[0]]) if hit[0] >= 0 else np.inf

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
