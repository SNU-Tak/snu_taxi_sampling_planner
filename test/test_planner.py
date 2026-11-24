import math
import time

import numpy as np
import pytest

from snu_taxi_sampling_planner.collision import boxes_overlap
from snu_taxi_sampling_planner.drivable import DrivableGrid
from snu_taxi_sampling_planner.geometry import RefLine
from snu_taxi_sampling_planner.lattice import footprint_corners, quintic_offsets
from snu_taxi_sampling_planner.planner import Params, SamplingPlanner

ROUTE = [(float(x), 0.0) for x in range(-20, 201, 2)]         # straight road along +x


def road(own=True, opposite=True, parking=True):
    """Own lane at y = 0, opposite lane at y = +3.5, parking lane at y = -3.0 (each optional)."""
    xs = np.linspace(-40, 220, 60)
    lanes = []
    if own:
        lanes.append((np.stack([xs, 0 * xs], 1), 3.5))
    if opposite:
        lanes.append((np.stack([xs[::-1], 0 * xs + 3.5], 1), 3.5))
    if parking:
        lanes.append((np.stack([xs, 0 * xs - 3.0], 1), 2.5))
    return DrivableGrid(lanes)


def planner(**kw):
    pl = SamplingPlanner(Params(**kw), road(**{k: kw.pop(k) for k in []}))
    pl.set_route(ROUTE)
    return pl


def car(oid, x, y, vx=0.0, vy=0.0, yaw=None, length=4.5, width=1.9):
    if yaw is None:
        yaw = math.atan2(vy, vx) if math.hypot(vx, vy) > 0.1 else 0.0
    return [oid, x, y, yaw, vx, vy, length, width]


def objs(*rows):
    return np.asarray(rows, float).reshape(-1, 8)


# ── geometry ──────────────────────────────────────────────────────────────────
def test_refline_projection_and_curvature():
    ref = RefLine(ROUTE)
    s, d = ref.project(50.0, 1.2)
    assert s == pytest.approx(70.0, abs=0.1) and d == pytest.approx(1.2, abs=1e-6)
    R = 20.0
    a = np.linspace(0, math.pi, 80)
    circle = RefLine(np.stack([R * np.cos(a), R * np.sin(a)], 1))
    mid = circle.kappa[len(circle.kappa) // 4: -len(circle.kappa) // 4]
    assert np.median(mid) == pytest.approx(1.0 / R, rel=0.05)
    x, y = circle.to_xy(np.array([circle.length / 2]), np.array([1.0]))   # left of a CCW arc = inward
    assert math.hypot(x[0], y[0]) == pytest.approx(R - 1.0, abs=0.1)


def test_quintic_boundary_conditions():
    s = np.linspace(0, 20, 401)
    d, dT, L = quintic_offsets(0.5, 0.1, [3.0], [20.0], s)
    assert d[0, 0] == pytest.approx(0.5) and d[0, -1] == pytest.approx(3.0, abs=1e-9)
    slope = np.gradient(d[0], s)
    assert slope[0] == pytest.approx(0.1, abs=1e-2) and abs(slope[-1]) < 1e-2


def test_box_overlap():
    a = footprint_corners(np.array([0.0]), np.array([0.0]), np.array([0.0]), 2.0, 1.0)
    b_hit = footprint_corners(np.array([3.5]), np.array([0.5]), np.array([0.3]), 2.0, 1.0)
    b_far = footprint_corners(np.array([0.0]), np.array([2.5]), np.array([0.0]), 2.0, 1.0)
    assert boxes_overlap(a, b_hit)[0] and not boxes_overlap(a, b_far)[0]


# ── scenes ────────────────────────────────────────────────────────────────────
def make(own=True, opposite=True, parking=True, **params):
    pl = SamplingPlanner(Params(**params), road(own, opposite, parking))
    pl.set_route(ROUTE)
    return pl


def test_empty_road_keeps_lane_and_cruises():
    c = make().plan((0.0, 0.0, 0.0, 4.0), objs(), now=0.0)
    assert c.info["state"] == "clear" and c.info["target_d"] == 0.0
    assert c.accel > 0.0 and abs(c.curvature) < 1e-3 and not c.stop_request


def test_parked_car_is_passed_through_free_space():
    c = make().plan((0.0, 0.0, 0.0, 5.0), objs(car(1, 30.0, 0.0)), now=0.0)
    assert c.info["state"] == "clear" and abs(c.info["target_d"]) >= 2.0
    assert c.info["v_target"] > 3.0


def test_parked_car_with_the_opposite_lane_busy_and_no_parking_lane_stops():
    # the oncoming car starts 60.1 m away, just outside the default object_range (60 m)
    pl = make(parking=False, object_range=float("inf"))
    c = pl.plan((0.0, 0.0, 0.0, 5.0), objs(car(1, 30.0, 0.0), car(2, 60.0, 3.5, vx=-6.0)), now=0.0)
    assert c.info["state"] == "blocked" and c.info["target_d"] == 0.0 and c.info["free"] is not None
    # closer: on the braking envelope, staying in the own lane
    c = pl.plan((12.0, 0.0, 0.0, 5.0), objs(car(1, 30.0, 0.0), car(2, 50.0, 3.5, vx=-6.0)), now=0.2)
    assert c.info["state"] == "blocked" and c.info["target_d"] == 0.0
    assert c.info["reason"] == "stop" and c.accel < -1.0


def test_objects_beyond_object_range_are_ignored():
    # perception sends every object in the world; the planner keeps object_range around the ego
    lead = objs(car(1, 15.0, 0.0, vx=3.0))
    for rng, follows in ((60.0, True), (10.0, False)):
        c = make(object_range=rng).plan((0.0, 0.0, 0.0, 5.0), lead, now=0.0)
        assert (c.info["reason"] == "follow") == follows, (rng, c.info)


def test_moving_lead_is_followed_not_passed():
    c = make().plan((0.0, 0.0, 0.0, 5.0), objs(car(1, 15.0, 0.0, vx=3.0)), now=0.0)
    assert c.info["target_d"] == 0.0 and c.info["reason"] == "follow" and c.accel < 0.0


def test_just_stopped_lead_is_still_followed():
    pl = make()
    pl.plan((0.0, 0.0, 0.0, 5.0), objs(car(1, 25.0, 0.0, vx=3.0)), now=0.0)
    c = pl.plan((0.0, 0.0, 0.0, 4.0), objs(car(1, 25.0, 0.0)), now=1.0)       # stopped 1 s ago
    assert c.info["target_d"] == 0.0 and c.info["follow"] == 1 and c.info["avoid"] == 0
    c = pl.plan((0.0, 0.0, 0.0, 0.0), objs(car(1, 25.0, 0.0)), now=5.0)       # stopped 4 s ago
    assert abs(c.info["target_d"]) >= 2.0


def test_oncoming_car_invading_the_lane_is_avoided_to_the_right():
    invader = car(2, 45.0, 1.4, vx=-6.0)            # 1.4 m over the centre line toward the ego
    c = make(opposite=True, parking=True).plan((0.0, 0.0, 0.0, 5.5), objs(invader), now=0.0)
    assert c.info["state"] == "clear" and c.info["target_d"] < 0.0


def test_follower_behind_is_ignored():
    c = make().plan((0.0, 0.0, 0.0, 5.0), objs(car(1, -8.0, 0.0, vx=7.0)), now=0.0)
    assert c.info["target_d"] == 0.0 and c.info["reason"] == "cruise"


def test_stops_at_the_goal():
    pl = make()
    c = pl.plan((0.0, 0.0, 0.0, 5.0), objs(), now=0.0, goal_s=pl.ref.project(10.0, 0.0)[0])
    assert c.info["reason"] == "goal" and c.accel < 0.0
    c = pl.plan((8.5, 0.0, 0.0, 2.0), objs(), now=0.2, goal_s=pl.ref.project(10.0, 0.0)[0])
    assert c.accel < -1.5                                  # 1.5 m before the goal at 2 m/s


def test_off_route_requests_a_stop():
    assert make().plan((0.0, 12.0, 0.0, 2.0), objs(), now=0.0).stop_request


def test_cycle_time_with_many_objects():
    rng = np.random.default_rng(0)
    rows = [car(i, rng.uniform(-30, 120), rng.choice([-3.0, 3.5, 8.0]), vx=rng.choice([0.0, -5.0]))
            for i in range(40)]
    pl = make()
    pl.plan((0.0, 0.0, 0.0, 5.0), objs(*rows), now=0.0)
    t0 = time.perf_counter()
    for k in range(5):
        pl.plan((0.0, 0.0, 0.0, 5.0), objs(*rows), now=0.2 * k)
    assert (time.perf_counter() - t0) / 5 < 0.1          # 5 Hz budget is 0.2 s


def test_starts_from_a_standstill():
    """The target comes from the speed limit along the path, not the expected speed (which
    starts at the current speed): at a standstill the planner must still ask to move."""
    pl = make()
    c = pl.plan((0.0, 0.0, 0.0, 0.0), objs(), now=0.0)
    assert c.info["v_target"] > 5.0 and c.accel == pytest.approx(0.5)  # jerk_up x one period
    for k in range(1, 6):
        c = pl.plan((0.0, 0.0, 0.0, 0.0), objs(), now=0.2 * k)
    assert c.accel == pytest.approx(Params().a_start)            # low-speed start cap
    for k in range(6, 12):                                       # rises 0.5 m/s^2 per 0.2 s cycle
        c = pl.plan((0.0, 0.0, 0.0, 2.0), objs(), now=0.2 * k)
    assert c.accel == pytest.approx(Params().a_up)


def test_slows_before_a_tight_corner():
    a = np.linspace(-math.pi / 2, 0.0, 40)
    route = [(float(x), -12.0) for x in range(-40, 0, 2)] + [(12.0 * math.cos(t), 12.0 * math.sin(t)) for t in a]
    pl = SamplingPlanner(Params(), None)
    pl.set_route(route)
    c = pl.plan((-8.0, -12.0, 0.0, 5.5), objs(), now=0.0)        # 8 m before a R 12 m corner:
    assert c.info["v_target"] == pytest.approx(5.56)            # braking at 2 m/s^2 can wait
    c = pl.plan((-2.0, -12.0, 0.0, 5.5), objs(), now=0.2)        # 2 m before it
    assert c.info["v_target"] < 5.2 and c.accel < 0.0          # sqrt(2.0 * 12) = 4.9 m/s cap
