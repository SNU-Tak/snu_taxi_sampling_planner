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
    # the oncoming car starts 60.1 m away (the range is not what this test is about)
    pl = make(parking=False, object_range_max=float("inf"))
    c = pl.plan((0.0, 0.0, 0.0, 5.0), objs(car(1, 30.0, 0.0), car(2, 60.0, 3.5, vx=-6.0)), now=0.0)
    assert c.info["state"] == "blocked" and c.info["target_d"] == 0.0 and c.info["free"] is not None
    # closer: on the braking envelope, staying in the own lane
    c = pl.plan((12.0, 0.0, 0.0, 5.0), objs(car(1, 30.0, 0.0), car(2, 50.0, 3.5, vx=-6.0)), now=0.2)
    assert c.info["state"] == "blocked" and c.info["target_d"] == 0.0
    assert c.info["reason"] == "stop" and c.accel < -1.0


def test_objects_beyond_object_range_are_ignored():
    # perception sends every object in the world; the planner keeps the PlanT range
    lead = objs(car(1, 15.0, 0.0, vx=3.0))
    for rng, follows in ((64.0, True), (10.0, False)):
        c = make(object_range_max=rng).plan((0.0, 0.0, 0.0, 5.0), lead, now=0.0)
        assert (c.info["reason"] == "follow") == follows, (rng, c.info)


def test_object_range_is_the_plant_ellipse_within_64_m():
    # default (PlanT v9, 2026-12-01): ellipse 50 m behind / to the side, x2 ahead, cut to a 64 m
    # circle -> 64 m ahead, 50 m to the side and behind
    def used(x, y):
        return make().plan((0.0, 0.0, 0.0, 5.0), objs(car(1, x, y)), now=0.0).info["avoid"] == 1
    assert used(63.0, 0.0) and not used(65.0, 0.0)              # ahead: the circle
    assert used(10.0, 49.0) and not used(10.0, 51.0)            # side: the ellipse
    assert used(-49.0, 2.0) and not used(-51.0, 2.0)            # behind
    assert used(55.0, 30.0)                                     # front diagonal inside both
    assert not used(45.0, 45.0)                                 # in the circle (63.6 m), outside the ellipse
    assert not used(60.0, 30.0)                                 # in the ellipse, outside the circle (67 m)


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
    # closing 2 m/s from 20 m behind: a hit only after rear_ttc -> the follower's business
    c = make().plan((0.0, 0.0, 0.0, 5.0), objs(car(1, -20.0, 0.0, vx=7.0)), now=0.0)
    assert c.info["target_d"] == 0.0 and c.info["reason"] == "cruise" and c.info["state"] == "clear"


def test_fast_vehicle_close_behind_is_escaped_by_speeding_up():
    # closing 3 m/s from 8 m behind (bumper gap ~3.9 m): hit in ~1.3 s at cruise -> escape
    c = make().plan((0.0, 0.0, 0.0, 5.0), objs(car(1, -8.0, 0.0, vx=8.0)), now=0.0)
    assert c.info["state"] == "escape" and c.info["rear_hit_s"] <= Params().rear_ttc and c.accel > 0.0


def test_car_merging_alongside_is_checked_not_dropped():
    # a car level with the ego (centre 1 m behind) in the parking lane, angling into the own lane
    pl = make()
    merger = car(1, -1.0, -3.0, vx=5.5, vy=1.2)
    avoid, follow = pl.classify(pl.ref.project(0.0, 0.0)[0], objs(merger), 0.0)
    assert len(avoid) == 1 and len(follow) == 0 and len(pl.rear) == 0
    c = pl.plan((0.0, 0.0, 0.0, 5.0), objs(merger), now=0.0)
    assert c.info["state"] != "clear" or c.info["target_d"] > 0.0      # yields or moves away
    # a car level with the ego driving straight in the neighbour lane does not stop it
    c = make().plan((0.0, 0.0, 0.0, 5.0), objs(car(2, -1.0, -3.0, vx=5.0)), now=0.0)
    assert c.info["state"] == "clear" and c.info["v_target"] > 5.0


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


# ── escape (hard speed-up when stopping is hit anyway) ───────────────────────
def crossing(x, y0, vy=6.0):
    return car(9, x, y0, vy=vy)                       # crosses every lane from the right


def test_crossing_car_that_a_stop_avoids_is_waited_for():
    # a slow 12 m bus crossing 12 m ahead covers every lane for seconds: braking stops well before
    bus = car(9, 12.0, -6.0, vy=2.0, length=12.0, width=2.5)
    c = make().plan((0.0, 0.0, 0.0, 5.5), objs(bus), now=0.0)
    assert c.info["state"] == "blocked" and c.accel < 0.0


def test_crossing_car_that_hits_the_stop_is_escaped_by_speeding_up():
    # 6.5 m ahead: braking at 3 m/s^2 ends 5 m on, inside its sweep; at cruise the ego is hit
    # too, at 2.5 m/s^2 up to 30 km/h its tail clears the car's line in time
    pl = make()
    c = pl.plan((0.0, 0.0, 0.0, 5.5), objs(crossing(6.5, -12.0)), now=0.0)
    assert c.info["state"] == "escape" and c.info["reason"] == "escape"
    assert c.accel == pytest.approx(Params().jerk_escape * 0.2)       # rise limit, first cycle
    c = pl.plan((1.2, 0.0, 0.0, 5.7), objs(crossing(6.5, -10.8)), now=0.2)
    assert c.info["state"] == "escape" and c.accel == pytest.approx(2 * Params().jerk_escape * 0.2)
    c = pl.plan((2.4, 0.0, 0.0, 6.1), objs(crossing(6.5, -9.6)), now=0.4)
    assert c.info["state"] == "escape" and c.accel == pytest.approx(Params().a_escape)
    assert c.info["v_target"] == pytest.approx(Params().v_escape, abs=0.05)


def test_escape_can_be_switched_off():
    c = make(escape=False).plan((0.0, 0.0, 0.0, 5.5), objs(crossing(6.5, -12.0)), now=0.0)
    assert c.info["state"] == "blocked" and c.accel < 0.0


def test_no_escape_when_speeding_up_is_hit_too():
    # 2 m ahead and about to enter the lane: nothing clears it
    c = make().plan((0.0, 0.0, 0.0, 5.5), objs(crossing(3.0, -5.0)), now=0.0)
    assert c.info["state"] == "blocked_stop_hit" and c.accel < 0.0


def test_trapped_in_the_opposite_lane_evades_toward_the_own_lane():
    # in the opposite lane at 3 m/s, a bus 20 m ahead in the own lane, an oncoming car 25 m away:
    # no path is clear at either timing and every stop is hit (~3.2 s); the path back to the own
    # lane only meets the (static) bus, so it is taken and the ego stops behind the bus on it
    pl = make(parking=False)
    bus = car(1, 20.0, 0.0, length=12.0, width=2.5)
    c = pl.plan((0.0, 3.5, 0.0, 3.0), objs(bus, car(2, 25.0, 3.5, vx=-6.0)), now=0.0)
    assert c.info["state"] == "evade" and c.info["target_d"] < 1.0
    assert c.info["t_hit"] is None and c.info["t_stop_hit"] < 4.0     # no moving object meets it
    assert c.info["v_target"] < 4.5                     # stop envelope for the bus (14 m - standoff)


def test_trapped_further_back_returns_and_stops_behind_the_bus():
    # same, but the oncoming car is 35 m away: stopping back in the own lane is safe -> blocked
    pl = make(parking=False)
    bus = car(1, 20.0, 0.0, length=12.0, width=2.5)
    c = pl.plan((0.0, 3.5, 0.0, 3.0), objs(bus, car(2, 35.0, 3.5, vx=-6.0)), now=0.0)
    assert c.info["state"] == "blocked" and c.info["target_d"] <= 0.5 and "t_stop_hit" not in c.info


def test_a_parked_car_never_makes_the_stop_unsafe():
    # standing 1 m behind a parked car (inside the margins): only moving objects can hit a stop
    c = make(parking=False, opposite=False).plan((0.0, 0.0, 0.0, 0.0), objs(car(1, 5.6, 0.0)), now=0.0)
    assert c.info["state"] == "blocked" and c.accel <= 0.0


# ── prediction along the road ─────────────────────────────────────────────────
def arc_route(r=40.0):
    a = np.linspace(-math.pi / 2, math.pi / 2, 200)          # left-hand bend, centre (0, 0)
    return [(r * math.cos(t), r * math.sin(t)) for t in a]


def test_oncoming_car_on_a_bend_is_predicted_along_its_lane():
    from snu_taxi_sampling_planner.collision import predict
    pl = SamplingPlanner(Params(), None)
    pl.set_route(arc_route())
    # oncoming car on the left lane (d = +3.5, radius 36.5) at the bend apex, 6 m/s
    rows = objs(car(7, 36.5, 0.0, vy=-6.0, yaw=-math.pi / 2))
    avoid, _ = pl.classify(0.0, rows, 0.0)
    assert avoid[0, 10] == 1.0                                # road prediction
    t = np.array([0.0, 2.0, 4.0])
    px, py, _ = predict(avoid[:, :7], t, 8.0, pl._road(avoid))
    r = np.hypot(px[:, 0], py[:, 0])
    assert np.allclose(r, 36.5, atol=0.1)                     # stays in its lane
    sx, sy, _ = predict(avoid[:, :7], t, 8.0)                 # straight line leaves the bend
    assert np.hypot(sx[-1, 0], sy[-1, 0]) - 36.5 > 0.5


def test_crossing_traffic_keeps_the_straight_line_prediction():
    pl = make()
    avoid, _ = pl.classify(0.0, objs(car(9, 20.0, -8.0, vy=6.0)), 0.0)
    assert avoid[0, 10] == 0.0


def test_lane_invader_keeps_its_offset_on_a_bend():
    # D1 style: an oncoming car 0.6 m over the centre line through the bend
    from snu_taxi_sampling_planner.collision import predict
    pl = SamplingPlanner(Params(), None)
    pl.set_route(arc_route())
    d = 1.75 + 1.0 - 0.6                                      # body edge 0.6 m into the ego lane
    rows = objs(car(7, 40.0 - d, 0.0, vy=-6.0, yaw=-math.pi / 2))
    avoid, _ = pl.classify(0.0, rows, 0.0)
    px, py, _ = predict(avoid[:, :7], np.array([3.0]), 8.0, pl._road(avoid))
    assert abs(np.hypot(px[0, 0], py[0, 0]) - (40.0 - d)) < 0.1


def test_tight_gap_beside_an_invading_oncoming_car_is_squeezed_through_slowly():
    # parked row on the right (edge at -1.65 m), an oncoming car 0.8 m over the centre line
    # (edge at +0.9 m): 2.55 m gap, too little for the 0.4 m side margins but enough for 0.2 m
    parked = [car(10 + k, 8.0 + 7.0 * k, -2.9, width=2.5) for k in range(8)]
    c = make().plan((0.0, 0.0, 0.0, 5.0), objs(*parked, car(2, 45.0, 2.0, vx=-6.0)), now=0.0)
    assert c.info["state"] == "squeeze" and c.info["v_target"] == pytest.approx(Params().v_squeeze)
    assert c.info["target_d"] < 0.0


def test_corner_near_the_road_edge_costs_but_is_allowed():
    # no parking lane: the own-lane right edge is at -1.75 m, so d <= -0.75 puts a corner within
    # edge_margin of it: allowed, chosen only when an invading oncoming car needs it
    pl = make(parking=False)
    c = pl.plan((0.0, 0.0, 0.0, 5.0), objs(), now=0.0)
    assert c.info["target_d"] == 0.0
    c = pl.plan((0.0, 0.0, 0.0, 5.0), objs(car(2, 45.0, 2.1, vx=-6.0)), now=0.2)
    assert c.info["state"] in ("clear", "squeeze") and c.info["target_d"] < 0.0


def test_drivable_clearance_is_the_outer_road_edge():
    g = road(parking=True)                      # own lane |y| <= 1.75, parking -4.25 .. -1.75
    assert g.clearance(50.0, -1.75) == pytest.approx(1.25, abs=0.01)    # lane line inside the road
    assert g.clearance(50.0, -3.8) == pytest.approx(0.45, abs=0.15)
    assert g.clearance(50.0, 4.95) == pytest.approx(0.3, abs=0.15)       # opposite lane outer edge 5.25
    assert g.clearance(50.0, 6.0) == 0.0


def test_overtaking_a_bus_does_not_hug_the_road_edge():
    # Bicee B / B301 dt -6 (12-01): a bus over the lane line pushed the ego to d = 4 with a corner
    # 0.2 m from the curb to keep 1 m from the bus; the edge cost now outweighs that
    pl = make(parking=False)
    bus = car(1, 25.0, 0.6, length=12.0, width=2.5)
    for k in range(40):                         # long enough for the bus to count as static
        c = pl.plan((0.0, 0.0, 0.0, 4.0), objs(bus), now=0.2 * k)
    assert c.info["state"] in ("clear", "squeeze") and 2.5 <= c.info["target_d"] <= 3.5
    xy = c.path_xy
    yaw = np.arctan2(np.gradient(xy[:, 1]), np.gradient(xy[:, 0]))
    corners = footprint_corners(xy[:, 0], xy[:, 1], yaw, 3.63 / 2, 1.90 / 2)
    assert pl.drivable.clearance(corners[..., 0], corners[..., 1]).min() >= 0.3


def bay_departure(bus_x0, steps):
    """Ego standing in the parking lane (d = -3) with cars 10 m ahead and 1.5 m behind; two buses
    in the own lane coming from behind at 7 m/s, 20 m apart (the 12-02 Bpowerd / Biceed case)."""
    pl = make()
    ahead, behind = car(1, 15.7, -3.0), car(3, -5.7, -3.0)
    out = []
    for k in steps:
        bx = bus_x0 + 7.0 * 0.2 * k
        o = objs(ahead, behind, car(2, bx, 0.0, vx=7.0, length=12.0, width=2.5),
                 car(4, bx - 20.0, 0.0, vx=7.0, length=12.0, width=2.5))
        out.append((bx, pl.plan((0.0, -3.0, 0.0, 0.0), o, now=0.2 * k)))
    return out


def test_leaving_a_bay_waits_for_the_buses_from_behind():
    for bx, c in bay_departure(-20.0, range(0, 40, 4)):
        if bx - 20.0 + 6.0 < 0.0:                     # the second bus's front is still behind the ego
            # waits in the bay: blocked, on a path that stays in the bay (it may creep straight
            # toward the car ahead, never edge toward the lane)
            assert c.info["state"].startswith("blocked"), (bx, c.info)
            assert c.info["target_d"] <= -2.75 or c.accel <= 0.05, (bx, c.info)


def test_leaving_a_bay_merges_once_the_buses_are_past():
    bx, c = bay_departure(-20.0, [60])[0]
    assert c.info["state"] == "clear" and c.info["target_d"] >= 0.0 and c.accel > 0.0


def test_a_follower_in_the_own_lane_does_not_stop_the_ego():
    # a car behind in the ego's own lane is its follower, not a merge threat
    pl = make()
    c = pl.plan((0.0, 0.0, 0.0, 5.0), objs(car(2, -12.0, 0.0, vx=7.0)), now=0.0)
    assert c.info["state"] == "clear" and c.info.get("merge_threats") is None


# ── pedestrians ───────────────────────────────────────────────────────────────
def walker(oid, x, y, vx=0.0, vy=0.0):
    return car(oid, x, y, vx=vx, vy=vy, length=0.6, width=0.6) + [Params().ped_class]


def test_pedestrian_on_the_road_ahead_slows_to_10_kmh_and_stops_short_of_it():
    pl = make()
    c = pl.plan((0.0, 0.0, 0.0, 5.5), objs9(walker(5, 28.0, 3.5)), now=0.0)   # opposite lane
    assert c.info["reason"] in ("ped_slow", "ped_stop") and c.info["v_target"] <= Params().v_ped
    c = pl.plan((17.0, 0.0, 0.0, 2.8), objs9(walker(5, 28.0, 3.5)), now=0.2)
    assert c.info["reason"] == "ped_stop" and c.accel < 0.0
    # stopped 7 m (front bumper) short of it: holds
    x_stop = 28.0 - Params().ped_standoff - 0.5 * Params().ego_length
    c = pl.plan((x_stop, 0.0, 0.0, 0.0), objs9(walker(5, 28.0, 3.5)), now=0.4)
    assert c.info["v_target"] == 0.0


def test_pedestrian_on_the_sidewalk_is_passed_at_cruise():
    # sidewalk right of the parking lane (y = -5.5): not drivable
    c = make().plan((0.0, 0.0, 0.0, 5.5), objs9(walker(5, 15.0, -5.5)), now=0.0)
    assert c.info["reason"] == "cruise" and c.info["v_target"] > 5.0


def test_pedestrian_beyond_the_range_does_not_slow():
    c = make().plan((0.0, 0.0, 0.0, 5.5), objs9(walker(5, 45.0, 3.5)), now=0.0)
    assert c.info["reason"] == "cruise"


def test_pedestrian_is_never_outrun():
    # a running pedestrian from the right that hits the stop: a vehicle there would be escaped
    # from by speeding up; a pedestrian is braked for
    run = walker(9, 6.0, -6.0, vy=4.0)
    as_car = make(ped_class=99).plan((0.0, 0.0, 0.0, 5.5), objs9(run), now=0.0)
    assert as_car.info["state"] == "escape"
    c = make().plan((0.0, 0.0, 0.0, 5.5), objs9(run), now=0.0)
    assert c.info["state"] == "blocked_stop_hit" and c.accel < 0.0


def test_walking_pedestrian_is_not_followed():
    pl = make()
    avoid, follow = pl.classify(0.0, objs9(walker(5, 10.0, 0.0, vx=1.5)), 0.0)
    assert len(follow) == 0 and len(avoid) == 1 and avoid[0, 14] == 1.0 and avoid[0, 10] == 0.0


def objs9(*rows):
    return np.asarray(rows, float).reshape(-1, 9)


# ── pedestrians setting off while the ego is already crossing (user 2026-12-02) ───────────────
def test_walker_setting_off_when_the_ego_is_already_on_the_crosswalk_is_not_braked_for():
    # 5.5 m/s, a walker 2 m ahead of the front bumper starts from the far side of the opposite lane:
    # the ego could not stop before its line at 3 m/s^2 and clears it long before the walker arrives
    pl = make()
    x_ped = 0.5 * Params().ego_length + 2.0
    c = pl.plan((0.0, 0.0, 0.0, 5.5), objs9(walker(5, x_ped, 4.5, vy=-1.25)), now=0.0)
    assert not c.info["reason"].startswith("ped") and c.info["v_target"] > 5.0


def test_walker_beside_the_ego_body_does_not_hold_it():
    # stopped at a crosswalk, a walker passes beside the body (behind the front bumper): it is no
    # reason to stay (the 12-02 group cases: the ego waited and the next walkers hit its side)
    pl = make()
    c = pl.plan((0.0, 0.0, 0.0, 0.0), objs9(walker(5, 0.5, 2.6, vy=1.25)), now=0.0)
    assert not c.info["reason"].startswith("ped")


def test_walker_moving_away_from_the_corridor_is_not_braked_for():
    pl = make()
    c = pl.plan((0.0, 0.0, 0.0, 5.5), objs9(walker(5, 25.0, 3.0, vy=1.25)), now=0.0)
    assert not c.info["reason"].startswith("ped")


def test_walker_heading_into_the_lane_ahead_is_still_braked_for():
    pl = make()
    c = pl.plan((0.0, 0.0, 0.0, 5.5), objs9(walker(5, 25.0, 4.0, vy=-1.25)), now=0.0)
    assert c.info["reason"] in ("ped_slow", "ped_stop")


def test_slow_walker_on_the_road_is_assumed_to_speed_up():
    # P302 dash (12-02): 0.8 m/s across the parking lane toward the ego lane, 11 m ahead; at 0.8 m/s
    # the ego would clear first (3.3 s vs 2.3 + 0.5 s), at 1.25 m/s (the floor, 2.1 s) it would not
    pl = make()
    c = pl.plan((0.0, 0.0, 0.0, 5.7), objs9(walker(5, 11.0, -4.1, vy=0.8)), now=0.0)
    assert c.info["reason"] in ("ped_slow", "ped_stop")


def test_a_car_merging_in_from_behind_does_not_stop_the_ego_in_its_lane():
    # J17 dt +1.5 (smoke 12-02): a car from a side road behind-left merges into the ego lane; the
    # merge check must not block the ego's own lane (it stopped and was rear-ended)
    pl = make()
    c = pl.plan((0.0, 0.0, 0.0, 5.6), objs(car(2, -6.0, 4.0, vx=5.0, vy=-1.5)), now=0.0)
    assert not c.info["state"].startswith("blocked") and c.accel > -1.0


def test_walker_hesitating_at_the_curb_close_ahead_is_braked_for_hard():
    # P06 hesitate ttc 1 (full run 12-03): a walker standing at the lane edge 4.7 m ahead of the bumper at
    # 5.55 m/s; it cannot be stopped for at 3 m/s^2 but can at 6: brake, do not drive on past it
    pl = make()
    c = pl.plan((0.0, 1.1, 0.0, 5.55), objs9(walker(5, 3.63 / 2 + 4.7, -2.05)), now=0.0)
    assert c.info["reason"] == "ped_stop" and c.info["v_target"] == 0.0
