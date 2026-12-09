"""Sampling planner node -> /planning/<ego>/command (accel, curvature) at 5 Hz.

Same inputs and output as the RL planner node (snu_taxi_rl_planner): localization odometry, the
route_planner centre route, the CARLA GT objects, the goal; snu_taxi_actuation turns the command
into wheel angles. Started by snu_taxi_ad_carla.launch.py with planner:=sampling.
"""
import json
import math
import os
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from snu_taxi_interfaces.msg import GoalRequest, ObjectStateArray, PlannerCommand
from std_msgs.msg import String

from .drivable import DEFAULT_TYPES, DrivableGrid
from .planner import Params, SamplingPlanner


def _yaw(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class SamplingPlannerNode(Node):
    def __init__(self):
        super().__init__("sampling_planner")
        p = lambda name, default: self.declare_parameter(name, default).value  # noqa: E731
        ego = p("ego_role_name", "ego_vehicle")
        params = Params(v_nom=p("v_nom", Params.v_nom), a_brake=p("a_brake", Params.a_brake),
                        a_up=p("a_up", Params.a_up), standoff=p("standoff", Params.standoff),
                        object_range=p("object_range", Params.object_range),
                        object_range_front_scale=p("object_range_front_scale",
                                                   Params.object_range_front_scale),
                        object_range_max=p("object_range_max", Params.object_range_max),
                        escape=p("escape", Params.escape), v_escape=p("v_escape", Params.v_escape),
                        a_escape=p("a_escape", Params.a_escape),
                        jerk_escape=p("jerk_escape", Params.jerk_escape),
                        a_stop_check=p("a_stop_check", Params.a_stop_check),
                        evade_margin=p("evade_margin", Params.evade_margin),
                        road_prediction=p("road_prediction", Params.road_prediction),
                        ped_range=p("ped_range", Params.ped_range), v_ped=p("v_ped", Params.v_ped),
                        ped_standoff=p("ped_standoff", Params.ped_standoff),
                        rear_threat=p("rear_threat", Params.rear_threat),
                        rear_ttc=p("rear_ttc", Params.rear_ttc))
        gx, gy = p("goal_x", float("nan")), p("goal_y", float("nan"))
        self.goal = (gx, gy) if math.isfinite(gx) and math.isfinite(gy) else None
        decision_hz = p("decision_hz", 5.0)
        map_dir = p("map_dir", "")
        lane_types = tuple(p("drivable_lane_types", list(DEFAULT_TYPES)))
        drivable = DrivableGrid.from_map_dir(map_dir, lane_types) if map_dir else None
        self.planner = SamplingPlanner(params, drivable)
        self.get_logger().info(
            f"sampling planner: v_nom {params.v_nom:.2f} m/s, {decision_hz:.0f} Hz, "
            f"objects in the PlanT ellipse {params.object_range:g} m x{params.object_range_front_scale:g} "
            f"ahead within {params.object_range_max:g} m, escape "
            + (f"to {params.v_escape:.2f} m/s at {params.a_escape:g} m/s^2, " if params.escape else "off, ")
            + (f"drivable {', '.join(lane_types)} lanes of {map_dir}" if drivable
               else "no drivable area (map_dir empty)"))

        self.odom = None
        self.objects = np.zeros((0, 9))
        self.reached = False
        self.status = {}
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Odometry, p("odom_topic", f"/localization/{ego}/odometry"),
                                 self._on_odom, qos_profile_sensor_data)
        self.create_subscription(Path, p("route_topic", f"/perception/{ego}/route/center"),
                                 self._on_route, latched)
        self.create_subscription(ObjectStateArray, p("objects_topic", "/perception/objects"),
                                 self._on_objects, 10)
        self.create_subscription(GoalRequest, p("goal_topic", f"/route_planner/{ego}/goal_request"),
                                 self._on_goal, 10)
        self.cmd_pub = self.create_publisher(
            PlannerCommand, p("command_topic", f"/planning/{ego}/command"), 10)
        self.status_pub = self.create_publisher(String, f"/sampling_planner/{ego}/status", 10)
        self.path_pub = self.create_publisher(Path, f"/sampling_planner/{ego}/path", 1)
        self.create_timer(1.0 / decision_hz, self._timed(self._decide))
        self.create_timer(1.0, self._log)

    # --- inputs
    def _on_odom(self, m):
        v = math.hypot(m.twist.twist.linear.x, m.twist.twist.linear.y)
        self.odom = (m.pose.pose.position.x, m.pose.pose.position.y, _yaw(m.pose.pose.orientation), v)

    def _on_route(self, m):
        xy = [(ps.pose.position.x, ps.pose.position.y) for ps in m.poses]
        try:
            self.planner.set_route(xy)
        except ValueError as exc:
            self.get_logger().warn(f"route ignored: {exc}")

    def _on_objects(self, m):
        # /perception/objects: map frame, absolute velocities, ego removed, dx / dy full size,
        # no range limit (plan() keeps the PlanT ellipse within object_range_max)
        rows = [[o.object_id, o.x, o.y, o.yaw, o.vx, o.vy, max(o.dx, 0.1), max(o.dy, 0.1),
                 o.class_id if o.object_classified else -1] for o in m.objects]
        self.objects = np.asarray(rows, dtype=np.float64).reshape(-1, 9)

    def _on_goal(self, m):
        if m.named_goal_id:
            return
        goal = (m.pose.pose.position.x, m.pose.pose.position.y)
        if self.goal is None or math.hypot(goal[0] - self.goal[0], goal[1] - self.goal[1]) > 0.5:
            self.get_logger().info(f"new goal ({goal[0]:.2f}, {goal[1]:.2f})")
            self.goal, self.reached = goal, False

    def _goal_s(self, s_ego):
        """Goal arc length on the reference, if the goal lies on it ahead of the vehicle."""
        ref = self.planner.ref
        if self.goal is None or ref is None:
            return None
        s_g, d_g = ref.project(*self.goal)
        if abs(d_g) > 6.0 or s_g < s_ego - 2.0:
            return None
        return s_g

    # --- 5 Hz decision
    def _timed(self, fn):
        """fn itself, or with SNU_TAXI_TIMING_DIR set: fn that appends its wall time [ms] per call to
        <dir>/<node>_<pid>.csv (decision-cycle compute time; off by default)."""
        out = os.environ.get("SNU_TAXI_TIMING_DIR")
        if not out:
            return fn
        os.makedirs(out, exist_ok=True)
        log = open(os.path.join(out, f"{self.get_name()}_{os.getpid()}.csv"), "a", buffering=1)

        def timed():
            t = time.perf_counter()
            fn()
            log.write(f"{(time.perf_counter() - t) * 1e3:.3f}\n")
        return timed

    def _decide(self):
        if self.odom is None or self.planner.ref is None or self.reached:
            self._publish(stop=True)
            return
        x, y, yaw, v = self.odom
        s_ego, _ = self.planner.ref.project(x, y)
        goal_s = self._goal_s(s_ego)
        if goal_s is not None and goal_s - s_ego < 1.0 and v < 0.3:
            self.reached = True
            self.get_logger().info(f"goal reached ({goal_s - s_ego:.2f} m along the route)")
            self._publish(stop=True)
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        cmd = self.planner.plan(self.odom, self.objects, now, goal_s)
        self._publish(cmd.accel, cmd.curvature, cmd.stop_request)
        state, prev = cmd.info.get("state"), self.status.get("state")
        if state != prev and ({"escape", "evade"} & {state, prev} or state == "blocked_stop_hit"):
            self.get_logger().warn("sampling " + " ".join(f"{k}={v}" for k, v in cmd.info.items()))
        self.status = cmd.info
        self.status_pub.publish(String(data=json.dumps(cmd.info)))
        if cmd.path_xy is not None:
            self._publish_path(cmd.path_xy)

    def _publish(self, a=0.0, kappa=0.0, stop=False):
        msg = PlannerCommand()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "map"
        msg.accel, msg.curvature, msg.stop_request = float(a), float(kappa), bool(stop)
        self.cmd_pub.publish(msg)

    def _publish_path(self, xy):
        path = Path()
        path.header.stamp = self.get_clock().now().to_msg()
        path.header.frame_id = "map"
        for px, py in xy[::4]:
            ps = PoseStamped()
            ps.header = path.header
            ps.pose.position.x, ps.pose.position.y = float(px), float(py)
            ps.pose.orientation.w = 1.0
            path.poses.append(ps)
        self.path_pub.publish(path)

    def _log(self):
        if self.reached:
            self.get_logger().info("at the goal, holding")
        elif self.status:
            self.get_logger().info("sampling " + " ".join(f"{k}={v}" for k, v in self.status.items()))
        else:
            self.get_logger().info(
                f"waiting: odom={'ok' if self.odom else 'no'} "
                f"route={'ok' if self.planner.ref is not None else 'no'}")


def main():
    rclpy.init()
    node = SamplingPlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
