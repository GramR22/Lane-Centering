#!/usr/bin/env python3


import csv
import math
from pathlib import Path as FilePath
from nav_msgs.msg import Odometry, Path

import rclpy
from rclpy.node import Node

from std_msgs.msg import Float32
from ackermann_msgs.msg import AckermannDrive

# ---------------------------------------------------------------------------
# Tunables (change here, nothing hidden)                                     
# ---------------------------------------------------------------------------

CSV_LOG = FilePath("stanley_log.csv")
MAX_STEER     = math.radians(70)   # physical limit (rad)
CMD_SPEED     = 2.5                # forward speed (m/s)
K_GAIN        = 0.01                # Stanley cross-track gain
LOOK_DIST     = 6.0                # preview distance along path (m)

# ---------------------------------------------------------------------------
# Helpers                                                                     
# ---------------------------------------------------------------------------

def quat_to_yaw(qx, qy, qz, qw):
    """Convert quaternion -> yaw (rad)."""
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


def wrap(angle):
    """Wrap to (-pi,pi]."""
    return (angle + math.pi) % (2 * math.pi) - math.pi

# ---------------------------------------------------------------------------
# Node                                                                        
# ---------------------------------------------------------------------------

class StanleyController(Node):
    def __init__(self):
        super().__init__("stanley_controller")

        # --- State ---
        self.x = self.y = self.z = None
        self.yaw   = 0.0
        self.speed = 0.0

        # --- ROS I/O ---
        # --- Waypoints (updated live from /lane/center in 'hero' frame) ---
        self.waypoints = []
        self.create_subscription(Path, "/lane/center", self._path_cb, 10)

        self.create_subscription(Odometry, "/carla/hero/odometry", self._odom, 10)
        self.create_subscription(Float32,  "/carla/hero/speedometer", self._spd, 10)
        self.pub = self.create_publisher(AckermannDrive, "/carla/hero/ackermann_cmd", 10)
        self.create_timer(0.05, self._loop)  # 20Hz

        self._log = []

    # ------------------------------------------------------------------
    # ROS callbacks                                                     
    # ------------------------------------------------------------------
    def _odom(self, msg: Odometry):
        p = msg.pose.pose.position
        self.x, self.y, self.z = p.x, p.y, p.z
        q = msg.pose.pose.orientation
        self.yaw = quat_to_yaw(q.x, q.y, q.z, q.w)

    def _spd(self, msg: Float32):
        self.speed = float(msg.data)

    def _path_cb(self, msg: Path):
        pts = []
        for pose in msg.poses:
            x = pose.pose.position.x
            y = pose.pose.position.y
            if not pts or math.hypot(x - pts[-1][0], y - pts[-1][1]) > 0.05:
                pts.append((x, y))
        self.waypoints = pts

    # ------------------------------------------------------------------
    # Main loop                                                         
    # ------------------------------------------------------------------
    def _loop(self):
        if self.x is None:
            return  # waiting for first odom

        steer = self._stanley()
        self._publish(steer)
        self._log_state()

    # ------------------------------------------------------------------
    # Stanley controller                                                
    # ------------------------------------------------------------------
    def _stanley(self) -> float:
        if len(self.waypoints) < 2:
            return 0.0  # hold straight if lane temporarily lost

        # Vehicle is always at (0, 0, 0) in 'hero' frame
        vx, vy, vyaw = 0.0, 0.0, 0.0

        # 1) nearest waypoint index
        nearest = min(range(len(self.waypoints)),
                      key=lambda i: math.hypot(self.waypoints[i][0] - vx,
                                               self.waypoints[i][1] - vy))

        # 2) look-ahead goal at fixed distance
        accum = 0.0
        goal = nearest
        while accum < LOOK_DIST and goal + 1 < len(self.waypoints):
            dx = self.waypoints[goal + 1][0] - self.waypoints[goal][0]
            dy = self.waypoints[goal + 1][1] - self.waypoints[goal][1]
            accum += math.hypot(dx, dy)
            goal += 1
        gx, gy = self.waypoints[goal]

        # 3) heading error (path tangent)
        nx, ny = self.waypoints[nearest]
        path_yaw = math.atan2(gy - ny, gx - nx)
        heading_err = wrap(path_yaw - vyaw)

        # 4) signed cross-track error relative to path heading
        cross_track = -(vx - nx) * math.sin(path_yaw) + (vy - ny) * math.cos(path_yaw)

        # 5) Stanley law
        steer = heading_err + math.atan2(K_GAIN * cross_track, self.speed + 1e-3)
        return max(-MAX_STEER, min(MAX_STEER, steer))

    # ------------------------------------------------------------------
    # Misc helpers                                                      
    # ------------------------------------------------------------------
    def _publish(self, steer):
        cmd = AckermannDrive()
        cmd.steering_angle = steer
        cmd.speed = CMD_SPEED
        self.pub.publish(cmd)

    def _log_state(self):
        n = self.get_clock().now()
        t = n.seconds_nanoseconds()[0] + n.seconds_nanoseconds()[1] * 1e-9
        self._log.append([t, self.x, self.y, self.z, self.yaw, self.speed])

    @staticmethod
    def _load_waypoints(path: Path):
        """Load CSV, drop successive duplicates (<0.05m)."""
        pts = []
        with path.open() as f:
            rdr = csv.reader(f)
            next(rdr, None)
            for _t, x, y, *_ in rdr:
                x = float(x); y = float(y)
                if not pts or math.hypot(x - pts[-1][0], y - pts[-1][1]) > 0.05:
                    pts.append((x, y))
        return pts

    # ------------------------------------------------------------------
    # Cleanup                                                           
    # ------------------------------------------------------------------
    def save_log(self):
        if not self._log:
            return
        with CSV_LOG.open("w", newline="") as f:
            csv.writer(f).writerows([[
                "time", "x", "y", "z", "yaw", "speed"],
                *self._log])
        print(f"Saved {len(self._log)} rows -> {CSV_LOG}")


# ---------------------------------------------------------------------------
# Entry point                                                                 
# ---------------------------------------------------------------------------

def main(argv=None):
    rclpy.init(args=argv)
    node = StanleyController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.save_log()
        node.destroy_node()


if __name__ == "__main__":
    main()