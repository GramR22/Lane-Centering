#!/usr/bin/env python3
"""Run YOLOP on the front camera and publish the left/right lane lines as nav_msgs/Path
in the vehicle frame (meters, x forward, y left), assuming a flat road."""

import cv2
import numpy as np
import torch
import rclpy
import math
from rclpy.node import Node
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped

# Camera setup from the bridge's example ego vehicle (objects.json -> rgb_front)
IMG_W, IMG_H, FOV_DEG = 1024, 768, 90.0
CAM_X, CAM_H = 2.0, 2.0                              # camera is 2 m ahead of and 2 m above the car origin
F = IMG_W / (2 * np.tan(np.radians(FOV_DEG) / 2))    # focal length in pixels
CX, CY = IMG_W / 2, IMG_H / 2

ROWS = range(int(0.95 * IMG_H), int(0.55 * IMG_H), -8)   # image rows to scan, nearest first
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # YOLOP was trained on ImageNet-normalized inputs
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DEFAULT_LANE_W = 3.0  # Adjust if r and l are in pixels instead of meters



class YolopLanePublisher(Node):
    def __init__(self):
        super().__init__("yolop_lane_pub")
        self.bridge = CvBridge()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = torch.hub.load("hustvl/YOLOP", "yolop", pretrained=True).to(self.device).eval()
        self.create_subscription(Image, "/carla/hero/rgb_front/image", self.on_image, 1)
        self.left_pub = self.create_publisher(Path, "/lane/left", 1)
        self.right_pub = self.create_publisher(Path, "/lane/right", 1)
        self.center_pub = self.create_publisher(Path, "/lane/center", 1)
                
    @torch.no_grad()
    def lane_mask(self, rgb):
        img = (cv2.resize(rgb, (640, 384)).astype(np.float32) / 255.0 - MEAN) / STD
        x = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        _, _, ll = self.model(x)                     # outputs: det, drivable area, lane lines
        mask = ll.argmax(1).squeeze().cpu().numpy().astype(np.uint8)
        return cv2.resize(mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)

    def on_image(self, msg):
        mask = self.lane_mask(self.bridge.imgmsg_to_cv2(msg, "rgb8"))
        h, w = mask.shape[:2]
        roi = np.zeros_like(mask, dtype=np.uint8)
        pts = np.array([[
            (int(w * 0.10), h),           # bottom-left
            (int(w * 0.90), h),           # bottom-right
            (int(w * 0.62), int(h * 0.55)), # top-right (horizon cutoff)
            (int(w * 0.38), int(h * 0.55))  # top-left (horizon cutoff)
        ]], dtype=np.int32)
        cv2.fillPoly(roi, pts, 1)
        
        mask = mask * roi
        left, right, center = Path(), Path(), Path()

        
        for path in (left, right, center):
            path.header.stamp, path.header.frame_id = msg.header.stamp, "hero"

        for v in ROWS:
            xs = np.flatnonzero(mask[v])             # lane pixels in this row
            l, r = xs[xs < CX], xs[xs >= CX]

            if r.size == 0 and l.size == 0:
                return  # Neither lane detected
            elif r.size == 0:
                lane_w = DEFAULT_LANE_W
                # Use l + (DEFAULT_LANE_W / 2) to estimate center
            elif l.size == 0:
                lane_w = DEFAULT_LANE_W
                # Use r - (DEFAULT_LANE_W / 2) to estimate center
            else:
                lane_w = r.min() + l.max()

            if 2.0 < lane_w or r.min() + l.max() > 3.0:
                
                if l.size:
                    self.add_point(left, l.max(), v)     # closest lane pixel left of center
                if r.size:
                    self.add_point(right, r.min(), v)    # closest lane pixel right of center
                if l.size and r.size:
                    
                    dist = (r.min() + l.max()) / 2.0
                    self.add_point(center, dist, v)


        self.left_pub.publish(left)
        self.right_pub.publish(right)
        self.center_pub.publish(center)
       # self.get_logger().info(f'Lane distance: {dist} center point actual coordinate: {self.left_pub.} ')


    def add_point(self, path, u, v):
        dist = CAM_H * F / (v - CY)                  # flat road: lower in the image = closer
        pose = PoseStamped(header=path.header)
        pose.pose.position.x = CAM_X + dist
        pose.pose.position.y = -(u - CX) * dist / F  # image right -> ROS y left
        pose.pose.orientation.w = 1.0
        path.poses.append(pose)


def main():
    rclpy.init()
    try:
        rclpy.spin(YolopLanePublisher())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
