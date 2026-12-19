#!/usr/bin/env python3
"""Standalone, multi-candidate HSV backup for FetchBot's block_perception package.

Pure OpenCV/NumPy candidate logic can be tested without ROS. At runtime the
adapter reuses BlockPoseNode's calibrated pixel ray, ROS subscriptions and TF
interface. Run only one publisher of the 'block' TF at a time.
"""
from dataclasses import dataclass
import math
import cv2
import numpy as np


@dataclass
class Candidate:
    contour: np.ndarray
    area: float
    box: tuple
    center: tuple | None = None
    hit: np.ndarray | None = None
    optical_point: np.ndarray | None = None
    span_m: float | None = None
    rejection: str = ''


@dataclass
class Settings:
    min_area_px: float = 50.0
    max_area_fraction: float = 0.45  # 0 disables
    morphology_kernel: int = 3      # odd; 1 disables
    reject_truncated: bool = False
    border_margin_px: int = 5
    max_aspect: float = 0.0          # 0 disables
    min_circularity: float = 0.0     # 0 disables
    max_range_m: float = 2.5
    min_range_m: float = 0.0
    min_span_m: float = 0.0          # 0 disables; tune for actual object
    max_span_m: float = 0.0
    expected_span_m: float = 0.0    # >0 ranks by size match instead of area

    def validate(self):
        if self.morphology_kernel < 1 or self.morphology_kernel % 2 == 0:
            raise ValueError('morphology_kernel must be positive and odd')
        if not 0 <= self.max_area_fraction <= 1:
            raise ValueError('max_area_fraction must be in [0,1]')
        if not 0 <= self.min_circularity <= 1:
            raise ValueError('min_circularity must be in [0,1]')
        if self.min_area_px < 0 or self.border_margin_px < 0:
            raise ValueError('area and margin must be nonnegative')
        if self.max_range_m <= 0 or not 0 <= self.min_range_m < self.max_range_m:
            raise ValueError('invalid radial range')
        if min(self.min_span_m, self.max_span_m, self.expected_span_m, self.max_aspect) < 0:
            raise ValueError('size/shape parameters must be nonnegative')
        if self.max_span_m and self.min_span_m > self.max_span_m:
            raise ValueError('min_span_m exceeds max_span_m')
        if 0 < self.max_aspect < 1:
            raise ValueError('max_aspect must be at least 1 or disabled (0)')


def hsv_candidates(bgr, lower, upper, settings):
    """Return cleaned mask and ALL external contours, including rejection reasons."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lo, hi = np.asarray(lower, np.uint8), np.asarray(upper, np.uint8)
    if lo[0] <= hi[0]:
        mask = cv2.inRange(hsv, lo, hi)
    else:  # Hue wraps at 179, useful for red targets.
        mask = cv2.bitwise_or(
            cv2.inRange(hsv, lo, np.array([179, hi[1], hi[2]], np.uint8)),
            cv2.inRange(hsv, np.array([0, lo[1], lo[2]], np.uint8), hi))
    if settings.morphology_kernel > 1:
        kernel = np.ones((settings.morphology_kernel,) * 2, np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    h_img, w_img = mask.shape
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        x, y, w, h = cv2.boundingRect(contour)
        c = Candidate(contour, area, (x, y, w, h))
        candidates.append(c)
        if area < settings.min_area_px:
            c.rejection = 'small area'
        elif settings.max_area_fraction and area > settings.max_area_fraction * w_img * h_img:
            c.rejection = 'large area'
        elif settings.reject_truncated and (x < settings.border_margin_px or y < settings.border_margin_px
                or x + w > w_img - settings.border_margin_px or y + h > h_img - settings.border_margin_px):
            c.rejection = 'image border'
        elif settings.max_aspect and max(w / h, h / w) > settings.max_aspect:
            c.rejection = 'aspect ratio'
        elif settings.min_circularity:
            perimeter = cv2.arcLength(contour, True)
            if not perimeter or 4 * math.pi * area / perimeter**2 < settings.min_circularity:
                c.rejection = 'circularity'
        if not c.rejection:
            m = cv2.moments(contour)
            if m['m00'] == 0:
                c.rejection = 'zero moment'
            else:
                c.center = (m['m10'] / m['m00'], m['m01'] / m['m00'])
    return mask, candidates


def estimate_span(c, optical_depth, ray_from_pixel):
    """Approximate largest image-plane span at center depth, NOT measured 3D size.

    Uses undistorted contour rays. Assumes contour lies at roughly constant
    optical-axis depth; useful as a soft or broad size gate, not proof of identity.
    """
    pts = c.contour.reshape(-1, 2)
    # Keep all four extrema even for long contours.
    ids = {int(np.argmin(pts[:, 0])), int(np.argmax(pts[:, 0])),
           int(np.argmin(pts[:, 1])), int(np.argmax(pts[:, 1]))}
    ids.update(range(0, len(pts), max(1, math.ceil(len(pts) / 64))))
    rays = np.array([ray_from_pixel(*map(float, pts[i])) for i in sorted(ids)])
    if not np.all(np.isfinite(rays)) or np.any(rays[:, 2] <= 1e-8):
        return None
    xy = optical_depth * rays[:, :2] / rays[:, 2:3]
    return float(np.max(np.ptp(xy, axis=0)))


def choose_candidate(candidates, origin, rotation, plane_z, ray_from_pixel, settings):
    """Apply geometric checks to every surviving contour, THEN choose a target.

    rotation maps optical directions into the plane's frame; origin is the
    camera location in that frame. The plane frame must have floor at z=0.
    """
    origin = np.asarray(origin, dtype=float)
    rotation = np.asarray(rotation, dtype=float)
    valid = []
    for c in candidates:
        if c.rejection:
            continue
        direction = rotation @ np.asarray(ray_from_pixel(*c.center), dtype=float)
        if not np.all(np.isfinite(direction)) or abs(direction[2]) < 1e-8:
            c.rejection = 'parallel/invalid ray'
            continue
        s = (plane_z - origin[2]) / direction[2]
        if not np.isfinite(s) or s <= 0:
            c.rejection = 'ray away from plane'
            continue
        hit = origin + s * direction
        radius = float(np.linalg.norm(hit[:2]))
        if not np.isfinite(radius) or not settings.min_range_m <= radius <= settings.max_range_m:
            c.rejection = 'outside radius'
            continue
        p_cam = rotation.T @ (hit - origin)
        if not np.all(np.isfinite(p_cam)) or p_cam[2] <= 0:
            c.rejection = 'invalid depth'
            continue
        c.hit, c.optical_point = hit, p_cam
        if settings.min_span_m or settings.max_span_m or settings.expected_span_m:
            c.span_m = estimate_span(c, p_cam[2], ray_from_pixel)
            if c.span_m is None or not np.isfinite(c.span_m) or c.span_m <= 0:
                c.rejection = 'invalid apparent size'
                continue
            if settings.min_span_m and c.span_m < settings.min_span_m:
                c.rejection = 'metric size small'
                continue
            if settings.max_span_m and c.span_m > settings.max_span_m:
                c.rejection = 'metric size large'
                continue
        valid.append(c)
    if not valid:
        return None
    if settings.expected_span_m:
        return min(valid, key=lambda c: (abs(math.log(c.span_m / settings.expected_span_m)), -c.area))
    # Preserve the original largest-blob preference ONLY among plausible blobs.
    return max(valid, key=lambda c: c.area)


def annotate(bgr, candidates, best):
    dbg = bgr.copy()
    for c in candidates:
        if c.area < 8:
            continue  # avoid covering the entire image with speck labels
        color = (0, 190, 0) if c is best else (0, 0, 255) if c.rejection else (0, 180, 255)
        cv2.drawContours(dbg, [c.contour], -1, color, 2)
        x, y, _, _ = c.box
        label = c.rejection or ('selected' if c is best else 'other valid')
        if c is best:
            label += f' {np.linalg.norm(c.hit[:2]):.2f}m'
        if c.span_m is not None:
            label += f' span={c.span_m:.2f}m'
        cv2.putText(dbg, label, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1, cv2.LINE_AA)
        if c is best:
            cv2.circle(dbg, tuple(int(round(v)) for v in c.center), 4, (0, 0, 255), -1)
    return dbg


def make_node_class():
    """Import ROS only at runtime, preserving the ordinary block_pose_node name."""
    from block_perception.block_pose_node import BlockPoseNode, quat_to_rot
    from geometry_msgs.msg import TransformStamped
    from sensor_msgs.msg import Image
    from rclpy.time import Time
    from tf2_ros import TransformException

    class ImprovedHSVNode(BlockPoseNode):
        def __init__(self):
            # Both old and current upstream versions accept a no-argument constructor.
            super().__init__()
            defaults = dict(max_area_fraction=0.45, morphology_kernel=3,
                            max_aspect=0.0, min_circularity=0.0, min_range_m=0.0,
                            min_span_m=0.0, max_span_m=0.0, expected_span_m=0.0)
            for name, value in defaults.items():
                self.declare_parameter(name, value)
            self.declare_parameter('allow_latest_tf', False)
            self.allow_latest_tf = bool(self.get_parameter('allow_latest_tf').value)
            self.settings = Settings(min_area_px=self.min_area,
                reject_truncated=self.reject_truncated, border_margin_px=self.margin,
                max_range_m=self.max_range,
                **{name: self.get_parameter(name).value for name in defaults})
            self.settings.validate()
            if not math.isfinite(self.block_height) or self.block_height <= 0:
                raise ValueError('block_height must be the positive measured target height in meters')
            self.mask_pub = self.create_publisher(Image, '/block_detector/hsv_mask', 1)
            self.get_logger().info('Improved HSV: candidate filtering before target selection')

        def image_callback(self, msg):
            if self.K is None or not np.all(np.isfinite(self.K)) or self.K[0, 0] <= 0 or self.K[1, 1] <= 0:
                return
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            mask, candidates = hsv_candidates(bgr, self.hsv_lower, self.hsv_upper, self.settings)
            if self.publish_debug:
                debug_mask = self.bridge.cv2_to_imgmsg(mask, 'mono8')
                debug_mask.header = msg.header
                self.mask_pub.publish(debug_mask)
            best = None
            if any(not c.rejection for c in candidates):
                frame = msg.header.frame_id
                try:
                    tf = self.tf_buffer.lookup_transform(self.target_frame, frame, Time.from_msg(msg.header.stamp))
                except TransformException:
                    tf = None
                    if self.allow_latest_tf:
                        try:
                            tf = self.tf_buffer.lookup_transform(self.target_frame, frame, Time())
                            self.get_logger().warn('Using latest TF; only safe with stationary camera/robot', throttle_duration_sec=3.0)
                        except TransformException:
                            pass
                    if tf is None:
                        self.get_logger().warn('No camera TF at image time; skipping frame', throttle_duration_sec=2.0)
                if tf is not None:
                    t, q = tf.transform.translation, tf.transform.rotation
                    origin = np.array([t.x, t.y, t.z])
                    rotation = quat_to_rot(q.x, q.y, q.z, q.w)
                    best = choose_candidate(candidates, origin, rotation, self.block_height / 2,
                                            self.pixel_to_camera_ray, self.settings)
                    if best is not None:
                        out = TransformStamped()
                        out.header.stamp = msg.header.stamp
                        out.header.frame_id = frame
                        out.child_frame_id = self.block_frame
                        out.transform.translation.x, out.transform.translation.y, out.transform.translation.z = map(float, best.optical_point)
                        out.transform.rotation.w = 1.0
                        self.tf_broadcaster.sendTransform(out)
                else:
                    for c in candidates:
                        if not c.rejection:
                            c.rejection = 'no camera TF'
            if self.publish_debug:
                debug = self.bridge.cv2_to_imgmsg(annotate(bgr, candidates, best), 'bgr8')
                debug.header = msg.header
                self.debug_pub.publish(debug)
    return ImprovedHSVNode


def main():
    import rclpy
    rclpy.init()
    node = None
    try:
        node = make_node_class()()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
