"""
yolo_world_node.py

Same job as block_pose_node (find the target in the camera image, turn its pixel
into a floor position, broadcast the TF <camera optical frame> -> block), but the
target is found with the YOLO-World open-vocabulary detector instead of an HSV
color filter.

It is a subclass of BlockPoseNode, so everything after detection is identical:
camera_info handling, lens undistortion, the pixel ray, the TF lookup at the
image stamp, the ray / floor-plane intersection at block_height / 2, the
max_range_m check, and the output TF. Only detect_block() changes.

    HSV node:   color mask -> biggest blob -> blob centroid (u, v)
    this node:  YOLO-World boxes -> pick the best target box -> box center (u, v)

Use one or the other, never both: they publish the same TF frame (block).

Run (needs `pip install ultralytics` and the model weights, which ultralytics
downloads on first use unless model_path points to a local file):
  ros2 run block_perception yolo_world_node --ros-args \\
      -p image_topic:=/follower/image_raw -p camera_info_topic:=/follower/camera_info \\
      -p target_frame:=base_footprint -p block_height:=0.065 \\
      -p target_class:="orange plastic bowl"
or: ros2 launch block_perception yolo_world.launch.py

How false detections are reduced (see yolo_select.py):
  * distractor_classes: other prompts (table, chair, ...) so big unrelated
    things get their own label instead of being called the target.
  * detect_conf: minimum confidence for the target box.
  * box size / shape limits, and an overlap check against distractor boxes.
  * optional color_gate: the box must contain enough pixels inside the HSV range
    (hsv_lower / hsv_upper), so a detection has to fool both detectors.

Extra parameters (all have defaults):
  model_path          weights file or name               yolov8s-worldv2.pt
  target_class        text prompt for the thing to find  "stuffed animal"
  distractor_classes  other prompts, to absorb false hits
  detect_conf         min confidence for the target      0.10
  predict_conf        min confidence the model keeps     0.05 (low, so
                      distractors that compete with the target are visible)
  imgsz, device       model input size, "cpu" / "cuda:0" ("" = ultralytics default)
  max_rate_hz         at most this many frames per second go through the model
  max_area_frac       reject boxes bigger than this share of the image   0.25
  max_aspect          reject boxes longer/thinner than this ratio        2.5
  distractor_iou      overlap with a competing box that vetoes the target  0.5
  color_gate, min_color_fraction   optional HSV agreement check
  (min_area_px, reject_truncated, border_margin_px come from the base node and
   apply to the box.)

Debug: /block_detector/yolo_debug_image shows every box with its label and
confidence (green = chosen target, red = target candidate that was rejected,
gray = other classes). /block_detector/debug_image is the base node's debug image.
"""

import time

import cv2
import numpy as np
import rclpy
from sensor_msgs.msg import Image

from block_perception.block_pose_node import BlockPoseNode
from block_perception.yolo_select import select_detection

# Generic lab clutter. Edit distractor_classes in config/yolo_world.yaml to match
# what the arm camera actually sees in the lab.
DEFAULT_DISTRACTORS = ['table', 'chair', 'desk', 'monitor', 'laptop', 'backpack',
                       'cardboard box', 'trash can', 'cable', 'shoe']


class YoloWorldNode(BlockPoseNode):
    def __init__(self):
        super().__init__('yolo_world_node')

        d = self.declare_parameter
        d('model_path', 'yolov8s-worldv2.pt')
        d('target_class', 'stuffed animal')
        d('distractor_classes', DEFAULT_DISTRACTORS)
        d('detect_conf', 0.10)
        d('predict_conf', 0.05)
        d('imgsz', 640)
        d('device', '')
        d('max_rate_hz', 3.0)
        d('max_area_frac', 0.25)
        d('max_aspect', 2.5)
        d('distractor_iou', 0.5)
        d('color_gate', False)
        # Gripper jaws in the wrist image (normalized x1, y1, x2, y2 per region,
        # flattened). A zero-size box [0, 0, 0, 0] disables masking.
        d('ignore_regions', [0.84, 0.0, 1.0, 1.0,
                             0.60, 0.62, 0.84, 0.73,
                             0.70, 0.73, 0.84, 1.0])
        d('min_color_fraction', 0.05)

        p = self.get_parameter
        self.model_path = p('model_path').value
        self.target_class = p('target_class').value
        distractors = [c for c in p('distractor_classes').value if c != self.target_class]
        # The target is always class 0; select_detection looks it up by name.
        self.classes = [self.target_class] + distractors
        self.detect_conf = float(p('detect_conf').value)
        self.predict_conf = float(p('predict_conf').value)
        self.imgsz = int(p('imgsz').value)
        self.device = p('device').value
        self.min_period = 1.0 / max(float(p('max_rate_hz').value), 1e-3)
        self.max_area_frac = float(p('max_area_frac').value)
        self.max_aspect = float(p('max_aspect').value)
        self.distractor_iou = float(p('distractor_iou').value)
        self.color_gate = bool(p('color_gate').value)
        self.min_color_fraction = float(p('min_color_fraction').value)
        flat = [float(v) for v in p('ignore_regions').value]
        if len(flat) % 4:
            raise ValueError(f"ignore_regions needs 4 numbers per region, got {len(flat)}")
        self.ignore_regions = [tuple(flat[i:i + 4]) for i in range(0, len(flat), 4)
                               if flat[i + 2] > flat[i] and flat[i + 3] > flat[i + 1]]

        self._last_run = float('-inf')
        self.yolo_debug_pub = self.create_publisher(Image, '/block_detector/yolo_debug_image', 10)
        self._model = self._load_model()
        self.get_logger().info(
            f"yolo_world_node ready: target='{self.target_class}', "
            f"{len(distractors)} distractor classes, detect_conf={self.detect_conf}, "
            f"{len(self.ignore_regions)} masked regions, "
            f"max_rate_hz={1.0 / self.min_period:.1f}")

    # -- model ---------------------------------------------------------------
    def _load_model(self):
        """Load YOLO-World and set the text prompts. Tests override this."""
        try:
            from ultralytics import YOLOWorld
        except ImportError as e:
            raise RuntimeError(
                "yolo_world_node needs the 'ultralytics' package: pip install ultralytics") from e
        model = YOLOWorld(self.model_path)
        model.set_classes(self.classes)
        return model

    def _infer(self, bgr):
        """Run the model. Returns a list of (x1, y1, x2, y2, conf, cls_idx)."""
        kwargs = dict(imgsz=self.imgsz, conf=self.predict_conf, verbose=False)
        if self.device:
            kwargs['device'] = self.device
        res = self._model.predict(bgr, **kwargs)[0]
        xyxy = res.boxes.xyxy.cpu().numpy()
        conf = res.boxes.conf.cpu().numpy()
        cls = res.boxes.cls.cpu().numpy().astype(int)
        return [(float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(c), int(k))
                for b, c, k in zip(xyxy, conf, cls)]

    # -- ROS plumbing ----------------------------------------------------------
    def image_callback(self, msg: Image):
        """Limit how often the (slow) model runs, then do the normal pipeline."""
        now = time.monotonic()
        if now - self._last_run < self.min_period:
            return
        self._last_run = now
        super().image_callback(msg)

    # -- detection -------------------------------------------------------------
    def detect_block(self, bgr):
        """Return (u, v, area, contour) of the best target box, or None.

        (u, v) is the center of the box in pixels. area is the box area. contour is
        the box as a 4-point contour, so the base node's debug drawing still works.
        """
        h, w = bgr.shape[:2]
        dets = self._infer(bgr)
        best, rejected = select_detection(
            dets, self.classes, self.target_class, w, h,
            conf_min=self.detect_conf, min_box_px=self.min_area,
            max_area_frac=self.max_area_frac, max_aspect=self.max_aspect,
            distractor_iou=self.distractor_iou,
            reject_truncated=self.reject_truncated, margin=self.margin,
            ignore_regions=self.ignore_regions)

        if best is not None and self.color_gate and not self._color_ok(bgr, best):
            rejected.append(((*best, self.classes.index(self.target_class)), 'color'))
            best = None

        if self.publish_debug:
            self._publish_debug(bgr, dets, best, rejected)

        if best is None:
            why = ', '.join(sorted({r for _, r in rejected})) or 'nothing found'
            self.get_logger().warn(f"no usable '{self.target_class}' ({why})",
                                   throttle_duration_sec=2.0)
            return None

        x1, y1, x2, y2, _conf = best
        contour = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]).reshape(-1, 1, 2)
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0, (x2 - x1) * (y2 - y1),
                contour.astype(np.int32))

    def _color_ok(self, bgr, box):
        """True if enough of the box is inside the HSV range (hsv_lower / hsv_upper)."""
        x1, y1, x2, y2 = (int(round(v)) for v in box[:4])
        roi = bgr[max(y1, 0):y2, max(x1, 0):x2]
        if roi.size == 0:
            return False
        mask = cv2.inRange(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), self.hsv_lower, self.hsv_upper)
        return float(np.count_nonzero(mask)) / mask.size >= self.min_color_fraction

    def _publish_debug(self, bgr, dets, best, rejected):
        """Draw every box with its label and confidence on /block_detector/yolo_debug_image."""
        dbg = bgr.copy()
        h, w = dbg.shape[:2]
        for rx1, ry1, rx2, ry2 in self.ignore_regions:  # masked regions: dark outline
            cv2.rectangle(dbg, (int(rx1 * w), int(ry1 * h)), (int(rx2 * w) - 1, int(ry2 * h) - 1),
                          (60, 60, 60), 1)
        rejected_boxes = {tuple(d[:4]) for d, _ in rejected}
        for d in dets:
            x1, y1, x2, y2, conf, k = d
            is_best = best is not None and tuple(d[:4]) == tuple(best[:4])
            if is_best:
                color = (0, 200, 0)
            elif tuple(d[:4]) in rejected_boxes:
                color = (0, 0, 220)
            else:
                color = (150, 150, 150)
            cv2.rectangle(dbg, (int(x1), int(y1)), (int(x2), int(y2)), color,
                          3 if is_best else 1)
            cv2.putText(dbg, f"{self.classes[k]} {conf:.2f}", (int(x1), max(int(y1) - 4, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        self.yolo_debug_pub.publish(self.bridge.cv2_to_imgmsg(dbg, 'bgr8'))


def main(args=None):
    rclpy.init(args=args)
    node = YoloWorldNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
    