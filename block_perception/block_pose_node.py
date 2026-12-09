#!/usr/bin/env python3
"""
This node detects a colored block in an image and publishes its 3D position as a TF.
The target 3D point to find is the center of the block. This point is found through
the intersection of the normalized pixel/ray coming out of the camera with the
horizontal plane at half the block height.

The overall pipeline is:
    1. camera_info_callback: store K (intrinsic matrix) and distortion D
    2. image_callback: HSV threshold -> largest blob -> centroid (u, v)
    3. pixel -> normalized ray in the camera optical frame
    4. TF: transform ray origin + direction into target_frame (e.g. base_link)
    5. intersect ray with plane z = block_height / 2
    6. express the hit in the optical frame, broadcast TF <optical frame> -> block_frame

The frames used are:
    optical frame - camera frame, z forward, x right, y down (what camera_info and the image header refer to); parent of the TF
    target_frame - frame holding the table plane, e.g. base_link (x forward, y left, z up, z = 0 on the floor)

Run (after colcon build and sourcing the workspace):
  ros2 run block_perception block_pose_node --ros-args \\
      -p image_topic:=/arm_cam/image_raw \\
      -p camera_info_topic:=/arm_cam/camera_info \\
      -p target_frame:=base_link \\
      -p block_height:=0.05

Parameters (all via -p name:=value):
    image_topic, camera_info_topic - override the topics (default from robot_name)
    target_frame - frame the table plane is defined in (base_link)
    block_frame - child frame name of the published TF (block)
    block_height - block's height in meters
    hsv_lower/upper - color range, OpenCV HSV, e.g. "[20,100,100]" "[35,255,255]" (defaults are yellow; avoid red, its hue wraps around)
    min_area_px, max_range_m, reject_truncated, border_margin_px, publish_debug

Outputs:  
    TF <image frame_id> -> block_frame (e.g. wrist_camera_optical_frame -> block)
    /block_detector/debug_image (annotated image, view in rviz2/rqt)

Needs: a calibrated camera_info, an image stamped with an OPTICAL frame
(z forward, x right, y down), and a TF chain from that frame to target_frame.
"""

import os
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import TransformStamped
from cv_bridge import CvBridge
from tf2_ros import Buffer, TransformListener, TransformException, TransformBroadcaster

def quat_to_rot(x, y, z, w):
    """
    Converts a unit quaternion to a 3x3 rotation matrix.
    TF reports a camera's orientation as a quaternion, so need a matrix R so
    can rotate the camera frame ray into the target frame (d_tgt = R @ d_cam).
    """
    n = x * x + y * y + z * z + w * w
    s = 2.0 / n
    xx, yy, zz = x * x * s, y * y * s, z * z * s
    xy, xz, yz = x * y * s, x * z * s, y * z * s
    wx, wy, wz = w * x * s, w * y * s, w * z * s
    return np.array([
        [1 - (yy + zz), xy - wz,       xz + wy],
        [xy + wz,       1 - (xx + zz), yz - wx],
        [xz - wy,       yz + wx,       1 - (xx + yy)],
    ])

def ray_plane_intersection(origin, direction, plane_z):
    """Find where the camera's ray meets the horizontal plane that goes through the center
    of the block.

    origin: camera position as a 3D-vector in the robot frame (from TF)
    direction: unit vector along the ray from the camera through the block's pixel, in the same frame
    plane_z: height of the plane (block_height / 2)

    Every point on the ray is  origin + s * direction, where s > 0 is the
    distance travelled along the ray. Its height is origin_z + s * direction_z.
    Setting that equal to plane_z and solving for s gives:
        s = (plane_z - origin_z) / direction_z

    Returns the 3D point where the ray intersects the plane or None if the ray never reaches the plane.
    """
    # direction_z close to 0 means the ray is level, so it never reaches the
    # plane (and the division below would blow up).
    if abs(direction[2]) < 1e-9:
        return None
    # How far to travel along the ray to reach the plane's height.
    s = (plane_z - origin[2]) / direction[2]
    # s <= 0 means the plane is behind the camera, for example if the camera
    # is tilted up. The ray only points forward, so this is not a valid hit.
    if s <= 0:
        return None
    # Walk s along the ray from the camera. This point is the block's center.
    return origin + s * direction

class BlockPoseNode(Node):
    def __init__(self, node_name='block_pose_node'):
        super().__init__(node_name)

        # Parameters
        # robot_name:=ROBOTNAME, the topics default to /ROBOTNAME/image_raw and /ROBOTNAME/camera_info.
        # Pass image_topic / camera_info_topic explicitly to override.
        self.declare_parameter('robot_name', os.environ.get('ROBOT_NAME', ''))
        self.declare_parameter('image_topic', '')
        self.declare_parameter('camera_info_topic', '')
        self.declare_parameter('reject_truncated', True) # drop blobs touching image edge
        self.declare_parameter('border_margin_px', 5)
        self.declare_parameter('target_frame', 'base_link')
        self.declare_parameter('block_height', 0.025) # meters
        
        self.declare_parameter('hsv_lower', [20, 100, 100])
        self.declare_parameter('hsv_upper', [35, 255, 255])

        self.declare_parameter('block_frame', 'block')  # child frame name of the published TF
        self.declare_parameter('min_area_px', 150)
        self.declare_parameter('max_range_m', 1.5) # reject far-off hits
        self.declare_parameter('publish_debug', True)

        # Read the parameter values once into plain attributes
        p = self.get_parameter
        self.target_frame = p('target_frame').value
        self.block_height = float(p('block_height').value)
        self.block_frame = p('block_frame').value
        self.hsv_lower = np.array(p('hsv_lower').value, dtype=np.uint8)
        self.hsv_upper = np.array(p('hsv_upper').value, dtype=np.uint8)
        self.min_area = int(p('min_area_px').value)
        self.max_range = float(p('max_range_m').value)
        self.publish_debug = bool(p('publish_debug').value)
        self.reject_truncated = bool(p('reject_truncated').value)
        self.margin = int(p('border_margin_px').value)

        # Work out the topic names: an explicit image_topic/camera_info_topic wins, otherwise build them from robot_name (empty name -> /image_raw).
        robot_name = str(p('robot_name').value).strip('/')
        prefix = f'/{robot_name}' if robot_name else ''
        image_topic = p('image_topic').value or f'{prefix}/image_raw'
        info_topic = p('camera_info_topic').value or f'{prefix}/camera_info'

        # K (intrinsics matrix) and D (distortion) stay None until the first camera_info message arrives, image_callback ignores images until then.
        self.K = None
        self.D = None
        self.dist_model = 'plumb_bob'
        self.bridge = CvBridge() # converts ROS Image <-> OpenCV arrays
        # The buffer collects TF messages in the background; lookup_transform
        # queries it for "where is the camera in base_link right now?".
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        # Publishes camera_optical_frame -> block so the detection shows up in the TF tree.
        self.tf_broadcaster = TransformBroadcaster(self)

        # ROS I/O
        # Camera drivers such as usb_cam publish with best-effort QoS. A default (reliable) subscriber silently receives nothing from them, so use sensor-data QoS
        # A best-effort subscriber also connects to reliable publishers, so this is safe either way.
        self.create_subscription(
            CameraInfo, info_topic, self.camera_info_callback, qos_profile_sensor_data)
        self.create_subscription(
            Image, image_topic, self.image_callback, qos_profile_sensor_data)
        self.debug_pub = self.create_publisher(Image, '/block_detector/debug_image', 10)

        self.get_logger().info(
            f'block_pose_node ready. image={image_topic} camera_info={info_topic} '
            f'target_frame={self.target_frame}; waiting for camera_info...')

    def camera_info_callback(self, msg: CameraInfo):
        """Store the camera intrinsics matrix and distortion coefficients."""
        # msg.k is the 3x3 intrinsic matrix [[fx,0,cx],[0,fy,cy],[0,0,1]] as a
        # flat row-major list of 9 numbers.
        self.K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        # msg.d holds the lens distortion coefficients (empty if uncalibrated).
        self.D = np.array(msg.d, dtype=np.float64) if len(msg.d) else None
        # Tells us which distortion model D belongs to (see pixel_to_camera_ray).
        self.dist_model = msg.distortion_model or 'plumb_bob'

    def detect_block(self, bgr):
        """Return (u, v, area, contour) of the largest yellow blob, or None.
        (u, v) is the blob's centroid in pixels: u to the right, v down.
        """
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        # Binary mask: 255 where the pixel is inside [hsv_lower, hsv_upper].
        mask = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)
        # Clean the mask: "open" removes small specks, "close" fills small holes.
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        # Find the outlines of the connected white regions in the mask.
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            self.get_logger().warn( "detected no contours" )
            return None
        # Assume the block is the biggest yellow thing in view.
        c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(c)
        # Too small: probably noise, or the block is too far to localize well.
        if area < self.min_area:
            self.get_logger().warn( "detected but too small" )
            return None
        if self.reject_truncated:
            # If the blob touches the image border, part of the block is cut
            # off, so its centroid would be biased. Skip those frames.
            x, y, w, h = cv2.boundingRect(c)
            H_img, W_img = mask.shape
            if (x < self.margin or y < self.margin or
                    x + w > W_img - self.margin or y + h > H_img - self.margin):
                self.get_logger().warn( "rejecting due to truncation" )
                return None  # cut off by the image edge: centroid is biased
        # Centroid from image moments: m10/m00 is the mean u, m01/m00 the mean v.
        m = cv2.moments(c)
        if m['m00'] == 0:
            return None
        return m['m10'] / m['m00'], m['m01'] / m['m00'], area, c

    def pixel_to_camera_ray(self, u, v):
        """Convert a pixel (u, v) to a unit-length direction in the camera's optical frame.
        Lens distortion is removed first (undistortPoints), which gives normalized coordinates (x/z, y/z).
        The direction [x/z, y/z, 1] is then scaled to length 1, so it is a pure direction with no depth information."""
        pts = np.array([[[u, v]]], dtype=np.float64)
        if self.D is None:
            # No distortion coefficients: plain pinhole inverse (K^-1).
            norm = cv2.undistortPoints(pts, self.K, None)
        elif self.dist_model == 'equidistant':
            # fisheye model (4 coefficients)
            norm = cv2.fisheye.undistortPoints(
                pts, self.K, self.D.reshape(-1, 1)[:4])
        else:
            # plumb_bob (5 coeffs) or rational_polynomial (8 coeffs)
            norm = cv2.undistortPoints(pts, self.K, self.D)
        # undistortPoints returns normalized coordinates (x/z, y/z)
        x, y = norm[0, 0]
        d = np.array([x, y, 1.0])
        return d / np.linalg.norm(d)

    def image_callback(self, msg: Image):
        """Runs on every camera frame: detect -> ray -> transform -> intersect -> publish."""
        # Can't do any geometry without intrinsics yet.
        if self.K is None:
            return
        # ROS Image message -> OpenCV BGR array.
        bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        det = self.detect_block(bgr)

        if det is None:
            # Nothing found: still publish the raw image so the debug view
            # keeps updating, then stop.
            if self.publish_debug:
                # self.debug_pub.publish(self.bridge.cv2_to_imgmsg(bgr, 'bgr8'))

                hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
                # Binary mask: 255 where the pixel is inside [hsv_lower, hsv_upper].
                mask = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)
                # self.get_logger().info(f'{(hsv[int(1080/2), int(1920/2)])}')

                self.debug_pub.publish(self.bridge.cv2_to_imgmsg(mask, 'mono8'))
            return

        u, v, area, contour = det

        # Debug view: outline the detection, mark the centroid, print the
        # estimated (x, y) next to it. View with rviz2 or rqt_image_view.
        if self.publish_debug:
            dbg = bgr#.copy()    
            cv2.drawContours(dbg, [contour], -1, (0, 255, 0), 2)
            cv2.circle(dbg, (int(u), int(v)), 5, (0, 0, 255), -1)
            # cv2.putText(dbg, f'({hit[0]:.2f}, {hit[1]:.2f}) m', (int(u) + 8, int(v)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            self.debug_pub.publish(self.bridge.cv2_to_imgmsg(dbg, 'bgr8'))

        # Camera pose in target frame at the image timestamp. The arm camera moves with the arm, so using the image stamp matters.
        cam_frame = msg.header.frame_id
        try:
            # Ask TF for the transform at the moment the image was taken (waiting
            # up to 0.1 s for it). The result is the camera's pose expressed in
            # target_frame: p_target = R * p_camera + t.
            tf = self.tf_buffer.lookup_transform(
                self.target_frame, cam_frame, Time.from_msg(msg.header.stamp),
                timeout=Duration(seconds=0.1))
        except TransformException as e_stamp:
            try:  # fall back to latest available transform
                tf = self.tf_buffer.lookup_transform(
                    self.target_frame, cam_frame, Time())
                lag = (Time.from_msg(msg.header.stamp).nanoseconds
                       - Time.from_msg(tf.header.stamp).nanoseconds) / 1e9
                self.get_logger().warn(
                    f'No TF {self.target_frame} <- {cam_frame} at the image stamp '
                    f'({str(e_stamp)[:120]}); used the latest, {lag * 1000:+.0f} ms '
                    f'from the image (wrong if the camera moved)',
                    throttle_duration_sec=1.0)
            except TransformException as e:
                self.get_logger().warn(
                    f'No TF {self.target_frame} <- {cam_frame}: {e}',
                    throttle_duration_sec=2.0)
                return

        t = tf.transform.translation
        q = tf.transform.rotation
        R = quat_to_rot(q.x, q.y, q.z, q.w)
        origin = np.array([t.x, t.y, t.z])  # camera center in target frame

        # Ray direction in the camera frame, then rotated into the target frame.
        d_cam = self.pixel_to_camera_ray(u, v)
        d_tgt = R @ d_cam

        # The centroid of the blob sees roughly the block's center height.
        plane_z = self.block_height / 2.0
        # Where does the ray (origin + s * d_tgt) hit that plane (supply the depth)
        hit = ray_plane_intersection(origin, d_tgt, plane_z)
        if hit is None:
            self.get_logger().warn(
                'Ray does not hit the plane (camera pointing up/level?)',
                throttle_duration_sec=2.0)
            return
    
        if np.linalg.norm(hit[:2]) > self.max_range:
            self.get_logger().warn( "object beyond max range" )
            return

        # Publish the result as TF: block expressed in the camera optical frame (the image's frame_id,
        # e.g. wrist_camera_optical_frame). The hit was found in target_frame, so
        # invert p_target = R * p_cam + t  ->  p_cam = R^T (p_target - t).
        p_cam = R.T @ (hit - origin)
        tf_msg = TransformStamped()
        tf_msg.header.stamp = msg.header.stamp
        tf_msg.header.frame_id = cam_frame
        tf_msg.child_frame_id = self.block_frame
        tf_msg.transform.translation.x = float(p_cam[0])
        tf_msg.transform.translation.y = float(p_cam[1])
        tf_msg.transform.translation.z = float(p_cam[2])
        tf_msg.transform.rotation.w = 1.0  # orientation not estimated
        self.tf_broadcaster.sendTransform(tf_msg)

        # self.get_logger().info(
        #     f'{cam_frame} -> {self.block_frame}: '
        #     f'({p_cam[0]:.3f}, {p_cam[1]:.3f}, {p_cam[2]:.3f}) m',
        #     throttle_duration_sec=1.0)

def main(args=None):
    rclpy.init(args=args)
    node = BlockPoseNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
