"""Tests for yolo_world_node that need neither ROS nor a model.

Small fakes stand in for rclpy, tf2_ros, cv_bridge and the message types,
and the model call (_infer) is replaced with canned boxes. This checks the
wiring: the box center becomes the ray pixel, the TF comes out at the right
place, and the filters / throttle / color gate behave. It does NOT test
YOLO-World itself or real ROS transport; do that on the robot with the
debug image.

Run:  python3 -m pytest test/test_yolo_world_node.py
"""
import importlib
import sys
import types
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

FX = FY = 500.0
CX, CY = 320.0, 240.0
CAM_POS = np.array([0.0, 0.0, 0.30])
PITCH = 0.6  # camera tilted down by this angle (rad)
BLOCK_H = 0.065
MODS = ('block_perception.block_pose_node', 'block_perception.yolo_world_node')


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


# optical (z fwd, x right, y down) -> base (x fwd, y left, z up),
# then tilt down
R0 = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)
R_CAM = rot_y(PITCH) @ R0


def mat_to_quat(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = (R[2, 1] - R[1, 2]) / (4 * w)
    y = (R[0, 2] - R[2, 0]) / (4 * w)
    z = (R[1, 0] - R[0, 1]) / (4 * w)
    return x, y, z, w


def project(P):
    """Pixel of world point P and its camera-frame coordinates."""
    p = R_CAM.T @ (np.asarray(P) - CAM_POS)
    return FX * p[0] / p[2] + CX, FY * p[1] / p[2] + CY, p


class Param:
    def __init__(self, v):
        self.value = v


class Logger:
    def __getattr__(self, _):
        return lambda *a, **k: None


class Pub:
    def __init__(self):
        self.sent = []

    def publish(self, m):
        self.sent.append(m)


@pytest.fixture
def mod(monkeypatch):
    """Import yolo_world_node against fake ROS modules."""
    overrides = {}

    class FakeNode:
        def __init__(self, name):
            self.name, self._p, self.pubs = name, {}, {}

        def declare_parameter(self, name, default=None):
            self._p[name] = Param(overrides.get(name, default))
            return self._p[name]

        def get_parameter(self, name):
            return self._p[name]

        def create_subscription(self, *a, **k):
            return None

        def create_publisher(self, _t, topic, _q):
            self.pubs[topic] = Pub()
            return self.pubs[topic]

        def get_logger(self):
            return Logger()

    class TransformException(Exception):
        pass

    class Buffer:
        def lookup_transform(self, target, source, time, timeout=None):
            q = mat_to_quat(R_CAM)
            return NS(transform=NS(
                translation=NS(x=CAM_POS[0], y=CAM_POS[1], z=CAM_POS[2]),
                rotation=NS(x=q[0], y=q[1], z=q[2], w=q[3])))

    class Broadcaster:
        def __init__(self, _node):
            self.sent = []

        def sendTransform(self, m):
            self.sent.append(m)

    class CvBridge:
        def imgmsg_to_cv2(self, msg, desired_encoding=None):
            return msg.data

        def cv2_to_imgmsg(self, arr, enc):
            return NS(data=arr, encoding=enc)

    class Time:
        def __init__(self, *a, **k):
            pass

        @classmethod
        def from_msg(cls, _m):
            return cls()

    def ns_module(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        return m

    fakes = {
        'rclpy': ns_module('rclpy', init=lambda **k: None, spin=lambda n: None,
                           shutdown=lambda: None),
        'rclpy.node': ns_module('rclpy.node', Node=FakeNode),
        'rclpy.duration': ns_module('rclpy.duration',
                                    Duration=lambda **k: None),
        'rclpy.time': ns_module('rclpy.time', Time=Time),
        'rclpy.qos': ns_module('rclpy.qos', qos_profile_sensor_data=object()),
        'sensor_msgs': ns_module('sensor_msgs'),
        'sensor_msgs.msg': ns_module('sensor_msgs.msg', Image=object,
                                     CameraInfo=object),
        'geometry_msgs': ns_module('geometry_msgs'),
        'geometry_msgs.msg': ns_module(
            'geometry_msgs.msg',
            TransformStamped=lambda: NS(
                header=NS(stamp=None, frame_id=''),
                child_frame_id='',
                transform=NS(translation=NS(x=0, y=0, z=0),
                             rotation=NS(x=0, y=0, z=0, w=1)))),
        'cv_bridge': ns_module('cv_bridge', CvBridge=CvBridge),
        'tf2_ros': ns_module('tf2_ros', Buffer=Buffer,
                             TransformListener=lambda b, n, **kw: None,
                             TransformException=TransformException,
                             TransformBroadcaster=Broadcaster),
    }
    for name, m in fakes.items():
        monkeypatch.setitem(sys.modules, name, m)
    for name in MODS:
        monkeypatch.delitem(sys.modules, name, raising=False)
    m = importlib.import_module('block_perception.yolo_world_node')
    m.overrides = overrides
    yield m
    for name in MODS:
        sys.modules.pop(name, None)


def make_node(mod, dets, **params):
    base = dict(target_class='plush',
                distractor_classes=['chair', 'table'],
                target_frame='base_link', block_height=BLOCK_H,
                min_area_px=150, max_rate_hz=1000.0,
                image_topic='/img', camera_info_topic='/info')
    base.update(params)
    mod.overrides.clear()
    mod.overrides.update(base)

    class Fake(mod.YoloWorldNode):
        def _load_model(self):
            return None

        def _infer(self, bgr):
            return list(dets)

    node = Fake()
    node.camera_info_callback(NS(k=[FX, 0, CX, 0, FY, CY, 0, 0, 1], d=[],
                                 distortion_model='plumb_bob'))
    return node


def image(w=640, h=480, patch=None):
    img = np.full((h, w, 3), 128, np.uint8)
    if patch:
        x1, y1, x2, y2, bgr = patch
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), bgr, -1)
    return NS(header=NS(stamp=None, frame_id='cam_optical'), data=img)


def box_at(P, half=25, conf=0.8, cls=0):
    u, v, _ = project(P)
    return (u - half, v - half, u + half, v + half, conf, cls)


BLOCK_WORLD = np.array([0.40, 0.10, BLOCK_H / 2])


def test_box_center_becomes_block_tf_at_right_place(mod):
    node = make_node(mod, [box_at(BLOCK_WORLD)])
    node.image_callback(image())
    sent = node.tf_broadcaster.sent
    assert len(sent) == 1
    assert sent[0].child_frame_id == 'block'
    assert sent[0].header.frame_id == 'cam_optical'
    t = sent[0].transform.translation
    expected = project(BLOCK_WORLD)[2]
    assert np.allclose([t.x, t.y, t.z], expected, atol=1e-6)


def test_wrong_block_height_moves_the_estimate(mod):
    node = make_node(mod, [box_at(BLOCK_WORLD)], block_height=0.02)
    node.image_callback(image())
    t = node.tf_broadcaster.sent[0].transform.translation
    assert not np.allclose([t.x, t.y, t.z], project(BLOCK_WORLD)[2], atol=1e-3)


def test_nothing_detected_publishes_no_tf(mod):
    node = make_node(mod, [])
    node.image_callback(image())
    assert node.tf_broadcaster.sent == []


def test_distractor_overlap_publishes_no_tf(mod):
    target = box_at(BLOCK_WORLD, conf=0.4, cls=0)
    chair = (target[0] - 3, target[1] - 3,
             target[2] + 3, target[3] + 3, 0.9, 1)
    node = make_node(mod, [target, chair])
    node.image_callback(image())
    assert node.tf_broadcaster.sent == []


def test_low_confidence_publishes_no_tf(mod):
    node = make_node(mod, [box_at(BLOCK_WORLD, conf=0.05)])
    node.image_callback(image())
    assert node.tf_broadcaster.sent == []


def test_far_target_beyond_max_range_is_dropped(mod):
    node = make_node(mod, [box_at(BLOCK_WORLD)], max_range_m=0.2)
    node.image_callback(image())
    assert node.tf_broadcaster.sent == []


def test_throttle_skips_frames_between_runs(mod):
    node = make_node(mod, [box_at(BLOCK_WORLD)], max_rate_hz=0.5)
    node.image_callback(image())
    node.image_callback(image())
    assert len(node.tf_broadcaster.sent) == 1


def test_color_gate_needs_target_color_inside_box(mod):
    box = box_at(BLOCK_WORLD)
    orange_bgr = (0, 128, 255)  # hue ~15
    params = dict(color_gate=True, min_color_fraction=0.5,
                  hsv_lower=[5, 100, 100], hsv_upper=[20, 255, 255])
    gray = make_node(mod, [box], **params)
    gray.image_callback(image())
    assert gray.tf_broadcaster.sent == []

    colored = make_node(mod, [box], **params)
    colored.image_callback(image(patch=(*box[:4], orange_bgr)))
    assert len(colored.tf_broadcaster.sent) == 1


def test_debug_image_is_published_with_boxes(mod):
    node = make_node(mod, [box_at(BLOCK_WORLD)])
    node.image_callback(image())
    sent = node.pubs['/block_detector/yolo_debug_image'].sent
    assert len(sent) == 1 and sent[0].data.shape == (480, 640, 3)


def test_node_name_is_separate_from_hsv_node(mod):
    node = make_node(mod, [])
    assert node.name == 'yolo_world_node'
    