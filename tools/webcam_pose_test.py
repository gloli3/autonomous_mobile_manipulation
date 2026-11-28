#!/usr/bin/env python3
"""
webcam_pose_test.py  --  no ROS needed (numpy + opencv-python only)

Use any laptop/USB webcam and any brightly colored, non-red object to:
  1. Tune the HSV color thresholds with sliders (the same ones the ROS nodes use).
  2. See how well the blob detector tracks the object (area, border, jitter).
  3. Optionally see a live floor-position estimate using the same ray / plane
     math as block_pose_node.py, if you tell it the camera height and tilt.

Install:   pip3 install numpy opencv-python
Run:       python3 webcam_pose_test.py
With pose: python3 webcam_pose_test.py --height 0.30 --pitch 35 --hfov 70 --object-height 0.05

Arm camera on Linux (find the device with: v4l2-ctl --list-devices):
           python3 webcam_pose_test.py --camera /dev/video2 --cap-width 1280 --cap-height 720

Keys:  q = quit,   p = print the current thresholds as ROS parameters

Notes on the pose overlay:
  * Position is reported as x forward, y left, in meters, measured from the
    point on the floor directly below the camera (like base_link).
  * --pitch is how far the camera is tilted DOWN from horizontal, in degrees.
  * --hfov is the HORIZONTAL field of view. Webcam specs usually quote the
    diagonal, so this is only an approximation unless you calibrate. Expect a
    few percent error, and more on wide-angle lenses (distortion is ignored).
  * --object-height is the object's full height in meters; the estimate uses
    the plane at half that height, like the ROS node's block_height.
"""
import argparse
import numpy as np
import cv2


def camera_rotation(pitch_rad):
    """Optical-frame axes (right, down, forward) as columns, in a frame with
    x forward, y left, z up. Same convention as synthetic_test_publisher.py."""
    f = np.array([np.cos(pitch_rad), 0.0, -np.sin(pitch_rad)])
    r = np.array([0.0, -1.0, 0.0])
    d = np.cross(f, r)
    return np.column_stack([r, d, f])


def pixel_to_floor(u, v, width, height_px, hfov_deg, cam_height, pitch_deg, object_height):
    """Pixel -> (x, y) on the plane z = object_height / 2. Returns None if the
    ray does not reach that plane (camera looking too level / upward)."""
    fx = (width / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
    cx, cy = width / 2.0, height_px / 2.0
    d_cam = np.array([(u - cx) / fx, (v - cy) / fx, 1.0])
    d_cam /= np.linalg.norm(d_cam)
    R = camera_rotation(np.radians(pitch_deg))
    d = R @ d_cam
    o = np.array([0.0, 0.0, cam_height])
    plane_z = object_height / 2.0
    if abs(d[2]) < 1e-9:
        return None
    s = (plane_z - o[2]) / d[2]
    if s <= 0:
        return None
    p = o + s * d
    return float(p[0]), float(p[1])


def find_blob(mask, min_area, border):
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area < min_area:
        return None
    x, y, w, h = cv2.boundingRect(c)
    H, W = mask.shape
    touches_border = (x < border or y < border or x + w > W - border or y + h > H - border)
    m = cv2.moments(c)
    if m['m00'] == 0:
        return None
    return m['m10'] / m['m00'], m['m01'] / m['m00'], area, c, touches_border


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--camera', default='0',
                    help='camera index (0, 2, ...) or device path (/dev/video2)')
    ap.add_argument('--cap-width', type=int, default=0,
                    help='request this capture width (with --cap-height); also asks for MJPG')
    ap.add_argument('--cap-height', type=int, default=0, help='request this capture height')
    ap.add_argument('--min-area', type=float, default=200)
    ap.add_argument('--border', type=int, default=10)
    ap.add_argument('--hfov', type=float, default=70.0, help='horizontal FOV, degrees')
    ap.add_argument('--height', type=float, default=None, help='camera height above floor, m')
    ap.add_argument('--pitch', type=float, default=None, help='camera tilt down, degrees')
    ap.add_argument('--object-height', type=float, default=0.05, help='object full height, m')
    args = ap.parse_args()

    source = int(args.camera) if str(args.camera).isdigit() else args.camera
    cap = cv2.VideoCapture(source)
    if args.cap_width and args.cap_height:
        # Cheap UVC webcams often default to a slow low-res mode; MJPG gives full frame rate.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.cap_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.cap_height)
    if not cap.isOpened():
        raise SystemExit('Could not open camera. macOS: allow camera access for your terminal '
                         '(System Settings > Privacy & Security > Camera). Linux: check the device '
                         'with `v4l2-ctl --list-devices`, make sure no other program (e.g. usb_cam) '
                         'is using it, and that you have permission to read /dev/video*.')

    cv2.namedWindow('controls')
    # defaults are the yellow range used in the ROS nodes
    for name, init, mx in [('H low', 20, 179), ('H high', 35, 179),
                           ('S low', 100, 255), ('V low', 100, 255)]:
        cv2.createTrackbar(name, 'controls', init, mx, lambda _: None)

    do_pose = args.height is not None and args.pitch is not None
    kernel = np.ones((5, 5), np.uint8)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        H_img, W_img = frame.shape[:2]
        lo = np.array([cv2.getTrackbarPos('H low', 'controls'),
                       cv2.getTrackbarPos('S low', 'controls'),
                       cv2.getTrackbarPos('V low', 'controls')], np.uint8)
        hi = np.array([cv2.getTrackbarPos('H high', 'controls'), 255, 255], np.uint8)

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, lo, hi)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        blob = find_blob(mask, args.min_area, args.border)
        if blob is not None:
            u, v, area, contour, cut = blob
            color = (0, 165, 255) if cut else (0, 255, 0)
            cv2.drawContours(frame, [contour], -1, color, 2)
            cv2.circle(frame, (int(u), int(v)), 5, (0, 0, 255), -1)
            lines = [f'pixel ({u:.0f}, {v:.0f})  area {area:.0f}']
            if cut:
                lines.append('touches image border: centroid biased')
            if do_pose:
                est = pixel_to_floor(u, v, W_img, H_img, args.hfov, args.height,
                                     args.pitch, args.object_height)
                lines.append('ray misses floor plane' if est is None else
                             f'floor x={est[0]:.3f} m forward, y={est[1]:.3f} m left')
            for i, t in enumerate(lines):
                cv2.putText(frame, t, (10, 25 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (255, 255, 255), 2)
        else:
            cv2.putText(frame, 'no detection', (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 0, 255), 2)

        cv2.imshow('camera', frame)
        cv2.imshow('mask', mask)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('p'):
            print(f'-p hsv_lower:="[{lo[0]},{lo[1]},{lo[2]}]" '
                  f'-p hsv_upper:="[{hi[0]},{hi[1]},{hi[2]}]"')

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
