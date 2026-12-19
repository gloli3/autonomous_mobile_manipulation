#!/usr/bin/env python3
"""Find an HSV threshold range for an object from a still image.

You outline the object (polygon or rectangle); the script then
  1. prints HSV percentiles of the pixels inside the outline,
  2. searches for the [hsv_lower, hsv_upper] box that best separates the
     outlined pixels from everything else in the frame (pixel F-score),
  3. runs block_pose_node's detect pipeline (inRange -> 5x5 open/close ->
     largest contour) with that range and reports whether the winning blob
     actually lands on the object,
  4. writes a side-by-side visualization (overlay | mask).

Outlining:
  --poly "x1,y1;x2,y2;..."   polygon in full-image pixel coords
  --roi  x,y,w,h             rectangle (includes some background, less precise)
  (neither)                  interactive: left-click polygon points, right-click
                             to undo, Enter/Space to finish (needs a display)

Getting an image:
  --grab TOPIC               grab one frame from a ROS sensor_msgs/Image topic
                             and save it to IMAGE first (needs ROS sourced)

Example:
  python3 hsv_tune.py snap.png --grab /follower/image_raw
  python3 hsv_tune.py snap.png --poly "870,700;940,705;1020,735;1015,800;900,812;866,730"

Add more labeled frames (different poses / lighting) to tune one range that
works across all of them:  --also other.png:"x1,y1;x2,y2;..."   (repeatable)

Search: pixel-level F-beta box search, then a refinement that maximizes
IoU(largest blob, outline) - bg_weight * (largest background blob / object area)
using the node's exact pipeline, so the object wins by a safe margin.
"""
import argparse
import sys

import cv2
import numpy as np


# ---------------------------------------------------------------- input -----

def grab_frame(topic, path, timeout=15.0):
    import time
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import Image
    from cv_bridge import CvBridge

    rclpy.init()
    node = Node('hsv_tune_grabber')
    bridge = CvBridge()
    frames = []
    node.create_subscription(
        Image, topic, lambda m: frames.append(bridge.imgmsg_to_cv2(m, 'bgr8')),
        rclpy.qos.qos_profile_sensor_data)
    t0 = time.time()
    # skip the first few frames: auto-exposure / stale buffers
    while len(frames) < 5 and time.time() - t0 < timeout:
        rclpy.spin_once(node, timeout_sec=0.5)
    node.destroy_node()
    rclpy.shutdown()
    if not frames:
        sys.exit(f'no frames received on {topic}')
    cv2.imwrite(path, frames[-1])
    print(f'saved frame from {topic} -> {path}  ({frames[-1].shape[1]}x{frames[-1].shape[0]})')


def parse_poly(s):
    pts = [tuple(int(float(v)) for v in p.split(',')) for p in s.split(';') if p.strip()]
    if len(pts) < 3:
        sys.exit('--poly needs at least 3 points')
    return np.array(pts, np.int32)


def interactive_poly(img):
    """Click polygon points on a (possibly downscaled) window."""
    scale = min(1.0, 1280 / img.shape[1], 800 / img.shape[0])
    disp_base = cv2.resize(img, None, fx=scale, fy=scale)
    pts = []
    win = 'outline object: L-click add, R-click undo, Enter finish, Esc quit'

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            pts.append((x / scale, y / scale))
        elif ev == cv2.EVENT_RBUTTONDOWN and pts:
            pts.pop()

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        d = disp_base.copy()
        sp = [(int(x * scale), int(y * scale)) for x, y in pts]
        for p in sp:
            cv2.circle(d, p, 3, (0, 0, 255), -1)
        if len(sp) > 1:
            cv2.polylines(d, [np.array(sp)], len(sp) > 2, (0, 255, 0), 1)
        cv2.imshow(win, d)
        k = cv2.waitKey(20) & 0xFF
        if k in (13, 10, 32) and len(pts) >= 3:
            break
        if k == 27:
            sys.exit('aborted')
    cv2.destroyWindow(win)
    poly = np.array(pts, np.int32)
    print('polygon (reuse with --poly): "' + ';'.join(f'{x},{y}' for x, y in poly) + '"')
    return poly


def make_mask(shape, poly=None, roi=None):
    m = np.zeros(shape[:2], np.uint8)
    if poly is not None:
        cv2.fillPoly(m, [poly], 255)
    else:
        x, y, w, h = roi
        m[y:y + h, x:x + w] = 255
    return m


# ------------------------------------------------------------- analysis -----

def node_detect(hsv, lo, hi):
    """Same pipeline as BlockPoseNode.detect_block (minus area/border checks)."""
    mask = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    k = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cs = sorted(cs, key=cv2.contourArea, reverse=True)
    return mask, cs


def fscore(hsv_flat, label, lo, hi, beta):
    inside = np.all((hsv_flat >= lo) & (hsv_flat <= hi), axis=1)
    tp = np.count_nonzero(inside & label)
    fp = np.count_nonzero(inside & ~label)
    fn = np.count_nonzero(~inside & label)
    if tp == 0:
        return 0.0, 0.0, 0.0
    p = tp / (tp + fp)
    r = tp / (tp + fn)
    b2 = beta * beta
    return (1 + b2) * p * r / (b2 * p + r), p, r


def search_range(hsv_flat, label, beta, ignore=None):
    """Coordinate ascent over the 6 bounds, seeded from object percentiles.

    hsv_flat: (N,3) int16, label: (N,) bool (True = object pixel).
    ignore: (N,) bool of pixels excluded from scoring (an erosion band around
    the outline, since hand-drawn edges are imprecise).
    """
    if ignore is not None:
        hsv_flat, label = hsv_flat[~ignore], label[~ignore]
    obj = hsv_flat[label]
    lo = np.percentile(obj, 2, axis=0).astype(int)
    hi = np.percentile(obj, 98, axis=0).astype(int)
    best = fscore(hsv_flat, label, lo, hi, beta)[0]
    steps = [8, 4, 2, 1]
    limits = [179, 255, 255]
    for step in steps:
        improved = True
        while improved:
            improved = False
            for c in range(3):
                for which, arr in (('lo', lo), ('hi', hi)):
                    for d in (-step, step):
                        cand = arr.copy()
                        cand[c] = np.clip(cand[c] + d, 0, limits[c])
                        l2, h2 = (cand, hi) if which == 'lo' else (lo, cand)
                        if l2[c] > h2[c]:
                            continue
                        f = fscore(hsv_flat, label, l2, h2, beta)[0]
                        if f > best + 1e-6:
                            best = f
                            if which == 'lo':
                                lo = cand
                            else:
                                hi = cand
                            arr = cand
                            improved = True
    return lo, hi, best


def blob_score(hsv, objmask, lo, hi, bg_weight):
    """IoU between the node's chosen blob (filled largest contour) and the
    outline, minus a penalty proportional to the biggest background blob
    (relative to the object's area) so the object wins by a safe margin."""
    _, cs = node_detect(hsv, lo, hi)
    if not cs:
        return 0.0
    obj = objmask > 0
    obj_area = np.count_nonzero(obj)
    cm = np.zeros(objmask.shape, np.uint8)
    cv2.drawContours(cm, cs[:1], -1, 255, -1)
    a = cm > 0
    iou = np.count_nonzero(a & obj) / np.count_nonzero(a | obj)
    # biggest blob that is mostly off the object (check the top few only)
    bg = 0.0
    for c in cs[:6]:
        x, y, w, h = cv2.boundingRect(c)
        if np.count_nonzero(obj[y:y + h, x:x + w]) < 0.5 * w * h:
            bg = max(bg, cv2.contourArea(c))
    return iou - bg_weight * bg / obj_area


def refine_blob(hsvs, objmasks, lo, hi, bg_weight):
    """Coordinate ascent on mean blob IoU over all frames -- this is what the
    node actually uses (largest external contour -> centroid), so holes in the
    mask don't matter but the outer boundary and the winning blob do."""
    limits = [179, 255, 255]
    score = lambda l, h: float(np.mean([blob_score(s, m, l, h, bg_weight) for s, m in zip(hsvs, objmasks)]))
    best = score(lo, hi)
    for step in (8, 4, 2):
        improved = True
        while improved:
            improved = False
            for c in range(3):
                for which in ('lo', 'hi'):
                    for d in (-step, step):
                        l2, h2 = lo.copy(), hi.copy()
                        tgt = l2 if which == 'lo' else h2
                        tgt[c] = np.clip(tgt[c] + d, 0, limits[c])
                        if l2[c] > h2[c]:
                            continue
                        f = score(l2, h2)
                        if f > best + 1e-4:
                            best, lo, hi, improved = f, l2, h2, True
    return lo, hi, best


def describe(hsv, objmask):
    px = hsv[objmask > 0].reshape(-1, 3)
    print(f'\nobject pixels: {len(px)}')
    print('          p1   p5  p25  p50  p75  p95  p99')
    for i, name in enumerate('HSV'):
        q = np.percentile(px[:, i], [1, 5, 25, 50, 75, 95, 99]).astype(int)
        print(f'  {name}   ' + ' '.join(f'{v:4d}' for v in q))


def report(name, hsv, objmask, lo, hi):
    mask, cs = node_detect(hsv, lo, hi)
    obj = objmask > 0
    cov = np.count_nonzero(mask[obj]) / max(1, np.count_nonzero(obj))
    print(f'\n[{name}] hsv_lower: [{lo[0]}, {lo[1]}, {lo[2]}]  hsv_upper: [{hi[0]}, {hi[1]}, {hi[2]}]')
    print(f'  object coverage after morphology: {cov:.0%}')
    ok = False
    for j, c in enumerate(cs[:4]):
        cm = np.zeros_like(mask)
        cv2.drawContours(cm, [c], -1, 255, -1)
        on_obj = np.count_nonzero(cm[obj]) / max(1, np.count_nonzero(cm))
        tag = 'OBJECT' if on_obj > 0.5 else 'background'
        print(f'  blob #{j}: area {int(cv2.contourArea(c)):7d}  bbox {cv2.boundingRect(c)}  '
              f'{on_obj:.0%} on object -> {tag}')
        if j == 0:
            ok = on_obj > 0.5
    print('  => largest blob is the object' if ok else '  => WARNING: largest blob is NOT the object')
    return mask, cs, ok


def visualize(img, objmask, mask, cs, path):
    ov = img.copy()
    oc, _ = cv2.findContours(objmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(ov, oc, -1, (255, 0, 255), 2)          # your outline: magenta
    if cs:
        cv2.drawContours(ov, cs[:1], -1, (0, 255, 0), 4)    # node's pick: green
    m3 = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    out = np.hstack([ov, m3])
    s = min(1.0, 1920 / out.shape[1])
    cv2.imwrite(path, cv2.resize(out, None, fx=s, fy=s))
    print(f'\nvisualization -> {path}  (magenta = your outline, green = largest blob)')


# ----------------------------------------------------------------- main -----

def load_labeled(path, poly_s=None, roi_s=None):
    img = cv2.imread(path)
    if img is None:
        sys.exit(f'cannot read {path}')
    if poly_s:
        poly = parse_poly(poly_s)
        objmask = make_mask(img.shape, poly=poly)
    elif roi_s:
        objmask = make_mask(img.shape, roi=[int(v) for v in roi_s.split(',')])
    else:
        objmask = make_mask(img.shape, poly=interactive_poly(img))
    return img, objmask


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('image')
    ap.add_argument('--grab', metavar='TOPIC', help='grab a frame from this ROS image topic into IMAGE first')
    ap.add_argument('--poly', help='object polygon "x1,y1;x2,y2;..."')
    ap.add_argument('--roi', help='object rectangle x,y,w,h')
    ap.add_argument('--also', action='append', default=[], metavar='IMAGE:POLY',
                    help='extra labeled frame to tune jointly (repeatable)')
    ap.add_argument('--beta', type=float, default=0.5,
                    help='F-beta weight; <1 favors precision (fewer background hits), default 0.5')
    ap.add_argument('--edge', type=int, default=3,
                    help='ignore a band this many px wide on each side of the outline (default 3)')
    ap.add_argument('--bg-weight', type=float, default=1.0,
                    help='refine penalty per (largest background blob area / object area); '
                         'higher = bigger safety margin vs. background, lower = tighter fit (default 1.0)')
    ap.add_argument('--no-refine', action='store_true',
                    help='skip the blob-IoU refinement stage (pixel F-score only)')
    ap.add_argument('--out',default=None, help='visualization path (default IMAGE_hsv.jpg)')
    a = ap.parse_args()

    if a.grab:
        grab_frame(a.grab, a.image)

    frames = [load_labeled(a.image, a.poly, a.roi)]
    for spec in a.also:
        p, poly = spec.split(':', 1)
        frames.append(load_labeled(p, poly_s=poly))

    # Pool pixels from all frames (downsampled 2x for speed).
    all_hsv, all_lab, all_ign = [], [], []
    for img, objmask in frames:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        k = np.ones((2 * a.edge + 1, 2 * a.edge + 1), np.uint8)
        band = (cv2.dilate(objmask, k) > 0) & ~(cv2.erode(objmask, k) > 0) if a.edge > 0 \
            else np.zeros(objmask.shape, bool)
        sl = (slice(None, None, 2), slice(None, None, 2))
        all_hsv.append(hsv[sl].reshape(-1, 3).astype(np.int16))
        all_lab.append((objmask[sl] > 0).ravel())
        all_ign.append(band[sl].ravel())
    hsv_flat = np.concatenate(all_hsv)
    label = np.concatenate(all_lab)
    ignore = np.concatenate(all_ign)

    img0, obj0 = frames[0]
    hsv0 = cv2.cvtColor(img0, cv2.COLOR_BGR2HSV)
    describe(hsv0, obj0)

    lo, hi, f = search_range(hsv_flat, label, a.beta, ignore)
    _, p, r = fscore(hsv_flat[~ignore], label[~ignore], lo, hi, a.beta)
    print(f'\npixel-level range (F{a.beta:g}={f:.3f}, pixel precision {p:.0%}, recall {r:.0%}): '
          f'{lo.tolist()} {hi.tolist()}')

    if not a.no_refine:
        hsvs = [cv2.cvtColor(img, cv2.COLOR_BGR2HSV) for img, _ in frames]
        masks = [m for _, m in frames]
        print('refining on blob IoU (node pipeline, full res)...')
        lo, hi, iou = refine_blob(hsvs, masks, lo, hi, a.bg_weight)
        print(f'blob-level range (mean score {iou:.3f} = IoU - bg penalty): {lo.tolist()} {hi.tolist()}')

    for idx, (img, objmask) in enumerate(frames):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask, cs, _ = report(f'frame {idx}', hsv, objmask, lo, hi)
        if idx == 0:
            out = a.out or a.image.rsplit('.', 1)[0] + '_hsv.jpg'
            visualize(img, objmask, mask, cs, out)

    print('\nyaml:')
    print(f'    hsv_lower: [{lo[0]}, {lo[1]}, {lo[2]}]')
    print(f'    hsv_upper: [{hi[0]}, {hi[1]}, {hi[2]}]')


if __name__ == '__main__':
    main()
