"""Pick the detection to use from a list of YOLO-World boxes (no ROS needed).

Why this is a separate module: it is pure Python, so it can be unit tested without ROS or a model, and tuned on saved frames.

A detection is a tuple (x1, y1, x2, y2, conf, cls_idx) in pixels. ``classes`` is the list of text prompts given to the model;
``cls_idx`` indexes into it.

Open-vocabulary detectors label anything vaguely similar with the prompt when that is the only prompt.
Giving the model distractor classes makes it assign big unrelated objects to their own class, and the checks
below add extra filters on top.
"""


def box_area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def iou(a, b):
    """Intersection over union of two (x1, y1, x2, y2, ...) boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0


def select_detection(dets, classes, target, img_w, img_h, conf_min=0.25,
                     min_box_px=150, max_area_frac=0.25, max_aspect=2.5,
                     distractor_iou=0.5, reject_truncated=False, margin=5,
                     ignore_regions=()):
    """Return (best, rejected).

    best      -- (x1, y1, x2, y2, conf) of the chosen target box, or None.
    rejected  -- list of (det, reason) for every target-class box that failed a check.

    Target-class boxes are tried from most to least confident; the first one that
    passes every check wins. Checks:
      conf        confidence below conf_min
      masked      box center inside one of ignore_regions: (x1, y1, x2, y2) in
                  normalized image coordinates (0..1), e.g. the gripper jaws,
                  which are fixed in the wrist camera's image
      small       box area below min_box_px (pixels)
      large       box covers more than max_area_frac of the image
      aspect      long side / short side above max_aspect
      distractor  a box of another class with at least the same confidence
                  overlaps it by more than distractor_iou (the model thinks it
                  is that other thing)
      truncated   (only if reject_truncated) box touches the image border
    """
    if target not in classes:
        raise ValueError(f"target {target!r} is not in classes {classes!r}")
    target_idx = classes.index(target)
    candidates = sorted((d for d in dets if int(d[5]) == target_idx),
                        key=lambda d: d[4], reverse=True)
    others = [d for d in dets if int(d[5]) != target_idx]
    rejected = []
    for d in candidates:
        x1, y1, x2, y2, conf = d[:5]
        w, h = x2 - x1, y2 - y1
        area = box_area(d)
        reason = None
        cu, cv = (x1 + x2) / 2.0 / img_w, (y1 + y2) / 2.0 / img_h
        if conf < conf_min:
            reason = "conf"
        elif any(rx1 <= cu <= rx2 and ry1 <= cv <= ry2
                 for rx1, ry1, rx2, ry2 in ignore_regions):
            reason = "masked"
        elif area < min_box_px:
            reason = "small"
        elif area > max_area_frac * img_w * img_h:
            reason = "large"
        elif w <= 0 or h <= 0 or max(w / h, h / w) > max_aspect:
            reason = "aspect"
        elif any(o[4] >= conf and iou(d, o) > distractor_iou for o in others):
            reason = "distractor"
        elif reject_truncated and (x1 < margin or y1 < margin or
                                   x2 > img_w - margin or y2 > img_h - margin):
            reason = "truncated"
        if reason is None:
            return (x1, y1, x2, y2, conf), rejected
        rejected.append((d, reason))
    return None, rejected
