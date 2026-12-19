# FetchBot perception (`block_perception`)

Perception for FetchBot, our TurtleBot3 + SO-101 arm that finds a yellow plushie, picks it up and brings it back (EECS C106A/206A, Team 38).

The package finds the target in the wrist-camera image and publishes its 3D position as a TF frame called `block`. The mission code in the main repo, [pitothepi/eecs-206-final-project-ws](https://github.com/pitothepi/eecs-206-final-project-ws), uses that frame to approach and grasp the plushie. Project page: https://abelblue3.github.io/fetchbot

## What the final system uses

The demo runs **`yolo_world_node`** with the prompt `"yellow plush toy"`. It is started by the main repo's `mission.launch.py` with `detector:=yolo`.

```
wrist camera image
   -> YOLO-World boxes (text prompt "yellow plush toy")
   -> reject boxes centered on the gripper jaws, low-confidence, tiny, huge or very thin boxes
   -> take the center of the best box
   -> undistort the pixel, cast a ray from the camera
   -> intersect the ray with a horizontal plane at half the plushie's height
   -> publish the TF  <camera optical frame> -> block
```

The mission's state machine takes several fresh `block` samples, drops outliers and averages them.

### Localization

`yolo_world_node` is a subclass of `block_pose_node`, so everything after detection is shared:

1. Undistort the box center with the camera's intrinsics and distortion coefficients (`camera_info`).
2. Cast a ray through that pixel in the camera frame.
3. Look up the camera pose at the image timestamp from TF and rotate the ray into `target_frame` (use `base_footprint`, where the floor is z = 0).
4. Intersect the ray with the plane at `z = block_height / 2`. Reject results that are behind the camera or beyond `max_range_m`.
5. Publish the intersection as the `block` transform.

The plushie is assumed to rest on the floor. Error grows quickly with distance, and an error in the camera's tilt of about 1 degree moves a target 1.7 m away by roughly 0.2 m.

### Detection settings (`config/yolo_world.yaml`)

| Parameter | Value | Why |
|---|---|---|
| `model_path` | `yolov8s-worldv2.pt` | YOLO-World small model (via `ultralytics`) |
| `target_class` | set at launch | The text prompt. The demo uses `"yellow plush toy"` (the file's default is `"stuffed animal"`) |
| `detect_conf` | 0.15 | Minimum confidence for the target box |
| `min_area_px` | 40 | Smallest box that counts, so the plushie is still found at long range |
| `max_rate_hz` | 10 | The model runs at most this often |
| `max_area_frac` | 0.25 | Reject boxes covering more than this share of the image |
| `max_aspect` | 2.5 | Reject very long or thin boxes |
| `ignore_regions` | 3 regions | Reject boxes centered on the gripper jaws |
| `distractor_classes` | none in the final config | Extra prompts were tried in the lab and none worked best, so they are off |
| `block_height` | 0.065 (default) | Full height of the target in meters. The mission launch passes the measured value |

**Gripper-jaw mask.** The fixed jaw's screw heads look like eyes, and YOLO-World scored the jaw as a plush toy. `ignore_regions` lists normalized rectangles (`x1, y1, x2, y2`) in the 640x360 image. A box whose center falls inside one is rejected. These are rejection zones, not an image mask. The final config has three: the fixed jaw on the right edge, the tip of the moving jaw, and the lower part of the moving jaw.

## Run it

Needs ROS 2 Humble and `pip install ultralytics`. Run one detector at a time: both publish the same `block` frame.

```bash
ros2 launch block_perception yolo_world.launch.py target_class:="yellow plush toy" block_height:=0.063
```

Defaults: `image_topic:=/follower/image_raw`, `camera_info_topic:=/follower/camera_info`. Set `target_frame` in the YAML or on the command line (for example `base_footprint`).

In the full system, start everything from the main repo instead (see its `magic_words.txt`), using `detector:=yolo yolo_target:="yellow plush toy"`.

Debug views:
- `/block_detector/yolo_debug_image`: every box with its label and confidence. Green is the chosen target, red is a rejected target candidate, gray is another class.
- `/block_detector/debug_image`: the base node's debug image.

To detect a different object, change `target_class` and `block_height`. No retraining is needed.

## Earlier approach: HSV color thresholding

We first found the plushie with HSV color thresholding (`block_pose_node`). It is fast and needs no model, but it only knows a color range, so it has to be re-tuned for each new object and each lighting change.

- `block_pose_node`: keeps the largest blob inside the HSV range. Default range `[27, 30, 110]` to `[37, 100, 255]` (a pale yellow).
- `hsv_candidate_node.py` and `hsv_backup.yaml`: a backup detector that scores every yellow blob with size and shape filters. It is run by hand only and is not part of the launched pipeline.
- `tools/hsv_tune.py` and `tools/webcam_pose_test.py`: webcam tools for tuning the thresholds and testing pose estimation.

The main repo selects the detector with `detector:=hsv` or `detector:=yolo`. The demo uses `yolo`.

## Repository layout

```
block_perception/   block_pose_node.py, yolo_world_node.py, yolo_select.py
config/             yolo_world.yaml, block_pose.yaml, block_pose_green.yaml
launch/             yolo_world.launch.py, block_pose.launch.py
hsv_candidate_node.py, hsv_backup.yaml
tools/              hsv_tune.py, webcam_pose_test.py
docs/               arm_camera_test.md
test/               test_yolo_select.py, test_yolo_world_node.py
test_hsv_candidate_node.py
```

`docs/arm_camera_test.md` is the procedure for checking that the published `block` position matches the object's true position on the real robot.

## Tests

```bash
python3 -m pytest -q
```

The tests use synthetic images and stub ROS and model objects. They do not need hardware.
