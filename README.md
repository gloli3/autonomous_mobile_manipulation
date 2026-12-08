# FetchBot — improved HSV backup (lab-test profile)

This standalone detector is an additive alternative to Gloria's existing HSV node. It reuses the team's `BlockPoseNode` for ROS subscriptions, camera intrinsics, pixel-ray calculations and TF interfaces. It keeps the existing node name `block_pose_node` and publishes exactly one target transform, `wrist_camera_optical_frame` (or the image's optical frame) → `block`, with the original image timestamp. It does **not** replace any existing repository file. No repository changes have been pushed.

## What changed

- Evaluate every external HSV contour before selecting the largest plausible one.
- Filter tiny and very large regions, with adjustable morphology, optional aspect ratio, circularity and image-border checks.
- Intersect each surviving centroid ray with the plane at half the measured target height; reject invalid or out-of-range intersections.
- Optional approximate apparent size gates and ranking by expected apparent size (enabled in this provisional lemon-plushie profile). This is not direct depth or 3D measurement; it assumes an approximate optical depth based on the target center.
- Debug image shows accepted and rejected contours and rejection reasons. A separate binary mask topic shows the segmentation.
- Retains the existing pale-yellow color thresholds from Gloria's latest committed config. Red hue wrap is also supported if the target changes.

## Test it in the lab

1. Unzip into an accessible directory on the computer that will run vision. The computer must already have the team's ROS 2 Humble workspace, built `block_perception` package, `cv_bridge`, OpenCV and NumPy available. Tested against the interfaces of vision commits `06f9ca3` and `905220b` by source review; real ROS transport not tested here.
2. Source ROS and the correct workspace. Use the team's existing `ROS_DOMAIN_ID` and synchronized clocks. Launch the camera and TF publishers as usual. **Stop the original HSV and YOLO detector processes before starting this one.** Never run two `block` TF publishers together. Test detection with the robot stationary and do not start a mission until the target coordinates have been checked.
3. Review `hsv_backup.yaml`: the included provisional profile is for Aurora Palm Pals Yuzu Lemon (listed 6 in W × 4 in D × 3 in H). `block_height: 0.0762`, `expected_span_m: 0.125`, `min_span_m: 0.060`, `max_span_m: 0.230`. Measure the actual full height in its resting orientation and adjust if needed. For a different object, update height, size limits, expected span and HSV range before testing. Set the three span parameters to 0.0 for a size-filter-off comparison. The manufacturer and retailer listings are https://palmpals.com/products/33788-yuzu-lemon and https://www.target.com/p/-/A-89991637. Verify `image_topic`, `camera_info_topic`, `target_frame` and color thresholds against the live system. For a floor target use `base_footprint`, not `base_link`, so z=0 is the nominal floor.

```bash
source /opt/ros/humble/setup.bash
source /path/to/project_ws/install/setup.bash
cd /path/to/fetchbot_hsv_backup
python3 hsv_candidate_node.py --ros-args --params-file hsv_backup.yaml
```

The script imports the installed base package and does not need a rebuild. The same process can run on a lab machine, not necessarily on the Pi. If only compressed images are available, use the team's existing compressed-to-raw relay or start one separately and set `image_topic` to its raw output. The standard `mission.launch.py use_vision:=false` disables its built-in detector **and its image relay**; check that the chosen raw image topic is actually being published. Start the mission separately with the built-in detector disabled. Set the mission's `object_diameter` launch argument to the same measured full target height (provisional `object_diameter:=0.0762` for the lemon). That parameter also influences grasp/place heights, so verify the gripper approach separately. Do not change other mission parameters without coordinating with the team.

Inspect with:

```bash
ros2 topic list
ros2 run tf2_ros tf2_echo base_footprint block
ros2 run rqt_image_view rqt_image_view
```

View `/block_detector/debug_image` for candidate decisions (green selected, red rejected, amber other valid) and `/block_detector/hsv_mask` for the threshold mask. Compare with the original detector one at a time. If the target is not white in the mask, tune HSV before changing geometry filters. If `No camera TF at image time` appears, check clock synchronization, image timestamps and the TF tree. The experimental detector rejects missing exact-time TF by default; `allow_latest_tf: true` is an explicitly opt-in fallback for stationary tests only, not a fix for bad timing on a moving robot.

## Tuning guide

The code reads parameters at startup, so restart it after editing the YAML.

| Parameter | Initial setting | Notes |
|---|---:|---|
| `hsv_lower` / `hsv_upper` | [27,30,110] / [37,100,255] | Existing pale-yellow tuning, may not match the new camera or target |
| `min_area_px` | 50 | Existing 640x360 setting; tune for actual resolution |
| `max_area_fraction` | 0.45 | Experimental wall/door filter; reduce or disable (0.0) if too aggressive, especially close to target |
| `morphology_kernel` | 3 | Smaller than old 5; 1 disables opening/closing |
| `max_range_m` | 2.5 | Current mission's radius, not distance from the lens; test actual useful range |
| `min_range_m` | 0.0 | Optional exclusion of self-detections; avoid rejecting reachable targets |
| `max_aspect`, `min_circularity` | 0.0 | Disabled; sandbags/plushies are not necessarily circular |
| `min_span_m`, `max_span_m`, `expected_span_m` | 0.060, 0.230, 0.125 m | Enabled for lemon; broad provisional limits. Approximate apparent image-plane span, not exact 3D size. Set all three to 0.0 to compare against size filtering off. |

Limitations: a target missing from the color mask or joined to a wall in a single contour may still be missed; a floor-plane intersection is not proof an object is on the floor. A smaller plausible false positive can still be selected. A replacement camera requires correct camera intrinsics and extrinsics. The mission's existing multi-frame consistency checks still apply. Verify localization accuracy on measured target positions, and check grasping separately. Treat these as experimental settings, not a final calibration.

## Offline tests

```bash
python3 -m pytest -q
```

Tests use synthetic 640x360 scenes and an idealized camera model; the ROS adapter test uses stubs, not ROS hardware or a network. No matching yellow-plushie wrist-camera frames have been supplied yet; the shared green-ball screenshots do not validate this color/size profile. Physical hardware testing is still required.
