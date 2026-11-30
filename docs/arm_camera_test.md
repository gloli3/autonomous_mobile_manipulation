# Testing the block pose node on the arm camera

Goal: confirm that `/block_pose` matches the block's true position on the real robot.

## 1. Check detection on the camera (no ROS)

```bash
v4l2-ctl --list-devices
python3 tools/webcam_pose_test.py --camera /dev/video<N> --cap-width 1280 --cap-height 720
```

Place the block in view. Adjust the sliders until the `mask` window shows only the block.
Press `p` to print the thresholds as ROS parameters. This script ignores lens distortion,
so use it for color tuning only.

## 2. Publish and calibrate the camera

The camera is a 130-degree UVC webcam, so it has strong lens distortion.

1. Launch `usb_cam` with the right `video_device`, `pixel_format`, image size, and a
   `frame_id` that is an optical frame (z forward, x right, y down). The default
   `frame_id` is not an optical frame, so a static transform from the arm's camera link
   to an optical frame may be needed.
2. Calibrate with a checkerboard:
   `ros2 run camera_calibration cameracalibrator --size <inner corners> --square <meters> --ros-args -r image:=<image topic> -r camera:=<camera namespace>`.
   Try the standard model first; check `--help` for the fisheye option if straight lines
   still look curved.
3. Save the result and set `camera_info_url` in `usb_cam` to the saved YAML.
4. Lock exposure and white balance if possible, so the color does not drift.

## 3. Check TF

The chain is `base_link -> arm mount plate -> arm joints -> camera`. The plate transform is
measured by hand and must be published as a static transform. Verify with:

```bash
ros2 run tf2_ros tf2_echo base_link <camera frame>
```

The camera's z should match its real height above the ground. On a TurtleBot3, `base_link`
sits slightly above the floor, so `base_footprint` may be the better `target_frame`.

## 4. Run the node and measure

Build and source the workspace (`colcon build --packages-select block_perception`), put the arm in a fixed scan pose, then run (or use `ros2 launch block_perception block_pose.launch.py`):

```bash
ros2 run block_perception block_pose_node --ros-args \
  -p image_topic:=<image topic> -p camera_info_topic:=<camera_info topic> \
  -p target_frame:=base_link -p block_height:=<block full height in meters>
```

Put the block at 5 or more spots. Measure each block center from the `base_link` origin
(midpoint between the drive wheels): x forward, y left, in meters. Compare with
`ros2 topic echo /block_pose`.

## Results

| Spot | Measured x | Measured y | Published x | Published y | Error (cm) |
|---|---|---|---|---|---|
| 1 | | | | | |
| 2 | | | | | |
| 3 | | | | | |
| 4 | | | | | |
| 5 | | | | | |

Notes: a consistent offset suggests an error in the mount transform or camera height; error
that grows with distance suggests tilt, plane height (`block_height`), or lens distortion.
