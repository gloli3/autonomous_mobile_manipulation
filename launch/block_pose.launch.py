import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    default_params = os.path.join(
        get_package_share_directory('block_perception'), 'config', 'block_pose_green.yaml')

    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=default_params),
        DeclareLaunchArgument('image_topic', default_value='/follower/image_raw'),
        DeclareLaunchArgument('camera_info_topic', default_value='/follower/camera_info'),
        # DeclareLaunchArgument('target_frame', default_value='follower/base_link'),
        DeclareLaunchArgument('block_height', default_value='0.025'),
        Node(
            package='block_perception',
            executable='block_pose_node',
            name='block_pose_node',
            output='screen',
            parameters=[
                LaunchConfiguration('params_file'),
                {
                    'image_topic': LaunchConfiguration('image_topic'),
                    'camera_info_topic': LaunchConfiguration('camera_info_topic'),
                    # 'target_frame': LaunchConfiguration('target_frame'),
                    'block_height': LaunchConfiguration('block_height'),
                },
            ],
        ),
    ])
