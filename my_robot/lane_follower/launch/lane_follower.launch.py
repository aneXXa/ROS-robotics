import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory('lane_follower')
    default_params = os.path.join(pkg, 'config', 'sim.yaml')

    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=default_params),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('start_trial', default_value='traffic_light'),
        Node(
            package='lane_follower',
            executable='lane_follower',
            name='lane_follower',
            output='screen',
            parameters=[
                LaunchConfiguration('params_file'),
                {
                    'use_sim_time': LaunchConfiguration('use_sim_time'),
                    'start_trial': LaunchConfiguration('start_trial'),
                },
            ],
        ),
    ])
