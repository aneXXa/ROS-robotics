"""TEST ONLY. Starts delta plus the temporary simulation harness.

The harness publishes /c_section and turns angular error into /cmd_vel so the
Gazebo car can move. It is not the final speed block or the final drive block.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory('autorace_delta')
    default_params = os.path.join(pkg, 'config', 'sim.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=default_params),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('section_mode', default_value='track'),
        DeclareLaunchArgument('force_section', default_value='-1'),
        Node(
            package='autorace_delta',
            executable='delta',
            name='delta',
            output='screen',
            parameters=[
                LaunchConfiguration('params_file'),
                {'use_sim_time': LaunchConfiguration('use_sim_time')},
            ],
        ),
        Node(
            package='autorace_delta',
            executable='test_only_harness',
            name='test_only_harness',
            output='screen',
            parameters=[
                {'use_sim_time': LaunchConfiguration('use_sim_time')},
                {'section_mode': LaunchConfiguration('section_mode')},
                {'force_section': LaunchConfiguration('force_section')},
            ],
        ),
    ])
