from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import UnlessCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    use_sim_time = LaunchConfiguration('use_sim_time')
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        Node(
            package='lane_follower',
            executable='robot_check',
            name='robot_check',
            output='screen',
            parameters=[{'use_sim_time': use_sim_time}],
        ),
        Node(
            package='lane_follower',
            executable='ned_imu',
            name='ned_imu',
            output='screen',
            condition=UnlessCondition(
                PythonExpression(["'", use_sim_time, "' == 'true'"])
            ),
        ),
    ])
