import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'lane_follower'

setup(
    name=package_name,
    version='0.2.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='robocar team',
    maintainer_email='team@robocar.local',
    description='Full AutoRace 2026 mission controller',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'lane_follower = lane_follower.mission_node:main',
            'robot_check = lane_follower.robot_check:main',
            'ned_imu = lane_follower.ned_imu:main',
        ],
    },
)
