import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'block_perception'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='todo',
    maintainer_email='todo@example.com',
    description='Detects a colored block in a camera image and publishes its 3D pose.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'block_pose_node = block_perception.block_pose_node:main',
            'yolo_world_node = block_perception.yolo_world_node:main',
        ],
    },
)
