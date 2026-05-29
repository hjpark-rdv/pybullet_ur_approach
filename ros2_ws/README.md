# Tomato MoveIt Teach Workspace

RViz에서 토마토 기준 grasp pose를 직접 움직여 저장하는 ROS2/MoveIt 티칭 환경입니다.

```bash
cd /root/pybullet_ur_approach/ros2_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
ros2 launch tomato_moveit_teach teach.launch.py
```

현재 컨테이너처럼 기본 `ros2`가 Python 3.11로 실행되어 Humble의 Python 3.10 `rclpy`와 충돌하면, 아래 래퍼를 대신 쓰면 됩니다.

```bash
cd /root/pybullet_ur_approach/ros2_ws
./ros2_humble_py310.sh launch tomato_moveit_teach teach.launch.py
```

RViz/OpenGL이 없는 환경에서 ROS/MoveIt 노드와 저장 서비스만 검증하려면 아래처럼 실행할 수 있습니다.

```bash
cd /root/pybullet_ur_approach/ros2_ws
./ros2_humble_py310.sh launch tomato_moveit_teach teach.launch.py use_rviz:=false
```

RViz가 열리면 UR5 `tool0`에 PyBullet과 같은 15cm 노란 막대기, 파란/주황 집게, 집게 사이 `grasp_tf`가 붙어 보입니다. `tool_gripper_z_joint`가 막대기 끝 기준 집게 회전각이고, `TeachGraspMarker`의 노란 6DoF 마커를 토마토 주변으로 옮기고 돌립니다. 현재 마커 pose를 저장하려면 다른 터미널에서 아래 명령을 실행합니다.

MoveIt의 `Plan & Execute`는 실제 로봇이 아니라 `/fake_ur5_controller/follow_joint_trajectory` 액션 서버로 전달됩니다. 이 fake controller가 `/joint_states`를 갱신하므로 RViz 안에서 UR5와 툴이 움직입니다.

```bash
cd /root/pybullet_ur_approach/ros2_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 service call /save_teach_marker_pose std_srvs/srv/Trigger {}
```

래퍼를 쓰는 환경에서는 서비스 호출도 아래처럼 실행하세요.

```bash
cd /root/pybullet_ur_approach/ros2_ws
./ros2_humble_py310.sh service call /save_teach_marker_pose std_srvs/srv/Trigger {}
```

저장 파일 기본값은 `/root/pybullet_ur_approach/taught_grasps_moveit.json`입니다. 현재 로봇의 집게 사이 `grasp_tf`를 그대로 저장하고 싶을 때는 `/save_grasp_pose` 서비스를 호출합니다.

현재 로봇 관절 각도를 저장하고 싶을 때는 `Plan & Execute`로 자세를 움직인 뒤 `/save_current_joints` 서비스를 호출합니다. `joint_positions_rad`와 `joint_positions_deg`가 같은 JSON 파일에 추가됩니다.

```bash
cd /root/pybullet_ur_approach/ros2_ws
./ros2_humble_py310.sh service call /save_current_joints std_srvs/srv/Trigger {}
```

RViz에서 `Plan`만 눌러 만든 가상 계획 자세를 저장하려면 `/save_taught_grasp` 서비스를 호출합니다. 이 값은 `/display_planned_path`의 마지막 trajectory point로부터 계산한 `base_link -> grasp_tf` pose, UR5 joint 6개, `tool_gripper_z_joint` 1개이며, 실제 `/joint_states`가 움직이지 않아도 저장됩니다.

```bash
cd /root/pybullet_ur_approach/ros2_ws
./ros2_humble_py310.sh service call /save_taught_grasp std_srvs/srv/Trigger {}
```
