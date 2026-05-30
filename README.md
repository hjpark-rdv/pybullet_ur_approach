# PyBullet UR Approach Test

UR5 URDF와 절차형 방울토마토 송이를 PyBullet에 올리고, 필요할 때 inverse kinematics로 막대기 끝 집게의 `grasp_tf`가 토마토의 안전 grasp 지점에 오도록 이동하는 테스트 환경입니다.

## 실행

```bash
cd /root/pybullet_ur_approach
python -m pip install -r requirements.txt
python ur_approach_env.py --gui
```

기본 실행은 장면만 만들고 로봇은 움직이지 않습니다. grasp 동작까지 보려면 `--auto-grasp`를 붙입니다.

```bash
python ur_approach_env.py --gui --auto-grasp
```

헤드리스 grasp 검증은 GUI 없이 실행합니다.

```bash
python ur_approach_env.py --auto-grasp
```

## 자주 바꿀 옵션

```bash
python ur_approach_env.py --gui --object-pos 0.455 -0.175 0.34
```

- `--object-pos x y z`: 물체 중심 위치
- `--object-radius r`: 물체 반지름, 기본값 `0.036`
- `--tomato-layout new|old|mesh`: 방울토마토 배치 방식, 기본값 `new`
- `--clearance d`: `--approach-only` 모드에서 막대기 끝이 물체 표면 앞에서 멈출 거리
- `--tool-length m`: end effector `tool0`에 붙는 막대기 길이, 기본값 `0.15`
- `--tool-radius m`: 막대기 반지름, 기본값 `0.006`
- `--gripper-z-rot-deg deg`: 막대기 끝 rod-local Z축 기준 집게 회전각, 기본 grasp에서는 파란 집게가 꼭지 방향을 보도록 자동 계산되므로 수동 모드에서 주로 사용
- `--animate-gripper`: 집게를 rod-local Z축 기준 `-90`도와 `+90`도 사이에서 반복 회전, 기본 grasp 테스트에서는 쓰지 않는 표시용 옵션
- `--gripper-anim-period sec`: 집게 회전 왕복 주기, 기본값 `2.0`
- `--approach-roll-deg deg`: 막대기 +X 방향은 유지하면서 tool0를 X축 주변으로 돌리는 각도, 기본값 `90`
- `--approach-only`: 토마토를 잡는 대신 예전처럼 막대기 끝을 표면 앞 접근점까지 이동
- `--auto-grasp`: reset 후 로봇을 움직여 집게 사이 `grasp_tf`가 대상 토마토의 local +X 방향 grasp 지점에 오도록 이동
- `--teach-grasp`: GUI 슬라이더로 grasp target과 줄기 회피 경유점을 직접 티칭
- `--teach-save-path path`: `--teach-grasp`에서 `S` 키로 저장할 JSON 경로, 기본값 `taught_grasps.json`
- `--use-moveit-grasp`: RViz/MoveIt에서 `/save_taught_grasp`로 저장한 UR5 관절 6개와 `tool_gripper_z_joint`를 시작 자세로 사용
- `--approach-moveit-grasp`: 모든 토마토를 표시하고, 저장한 MoveIt best grasp를 기준으로 각 토마토를 순서대로 수확
- `--moveit-grasp-path path`: MoveIt 티칭 JSON 경로, 기본값 `taught_grasps_moveit.json`
- `--moveit-grasp-index n`: 불러올 MoveIt 티칭 record 번호, 기본값 `-1`은 마지막 저장값
- `--manual-gripper-rotation`: grasp 때 파란 집게 자동 정렬을 끄고 `--gripper-z-rot-deg`나 GUI 슬라이더 값을 사용
- `--disable-tool-robot-collision-check`: 막대기/그리퍼가 로봇 링크를 관통해도 모션 실패로 처리하지 않음
- `--tool-robot-collision-threshold m`: 막대기/그리퍼와 로봇 링크의 관통 허용 깊이, 기본값 `-0.002`
- `--disable-ground-collision-check`: 로봇/막대기/그리퍼가 바닥을 관통해도 모션 실패로 처리하지 않음
- `--ground-collision-threshold m`: 바닥 관통 허용 깊이, 기본값 `-0.002`
- `--disable-crop-collision-check`: 아직 수확하지 않은 다른 토마토나 중앙 줄기를 건드려도 모션 실패로 처리하지 않음
- `--crop-collision-threshold m`: 보호 작물 관통 허용 깊이, 기본값 `-0.001`
- `--carry-demo`: grasp 성공 후 end effector를 조금 움직여 토마토가 같이 따라오는지 확인
- `--carry-delta dx dy dz`: `--carry-demo`에서 사용할 end effector 이동량, 기본값 `0 0 0.10`
- `--robot-urdf path`: 다른 UR/그리퍼 URDF로 교체할 때 사용
- `--ee-link name`: URDF의 end effector link 이름
- `--steps n`: Cartesian waypoint 개수

기본 모델은 `assets/ur5/urdf/ur5.urdf`이고 기본 end effector 링크는 `tool0`입니다. UR10/UR10e/그리퍼 모델을 쓰려면 `--robot-urdf`와 `--ee-link`를 바꿔 같은 접근 테스트를 재사용할 수 있습니다.

UR5 URDF와 로봇 mesh는 ROS-Industrial `universal_robot`의 `ur_description`에서 가져와 PyBullet이 바로 읽을 수 있도록 상대 경로로 정리한 버전입니다. 라이선스는 `assets/ur5/LICENSE`에 같이 두었습니다.

테스트 물체는 기본적으로 절차적으로 만든 세로 송이 방울토마토 배치(`--tomato-layout new`)를 사용합니다. `Tomato3D_obj_1_textured/base.obj`는 배치와 각도 참고용으로 둔 asset이며 기본 실행에서는 불러오지 않습니다. `--tomato-layout mesh`는 mesh를 직접 확인할 때만 쓰는 디버그 옵션이고, `--tomato-layout old`는 이전의 규칙적인 좌우 8개 토마토 배치입니다. `--object-pos`는 그중 그리퍼가 잡을 대상 토마토의 중심 위치로 사용됩니다.

기본 end effector에는 `tool0`의 +X 방향으로 15cm 막대기가 붙습니다. 기본 시작 자세는 MoveIt에서 티칭한 home pose를 사용합니다. 기본 동작은 로봇을 움직이지 않고 초기 장면을 보여주는 것입니다. `--auto-grasp`를 붙이면 막대기 끝 집게 사이의 `grasp_tf`를 대상 토마토 중심에서 local +X 방향으로 살짝 이동한 지점에 맞춥니다. `--approach-only`에서는 접근 테스트의 오차와 clearance를 `tool0` 원점이 아니라 막대기 끝 기준으로 계산합니다.

GUI 실행 시 로봇 end effector에는 `ee_tf`, 각 토마토에는 `tomato_*_tf`가 표시됩니다. 축 색상은 X=빨강, Y=초록, Z=파랑이고, 토마토의 +Z는 꼭지/calyx 방향입니다.

GUI 카메라는 시작 시 토마토 군집이 잘 보이는 옆면 각도로 자동 설정됩니다.

집게 손가락 사이 중앙에도 `grasp_tf`가 표시됩니다. `--auto-grasp` 실행에서는 먼저 줄기 높이보다 위로 올라간 뒤, 줄기 반대편 경유점을 지나 토마토 위쪽 pre-grasp 지점으로 이동하고, 마지막에 위에서 아래로 내려옵니다. 이때 파란색 집게 쪽이 토마토 꼭지 방향인 `tomato_tf +Z`를 향하도록 gripper Z 회전각을 자동으로 맞춥니다.

best grasp 자세를 직접 티칭하려면 `python ur_approach_env.py --gui --teach-grasp`를 실행하세요. teach 모드에서는 PyBullet 왼쪽 GUI 패널이 켜지고, 그 슬라이더로 토마토 local offset, 줄기 회피 높이, 줄기 반대편 clearance, gripper 추가 회전각을 조정할 수 있습니다. PyBullet 창에서 `S`를 누르면 현재 값이 `taught_grasps.json`에 추가 저장됩니다.

RViz/MoveIt으로 자세를 맞추는 A안 환경은 `ros2_ws`에 있습니다.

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

RViz에는 UR5, 토마토 TF, 토마토 마커, MoveIt MotionPlanning 패널, 그리고 노란 `TeachGraspMarker` 6DoF 마커가 표시됩니다. UR5 `tool0`에는 PyBullet과 같은 15cm 노란 막대기, 파란/주황 집게, 집게 사이 `grasp_tf`가 붙어 있습니다. `tool_gripper_z_joint`가 막대기 끝 기준 집게 회전각이고, `gripper_z_rot_deg` launch argument는 그 joint의 초기값입니다.

MoveIt의 `Plan & Execute`는 실제 로봇이 아니라 `/fake_ur5_controller/follow_joint_trajectory` 액션 서버로 전달됩니다. 이 fake controller가 `/joint_states`를 갱신하므로 RViz 안에서 UR5와 툴이 움직입니다.

마커를 원하는 grasp 자세로 옮긴 뒤 다른 터미널에서 아래 서비스를 호출하면 `tomato_tf` 기준 pose가 `taught_grasps_moveit.json`에 저장됩니다.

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

현재 로봇의 집게 사이 `grasp_tf` 자체를 저장하고 싶을 때는 `/save_grasp_pose` 서비스를 호출하세요.

현재 로봇 관절 각도를 저장하고 싶을 때는 `Plan & Execute`로 자세를 움직인 뒤 `/save_current_joints` 서비스를 호출하세요. `joint_positions_rad`와 `joint_positions_deg`가 같은 JSON 파일에 추가됩니다.

```bash
cd /root/pybullet_ur_approach/ros2_ws
./ros2_humble_py310.sh service call /save_current_joints std_srvs/srv/Trigger {}
```

RViz에서 `Plan`만 눌러 만든 가상 계획 자세를 저장하려면 `/save_taught_grasp` 서비스를 호출하세요. 이 값은 `/display_planned_path`의 마지막 trajectory point로부터 계산한 `base_link -> grasp_tf` pose, UR5 joint 6개, `tool_gripper_z_joint` 1개이며, 실제 `/joint_states`가 움직이지 않아도 저장됩니다.

```bash
cd /root/pybullet_ur_approach/ros2_ws
./ros2_humble_py310.sh service call /save_taught_grasp std_srvs/srv/Trigger {}
```

저장한 MoveIt 자세를 PyBullet에서 그대로 시작 자세로 보려면 아래처럼 실행합니다.

```bash
cd /root/pybullet_ur_approach
python ur_approach_env.py --gui --use-moveit-grasp
```

다른 시작 자세에서 출발해서 저장한 best grasp 자세를 기준으로 전체 토마토를 수확하는 모션을 보려면 아래처럼 실행합니다. 각 토마토마다 막대기 끝 지점이 `tomato_tf +X` 축 위에 오도록 grasp target을 보정하고, 집게 한쪽이 꼭지 `tomato_tf +Z` 쪽, 다른 한쪽이 반대쪽을 잡도록 집게 축을 맞춥니다. 접근에 성공하면 토마토를 그리퍼에 붙이고, gripper Z 회전축을 줄기 방향에 맞춰 돌린 뒤, 토마토를 잡은 상태로 처음 시작 joint pose로 돌아와 토마토를 scene에서 제거합니다.

```bash
cd /root/pybullet_ur_approach
python ur_approach_env.py --gui --approach-moveit-grasp
```

이 수확 모션은 막대기/그리퍼/로봇 링크가 로봇 몸체, 바닥, 중앙 줄기, 아직 수확하지 않은 다른 토마토를 관통하면 실패로 기록합니다. 토마토 꼭지와 토마토로 이어지는 작은 가지는 grasp 대상이므로 접촉을 허용합니다.

토마토를 잡은 뒤 gripper Z축으로 비틀어 수확하는 회전 구간에서는 다른 토마토, 중앙 줄기, 작은 가지 접촉을 실패로 보지 않습니다. 접근과 home pose 복귀 구간에서는 보호 작물 충돌 검사를 다시 적용합니다.

## 강화학습

현재 RL 래퍼는 저장된 MoveIt best grasp 주변에서 `grasp_tf` 위치 offset 3개와 `tool_gripper_z_joint` offset 1개를 학습합니다. 기존 수확 루틴을 그대로 실행해서 성공 수확, 드롭 성공, 복귀 성공은 보상으로 주고, 로봇/바닥/보호 작물 충돌은 강한 penalty로 줍니다.

먼저 한 번만 smoke test를 돌려 보상 항목을 확인합니다.

```bash
cd /root/pybullet_ur_approach
python train_rl_grasp.py --smoke-test
```

짧게 PPO 학습을 시작하려면 아래처럼 실행합니다.

```bash
python train_rl_grasp.py --timesteps 256
```

학습된 모델을 한 번 평가하려면 저장된 모델 경로를 넘깁니다.

```bash
python train_rl_grasp.py --eval-model models/tomato_grasp_ppo.zip
```

grasp가 성공하면 토마토 본체와 초록색 꼭지/잎 visual이 그리퍼에 붙은 상태로 기록됩니다. 이후 로봇을 이동시키면 토마토도 같은 상대 자세를 유지하며 따라옵니다. GUI에서 바로 확인하려면 `python ur_approach_env.py --gui --carry-demo`를 실행하세요. `--carry-demo`는 내부적으로 grasp 동작을 먼저 수행합니다.

막대기 끝에는 표시용 집게 그리퍼가 붙어 있고, 집게의 +Z 방향은 end effector의 +Z 방향과 같습니다. 이 방향이 화면에서 보이는 end effector forward 축입니다. 집게는 막대기 끝에서 rod-local Z축을 중심으로 회전할 수 있습니다.

같은 접근점이어도 `--approach-roll-deg`를 바꾸면 다른 IK 자세를 만들 수 있습니다. 예를 들어 `0`, `90`, `180`, `-90`을 비교해보면 손목과 팔꿈치 자세가 달라집니다. 이전처럼 더 자연스럽게 보이는 팔 자세를 우선하려면 `--approach-roll-deg 180`을 써보세요.
