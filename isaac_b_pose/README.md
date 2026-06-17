# Isaac B-Pose Prototype

MoveIt을 붙이기 전 단계의 Isaac/Isaac Lab 실험 폴더입니다.

## 현재 범위

- 기존 RViz/MoveIt tomato layout의 8개 토마토와 main vine 회전 규칙을 독립 Python geometry로 분리했습니다.
- 각 토마토에 대해 C pose와 같은 orientation을 가지는 B pose를 계산합니다.
- B pose는 C pose에서 tomato Y축 접근 방향 뒤쪽으로 `pregrasp_distance`만큼 떨어진 위치입니다.
- CUDA batch evaluator로 다수의 랜덤 줄기 회전 상태를 GPU에서 병렬 계산합니다.
- Isaac Sim 데모는 아직 실제 UR IK가 아니라 gripper proxy가 B pose로 이동하는 시각 검증 단계입니다.
- Isaac Sim 데모의 gripper proxy는 B pose의 위치뿐 아니라 orientation도 같이 따라갑니다.
- Isaac Sim 데모에는 기본적으로 lightweight robot arm visual proxy가 같이 표시됩니다.
- robot visual proxy는 실제 UR articulation/IK가 아니라 화면 확인용입니다.

## 주요 명령

환경 확인:

```bash
cd /root/pybullet_ur_approach
./check_isaac_lab_env.sh
```

geometry/GPU 검증:

```bash
cd /root/pybullet_ur_approach
./test_isaac_b_pose_geometry.sh
```

화면 데모:

```bash
cd /root/pybullet_ur_approach
./run_isaac_b_pose_demo.sh
```

로봇 proxy를 숨기고 기존 gripper-only 형태로 확인:

```bash
cd /root/pybullet_ur_approach
./run_isaac_b_pose_demo.sh --robot-visual none
```

화면을 닫지 않고 확인:

```bash
cd /root/pybullet_ur_approach
./run_isaac_b_pose_demo.sh --stay-open
```

반복 재생:

```bash
cd /root/pybullet_ur_approach
./run_isaac_b_pose_demo.sh --loop --stay-open
```

고정 줄기 각도 데모:

```bash
cd /root/pybullet_ur_approach
./run_isaac_b_pose_demo.sh --stem-spin-deg 180
```

USD 씬 저장:

```bash
cd /root/pybullet_ur_approach
./run_isaac_b_pose_demo.sh --headless --stem-spin-deg 0 \
  --save-usd condition_results/isaac_b_pose_scene.usd
```

headless smoke test:

```bash
cd /root/pybullet_ur_approach
./run_isaac_b_pose_demo.sh --headless --stem-spin-deg 0 --seconds-per-tomato 0.01 --hold-seconds 0.01
```

CUDA batch만 직접 실행:

```bash
cd /root/pybullet_ur_approach
/root/isaaclab_env/bin/python isaac_b_pose/gpu_batch_b_pose.py \
  --num-envs 8192 \
  --device cuda \
  --dtype float64
```

## 검증 결과

2026-06-17 기준:

- Isaac Sim import OK
- CUDA device: NVIDIA GeForce RTX 3090 Ti
- geometry validation:
  - 0, 10, 20, 30, 90, -90, 180도 줄기 회전에서 56개 B pose 통과
  - 랜덤 줄기 회전 seed 1,2,3에서 96개 B pose 통과
- CUDA batch:
  - 8,192 env x 8 tomatoes = 65,536 cases
  - 약 0.13초, 약 50만 cases/sec
  - 축 오차 약 `1.5e-6 deg`
- Isaac headless smoke:
  - tomato_0부터 tomato_7까지 gripper proxy가 B pose 도달 로그 확인
  - 0도/180도/랜덤 줄기 회전에서 B pose 도달 로그 확인
  - robot visual proxy 생성 로그 확인

## 다음 단계

1. Isaac Lab vectorized environment로 gripper proxy task를 정식 env화합니다.
2. UR10e/UR5 계열 articulation과 custom tool/gripper를 붙입니다.
3. MoveIt 없이 differential IK 또는 policy/controller로 B pose 도달을 학습/평가합니다.
