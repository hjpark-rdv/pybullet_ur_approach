cd /root/pybullet_ur_approach
rm -f /tmp/isaac_ur5_b_pose_target.json

CHECKPOINT="${ISAAC_UR5_B_POSE_CHECKPOINT:-/root/works/IsaacLab/logs/isaac_ur5_b_pose_curated_bc_fk_target_mixed/20260619_175514/model_final.zip}"

DISPLAY=:0 ./run_isaac_ur5_b_pose_rl_smoke_quiet.sh \
  --num-envs 1 \
  --steps 240 \
  --policy ppo \
  --policy-device cpu \
  --checkpoint "${CHECKPOINT}" \
  --control-mode joint_delta \
  --target-command-file /tmp/isaac_ur5_b_pose_target.json \
  --clear-target-command-file \
  --no-reset-on-success \
  --stop-on-success \
  --hold-seconds-on-success 3 \
  --print-final-state

# /root/works/IsaacLab/logs/isaac_ur5_b_pose_all8/20260619_145146/model_final.zip \

#  /root/works/IsaacLab/logs/isaac_ur5_b_pose_autocycle_bc/20260618_225836/model_final.zip \
