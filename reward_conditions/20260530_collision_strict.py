"""Collision-strict reward profile for tomato harvest grasp learning."""

from rl_grasp_env import HarvestRewardWeights


PROFILE = {
    "key": "collision_strict",
    "description": "타겟 외 토마토, 중앙 줄기, 로봇 몸체, 바닥 충돌 penalty를 크게 둔 안전 우선 후보.",
    "reward_weights": HarvestRewardWeights(
        harvested=165.0,
        approach_success=18.0,
        tomato_removed=45.0,
        returned_home=55.0,
        contact_error_m=145.0,
        tool_tip_x_axis_offset_m=110.0,
        tool_tip_below_center_m=180.0,
        blue_alignment_deficit=60.0,
        crop_collision=360.0,
        tool_robot_collision=260.0,
        ground_collision=260.0,
        candidate_collision=60.0,
        not_removed_after_attach=120.0,
        action_l2=3.0,
    ),
    "train_overrides": {
        "target_tolerance": 0.024,
        "object_pos_jitter": [0.010, 0.010, 0.004],
        "object_radius_jitter": 0.002,
        "max_grasp_offset": 0.022,
        "max_gripper_z_offset_deg": 65.0,
    },
    "ppo_overrides": {
        "learning_rate": 0.00025,
        "ent_coef": 0.004,
    },
}
