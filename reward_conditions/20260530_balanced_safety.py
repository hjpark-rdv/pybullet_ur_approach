"""Balanced reward profile for tomato harvest grasp learning."""

from rl_grasp_env import HarvestRewardWeights


PROFILE = {
    "key": "balanced_safety",
    "description": "수확 성공, home 복귀, 접촉 정밀도, 충돌 회피를 균형 있게 보는 기본 후보.",
    "reward_weights": HarvestRewardWeights(
        harvested=180.0,
        approach_success=20.0,
        tomato_removed=45.0,
        returned_home=35.0,
        contact_error_m=130.0,
        tool_tip_x_axis_offset_m=95.0,
        tool_tip_below_center_m=150.0,
        blue_alignment_deficit=45.0,
        crop_collision=220.0,
        tool_robot_collision=130.0,
        ground_collision=130.0,
        candidate_collision=25.0,
        not_removed_after_attach=90.0,
        action_l2=1.5,
    ),
    "train_overrides": {
        "object_pos_jitter": [0.006, 0.006, 0.003],
        "object_radius_jitter": 0.0015,
        "max_grasp_offset": 0.025,
        "max_gripper_z_offset_deg": 75.0,
    },
    "ppo_overrides": {
        "learning_rate": 0.0003,
        "ent_coef": 0.002,
    },
}
