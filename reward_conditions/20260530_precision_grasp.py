"""Precision-focused reward profile for tomato harvest grasp learning."""

from rl_grasp_env import HarvestRewardWeights


PROFILE = {
    "key": "precision_grasp",
    "description": "토마토 X축이 막대 끝을 관통하고 양쪽 집게 접촉점이 맞는지를 강하게 보는 후보.",
    "reward_weights": HarvestRewardWeights(
        harvested=170.0,
        approach_success=20.0,
        tomato_removed=40.0,
        returned_home=25.0,
        contact_error_m=230.0,
        tool_tip_x_axis_offset_m=190.0,
        tool_tip_below_center_m=170.0,
        blue_alignment_deficit=105.0,
        crop_collision=170.0,
        tool_robot_collision=120.0,
        ground_collision=120.0,
        candidate_collision=35.0,
        not_removed_after_attach=95.0,
        action_l2=2.5,
    ),
    "train_overrides": {
        "target_tolerance": 0.020,
        "object_pos_jitter": [0.004, 0.004, 0.002],
        "object_radius_jitter": 0.001,
        "max_grasp_offset": 0.018,
        "max_gripper_z_offset_deg": 55.0,
    },
    "ppo_overrides": {
        "learning_rate": 0.00022,
        "ent_coef": 0.001,
    },
}
