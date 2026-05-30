"""Auto-generated reward profile for tomato harvest grasp learning."""

from rl_grasp_env import HarvestRewardWeights


PROFILE = {
    "key": 'auto_g001_0001_collision_escape',
    "description": '자동 생성 조건식. parent=balanced_safety, strategy=collision_escape, metrics=seed',
    "auto_parent_key": 'balanced_safety',
    "auto_generation": 1,
    "auto_strategy": 'collision_escape',
    "reward_weights": HarvestRewardWeights(
        harvested=180.0,
        approach_success=20.0,
        tomato_removed=45.0,
        returned_home=35.0,
        contact_error_m=130.0,
        tool_tip_x_axis_offset_m=95.0,
        tool_tip_below_center_m=150.0,
        blue_alignment_deficit=45.0,
        crop_collision=319.0,
        tool_robot_collision=153.4,
        ground_collision=153.4,
        candidate_collision=30.0,
        not_removed_after_attach=90.0,
        action_l2=1.5,
    ),
    "train_overrides": {
        "object_pos_jitter": [
                0.006,
                0.006,
                0.003
        ],
        "object_radius_jitter": 0.0015,
        "max_grasp_offset": 0.028000000000000004,
        "max_gripper_z_offset_deg": 81.0
},
    "ppo_overrides": {
        "learning_rate": 0.0003,
        "ent_coef": 0.0037
},
}
