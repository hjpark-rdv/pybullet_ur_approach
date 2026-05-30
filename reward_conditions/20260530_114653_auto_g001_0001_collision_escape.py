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
    "condition_overrides": {
        "route_over_height_radius_factor": 3.54,
        "route_over_height_min_m": 0.1,
        "route_side_clearance_radius_factor": 4.0,
        "route_side_clearance_min_m": 0.13999999999999999,
        "candidate_collision_penalty": 1350.0,
        "candidate_contact_weight": 4.0,
        "candidate_x_axis_weight": 8.0,
        "candidate_below_center_weight": 23.0,
        "success_x_axis_radius_factor": 0.15,
        "success_contact_tolerance_scale": 1.0,
        "success_blue_alignment_deg": 12.0,
        "gripper_z_candidate_step_deg": 22.5,
        "gripper_z_candidate_count_each_side": 8.0,
        "orientation_candidate_step_deg": 22.5,
        "orientation_candidate_count_each_side": 8.0
},
}
