"""Geometry-only reward profile that does not use the saved MoveIt grasp as a hint."""

from rl_grasp_env import HarvestRewardWeights


PROFILE = {
    "key": "condition_geometry",
    "description": "MoveIt base 자세 없이 토마토 geometry와 조건식만으로 grasp 후보를 만드는 비교 후보.",
    "reward_weights": HarvestRewardWeights(
        harvested=180.0,
        approach_success=20.0,
        tomato_removed=45.0,
        returned_home=35.0,
        contact_error_m=145.0,
        tool_tip_x_axis_offset_m=115.0,
        tool_tip_below_center_m=165.0,
        blue_alignment_deficit=65.0,
        crop_collision=230.0,
        tool_robot_collision=140.0,
        ground_collision=140.0,
        candidate_collision=30.0,
        not_removed_after_attach=95.0,
        action_l2=1.0,
    ),
    "train_overrides": {
        "grasp_base_mode": "condition",
        "target_tolerance": 0.024,
        "object_pos_jitter": [0.006, 0.006, 0.003],
        "object_radius_jitter": 0.0015,
        "max_grasp_offset": 0.018,
        "max_gripper_z_offset_deg": 90.0,
    },
    "ppo_overrides": {
        "learning_rate": 0.0003,
        "ent_coef": 0.003,
    },
    "condition_overrides": {
        "route_over_height_radius_factor": 3.4,
        "route_side_clearance_radius_factor": 3.8,
        "route_side_clearance_min_m": 0.145,
        "candidate_collision_penalty": 1200.0,
        "candidate_x_axis_weight": 10.0,
        "candidate_contact_weight": 5.0,
        "success_x_axis_radius_factor": 0.17,
        "success_contact_tolerance_scale": 1.05,
        "gripper_z_candidate_step_deg": 15.0,
        "gripper_z_candidate_count_each_side": 10.0,
    },
}
