import math
import time
import sys
from pathlib import Path
import tkinter as tk
from tkinter import messagebox
from tkinter import ttk

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.parameter import Parameter
from rclpy.time import Time
from tf2_ros import TransformException
from moveit_msgs.msg import RobotState

from tomato_moveit_teach.moveit_harvest_sequence import MoveItHarvestSequence, matrix_from_quaternion
from tomato_moveit_teach.trajectory_dataset import (
    make_label_sample,
    replace_jsonl_by_field_value,
    upsert_jsonl_by_keys,
)


class TrajectoryLabelerGui(MoveItHarvestSequence):
    def __init__(self) -> None:
        super().__init__()
        self.declare_parameter("trajectory_label_dataset_path", "/root/pybullet_ur_approach/trajectory_dataset/labels.jsonl")
        self.visible_entries: list[dict[str, object]] = []
        self.latest_record: dict[str, object] | None = None
        self.latest_payload: dict[str, object] | None = None
        self.latest_valid_records: list[dict[str, object]] = []
        self.liked_candidate_indices: set[int] = set()
        self.bad_candidate_indices: set[int] = set()
        self._populating_candidate_tree = False
        self._gui_closed = False
        self.current_planning_request_id = ""
        self._candidate_id_counter = 0
        self.current_rank = 1
        self.capture_dataset_path: str | None = None
        self.rviz_goal_state_pub = self.create_publisher(
            RobotState,
            "/rviz/moveit/update_custom_goal_state",
            10,
        )

    def run_gui(self) -> None:
        root = tk.Tk()
        self.root = root
        root.title("Tomato Trajectory Labeler")
        root.geometry("1520x820")

        top = ttk.Frame(root, padding=8)
        top.pack(fill=tk.BOTH, expand=True)

        status_bar = ttk.Frame(top)
        status_bar.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(status_bar, text="State").pack(side=tk.LEFT, padx=(0, 6))
        self.state_var = tk.StringVar(value="READY")
        self.state_label = ttk.Label(status_bar, textvariable=self.state_var, width=18, anchor=tk.CENTER)
        self.state_label.pack(side=tk.LEFT)
        self.status_var = tk.StringVar(value="Start RViz/MoveIt first, then capture visible tomatoes.")
        ttk.Label(status_bar, textvariable=self.status_var, anchor=tk.W).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=8)

        controls = ttk.Frame(top)
        controls.pack(fill=tk.X)

        self.action_buttons: list[ttk.Button] = []
        self.capture_button = ttk.Button(controls, text="Capture Visible Tomatoes", command=self._ui_capture_visible)
        self.capture_button.pack(side=tk.LEFT, padx=4)
        self.action_buttons.append(self.capture_button)
        self.plan_button = ttk.Button(controls, text="Plan Selected", command=self._ui_plan_selected)
        self.plan_button.pack(side=tk.LEFT, padx=4)
        self.action_buttons.append(self.plan_button)
        self.rviz_goal_button = ttk.Button(
            controls,
            text="Set RViz Goal From Tomato",
            command=self._ui_set_rviz_goal_from_selected_tomato,
        )
        self.rviz_goal_button.pack(side=tk.LEFT, padx=4)
        self.action_buttons.append(self.rviz_goal_button)
        self.next_button = ttk.Button(controls, text="Next Candidate Rank", command=self._ui_next_candidate)
        self.next_button.pack(side=tk.LEFT, padx=4)
        self.action_buttons.append(self.next_button)

        ttk.Label(controls, text="Rank").pack(side=tk.LEFT, padx=(20, 4))
        self.rank_var = tk.StringVar(value="1")
        ttk.Entry(controls, width=5, textvariable=self.rank_var).pack(side=tk.LEFT)

        planning = ttk.LabelFrame(top, text="Planning Options", padding=6)
        planning.pack(fill=tk.X, pady=(8, 0))
        ttk.Label(planning, text="Preset").pack(side=tk.LEFT, padx=(0, 4))
        self.planning_preset_var = tk.StringVar(value="current")
        preset = ttk.Combobox(
            planning,
            width=9,
            textvariable=self.planning_preset_var,
            values=("current", "quick", "review", "collect"),
            state="readonly",
        )
        preset.pack(side=tk.LEFT, padx=2)
        preset.bind("<<ComboboxSelected>>", lambda _event: self._ui_apply_planning_preset())

        self.plan_retries_var = tk.StringVar(value=str(int(self.get_parameter("plan_retries_per_grasp_candidate").value)))
        self.planning_attempts_var = tk.StringVar(value=str(int(self.get_parameter("planning_attempts").value)))
        self.allowed_time_var = tk.StringVar(value=f"{float(self.get_parameter('allowed_planning_time').value):.2f}")
        self.action_timeout_var = tk.StringVar(value=f"{float(self.get_parameter('move_group_action_timeout_sec').value):.2f}")
        self.early_exit_var = tk.BooleanVar(value=bool(self.get_parameter("use_excellent_trajectory_early_exit").value))
        self.spin_search_var = tk.BooleanVar(value=bool(self.get_parameter("use_gripper_spin_search").value))
        self.select_best_var = tk.BooleanVar(value=bool(self.get_parameter("select_best_trajectory_candidate").value))
        self.selection_metric_var = tk.StringVar(value=str(self.get_parameter("best_trajectory_selection_metric").value))
        self.naturalness_filter_var = tk.BooleanVar(
            value=bool(self.get_parameter("use_trajectory_naturalness_filter").value)
        )
        self.wrist2_vine_guard_var = tk.BooleanVar(value=bool(self.get_parameter("use_wrist2_vine_guard").value))
        self.limit_wrist2_var = tk.BooleanVar(value=bool(self.get_parameter("limit_wrist_2_from_start").value))
        self.max_joint_path_deg_var = tk.StringVar(
            value=f"{float(self.get_parameter('max_trajectory_joint_path_deg').value):.1f}"
        )
        self.max_total_path_deg_var = tk.StringVar(
            value=f"{float(self.get_parameter('max_trajectory_total_path_deg').value):.1f}"
        )
        self.use_joint_waypoint_var = tk.BooleanVar(value=bool(self.get_parameter("use_joint_waypoint_plan").value))
        self.joint_waypoint_pose_var = tk.StringVar(value=str(self.get_parameter("joint_waypoint_pose").value))

        for label, variable, width in (
            ("retries", self.plan_retries_var, 4),
            ("attempts", self.planning_attempts_var, 4),
            ("time", self.allowed_time_var, 5),
            ("timeout", self.action_timeout_var, 5),
        ):
            ttk.Label(planning, text=label).pack(side=tk.LEFT, padx=(10, 2))
            ttk.Entry(planning, width=width, textvariable=variable).pack(side=tk.LEFT)

        ttk.Checkbutton(planning, text="early exit", variable=self.early_exit_var).pack(side=tk.LEFT, padx=(10, 2))
        ttk.Checkbutton(planning, text="spin search", variable=self.spin_search_var).pack(side=tk.LEFT, padx=2)
        ttk.Label(planning, text="off=free spin").pack(side=tk.LEFT, padx=(0, 2))
        ttk.Checkbutton(planning, text="best", variable=self.select_best_var).pack(side=tk.LEFT, padx=2)
        ttk.Label(planning, text="metric").pack(side=tk.LEFT, padx=(10, 2))
        ttk.Combobox(
            planning,
            width=9,
            textvariable=self.selection_metric_var,
            values=("score", "duration", "arm_path", "precision", "learned"),
            state="readonly",
        ).pack(side=tk.LEFT)
        apply_options_button = ttk.Button(planning, text="Apply Planning/Filters", command=self._ui_apply_planning_options)
        apply_options_button.pack(side=tk.LEFT, padx=(10, 2))
        self.action_buttons.append(apply_options_button)

        rail = ttk.Frame(top)
        rail.pack(fill=tk.X, pady=(8, 0))
        ttk.Label(rail, text="Rail / robot_y_offset").pack(side=tk.LEFT, padx=4)
        for label, delta in (("-0.30m", -0.30), ("+0.30m", +0.30), ("-1.00m", -1.00), ("+1.00m", +1.00)):
            button = ttk.Button(rail, text=label, command=lambda value=delta: self._ui_move_rail(value))
            button.pack(side=tk.LEFT, padx=2)
            self.action_buttons.append(button)
        self.rail_var = tk.StringVar(value=f"{self.robot_y_offset:.3f}")
        ttk.Entry(rail, width=8, textvariable=self.rail_var).pack(side=tk.LEFT, padx=(14, 2))
        self.move_to_y_button = ttk.Button(rail, text="Move To Y", command=self._ui_move_rail_absolute)
        self.move_to_y_button.pack(side=tk.LEFT, padx=2)
        self.action_buttons.append(self.move_to_y_button)

        middle = ttk.PanedWindow(top, orient=tk.HORIZONTAL)
        middle.pack(fill=tk.BOTH, expand=True, pady=8)

        left = ttk.Frame(middle, padding=4)
        center = ttk.Frame(middle, padding=4)
        filter_panel = ttk.Frame(middle, padding=4)
        middle.add(left, weight=1)
        middle.add(center, weight=3)
        middle.add(filter_panel, weight=1)

        ttk.Label(left, text="Visible / selectable tomatoes").pack(anchor=tk.W)
        self.tomato_list = tk.Listbox(left, height=22)
        self.tomato_list.pack(fill=tk.BOTH, expand=True)

        label_frame = ttk.Frame(left)
        label_frame.pack(fill=tk.X, pady=8)
        self.save_good_button = ttk.Button(
            label_frame,
            text="Save Selected as Good",
            command=lambda: self._ui_save_label("good", 1.0),
        )
        self.save_good_button.pack(side=tk.LEFT, padx=2)
        self.action_buttons.append(self.save_good_button)
        self.save_bad_button = ttk.Button(
            label_frame,
            text="Save Selected as Bad",
            command=lambda: self._ui_save_label("bad", 0.0),
        )
        self.save_bad_button.pack(side=tk.LEFT, padx=2)
        self.action_buttons.append(self.save_bad_button)
        ttk.Label(label_frame, text="Score").pack(side=tk.LEFT, padx=(12, 2))
        self.score_var = tk.StringVar(value="5")
        ttk.Entry(label_frame, width=4, textvariable=self.score_var).pack(side=tk.LEFT)
        self.save_score_button = ttk.Button(label_frame, text="Save Selected Score", command=self._ui_save_score)
        self.save_score_button.pack(side=tk.LEFT, padx=2)
        self.action_buttons.append(self.save_score_button)

        filters = ttk.LabelFrame(filter_panel, text="Trajectory Filter Options", padding=6)
        filters.pack(fill=tk.X, pady=(0, 8))
        filter_header = ttk.Frame(filters)
        filter_header.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(filter_header, text="Edit values, then press apply.").pack(side=tk.LEFT)
        apply_filters_button = ttk.Button(filter_header, text="Apply Filters", command=self._ui_apply_planning_options)
        apply_filters_button.pack(side=tk.RIGHT)
        self.action_buttons.append(apply_filters_button)
        ttk.Checkbutton(filters, text="naturalness filter", variable=self.naturalness_filter_var).pack(anchor=tk.W)
        ttk.Checkbutton(filters, text="wrist2 vine guard", variable=self.wrist2_vine_guard_var).pack(anchor=tk.W)
        ttk.Checkbutton(filters, text="limit wrist2 from start", variable=self.limit_wrist2_var).pack(anchor=tk.W)
        ttk.Checkbutton(filters, text="joint waypoint plan", variable=self.use_joint_waypoint_var).pack(
            anchor=tk.W,
            pady=(6, 0),
        )

        waypoint_row = ttk.Frame(filters)
        waypoint_row.pack(fill=tk.X, pady=(2, 0))
        ttk.Label(waypoint_row, text="waypoint").pack(side=tk.LEFT)
        ttk.Combobox(
            waypoint_row,
            width=8,
            textvariable=self.joint_waypoint_pose_var,
            values=("a", "b", "pregrasp"),
            state="readonly",
        ).pack(side=tk.LEFT, padx=(8, 0))

        joint_path_row = ttk.Frame(filters)
        joint_path_row.pack(fill=tk.X, pady=(6, 0))
        ttk.Label(joint_path_row, text="max joint path deg").pack(side=tk.LEFT)
        ttk.Entry(joint_path_row, width=8, textvariable=self.max_joint_path_deg_var).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Label(filters, text="per joint, default 240, try 160-360").pack(anchor=tk.W, padx=(14, 0))

        total_path_row = ttk.Frame(filters)
        total_path_row.pack(fill=tk.X, pady=(6, 0))
        ttk.Label(total_path_row, text="max total path deg").pack(side=tk.LEFT)
        ttk.Entry(total_path_row, width=8, textvariable=self.max_total_path_deg_var).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Label(filters, text="all joints, default 620, try 350-900").pack(anchor=tk.W, padx=(14, 0))

        candidate_frame = ttk.LabelFrame(center, text="Successful Plans - check Good/Bad candidates here", padding=4)
        candidate_frame.pack(fill=tk.BOTH, expand=True)
        candidate_columns = ("good", "bad", "rank", "score", "duration", "spin", "sign", "points", "retry")
        self.candidate_tree = ttk.Treeview(
            candidate_frame,
            columns=candidate_columns,
            show="headings",
            height=12,
            selectmode="browse",
        )
        for column, label, width in (
            ("good", "Good?", 56),
            ("bad", "Bad?", 56),
            ("rank", "Rank", 48),
            ("score", "Score", 70),
            ("duration", "Duration", 76),
            ("spin", "Spin", 72),
            ("sign", "XSign", 56),
            ("points", "Pts", 48),
            ("retry", "Retry", 64),
        ):
            self.candidate_tree.heading(column, text=label)
            self.candidate_tree.column(column, width=width, anchor=tk.CENTER, stretch=False)
        self.candidate_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        candidate_scroll = ttk.Scrollbar(candidate_frame, orient=tk.VERTICAL, command=self.candidate_tree.yview)
        candidate_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.candidate_tree.configure(yscrollcommand=candidate_scroll.set)
        self.candidate_tree.bind("<<TreeviewSelect>>", self._ui_candidate_selected)
        self.candidate_tree.bind("<Button-1>", self._ui_candidate_tree_click)

        candidate_buttons = ttk.Frame(center)
        candidate_buttons.pack(fill=tk.X, pady=(6, 8))
        show_button = ttk.Button(candidate_buttons, text="Show Selected Plan", command=self._ui_show_selected_candidate)
        show_button.pack(side=tk.LEFT, padx=2)
        self.action_buttons.append(show_button)
        toggle_button = ttk.Button(
            candidate_buttons,
            text="Toggle Good Check",
            command=self._ui_toggle_selected_candidate_good,
        )
        toggle_button.pack(side=tk.LEFT, padx=2)
        self.action_buttons.append(toggle_button)
        bad_toggle_button = ttk.Button(
            candidate_buttons,
            text="Toggle Bad Check",
            command=self._ui_toggle_selected_candidate_bad,
        )
        bad_toggle_button.pack(side=tk.LEFT, padx=2)
        self.action_buttons.append(bad_toggle_button)
        save_checked_button = ttk.Button(
            candidate_buttons,
            text="Save Checked Labels",
            command=self._ui_save_checked_labels,
        )
        save_checked_button.pack(side=tk.LEFT, padx=2)
        self.action_buttons.append(save_checked_button)

        ttk.Label(center, text="Status / sample details").pack(anchor=tk.W)
        self.status_text = tk.Text(center, height=8)
        self.status_text.pack(fill=tk.X, expand=False)

        root.protocol("WM_DELETE_WINDOW", self._ui_close)
        self._set_status("Ready. Start RViz/MoveIt first, then capture visible tomatoes.")
        root.mainloop()

    def _ui_close(self) -> None:
        self._gui_closed = True
        if hasattr(self, "root"):
            self.root.destroy()

    def _set_status(self, text: str, state: str | None = None) -> None:
        timestamp = time.strftime("%H:%M:%S")
        if hasattr(self, "status_var"):
            self.status_var.set(text)
        if state and hasattr(self, "state_var"):
            self.state_var.set(state)
        self.status_text.insert(tk.END, f"[{timestamp}] {text}\n")
        self.status_text.see(tk.END)
        if hasattr(self, "root"):
            self.root.update_idletasks()
        self.get_logger().info(text)

    def _set_busy(self, busy: bool, text: str | None = None, state: str | None = None) -> None:
        if hasattr(self, "action_buttons"):
            button_state = tk.DISABLED if busy else tk.NORMAL
            for button in self.action_buttons:
                button.configure(state=button_state)
        if hasattr(self, "root"):
            self.root.configure(cursor="watch" if busy else "")
        if text:
            self._set_status(text, state=state)
        if hasattr(self, "root"):
            self.root.update()

    def _new_capture_dataset_path(self) -> str:
        base_path = Path(str(self.get_parameter("trajectory_label_dataset_path").value)).expanduser()
        stamp = time.strftime("%Y%m%d_%H%M%S")
        millis = int((time.time() % 1.0) * 1000)
        suffix = base_path.suffix or ".jsonl"
        output_dir = base_path.parent / "capture_labels"
        output_path = output_dir / f"{base_path.stem}_{stamp}_{millis:03d}{suffix}"
        return str(output_path)

    def _active_dataset_path(self) -> str:
        if self.capture_dataset_path:
            return self.capture_dataset_path
        self.capture_dataset_path = self._new_capture_dataset_path()
        self._set_status(f"No capture label file existed; reserved {self.capture_dataset_path}.", "LABEL FILE")
        return self.capture_dataset_path

    def _ui_capture_visible(self) -> None:
        try:
            self._set_busy(True, "Capturing camera-visible tomatoes ...", "CAPTURING")
            dependency_error = self._capture_dependency_error()
            if dependency_error:
                raise RuntimeError(dependency_error)
            if bool(self.get_parameter("sync_scene_on_start").value):
                self._sync_scene_for_current_run()
            entries = self._selected_tomato_entries()
            entries = self._filter_camera_visible_tomato_entries(entries)
            self.capture_dataset_path = self._new_capture_dataset_path()
            self.visible_entries = entries
            self.latest_record = None
            self.latest_payload = None
            self.latest_valid_records = []
            self.liked_candidate_indices.clear()
            self.bad_candidate_indices.clear()
            self._populate_candidate_tree()
            self.tomato_list.delete(0, tk.END)
            for entry in entries:
                object_id = self._entry_collision_id(entry)
                pos = entry["position"]
                self.tomato_list.insert(
                    tk.END,
                    f"{object_id} idx={entry['index']} side={entry['side']} "
                    f"row={entry.get('vine_row_index', 0)} "
                    f"xyz=({pos[0]:.3f},{pos[1]:.3f},{pos[2]:.3f})",
                )
            self._set_status(
                f"Capture done: {len(entries)} camera-visible tomato(s). "
                f"Reserved label path={self.capture_dataset_path}",
                "CAPTURE DONE",
            )
        except Exception as exc:
            messagebox.showerror("Capture failed", str(exc))
            self._set_status(f"Capture failed: {exc}", "CAPTURE FAILED")
        finally:
            self._set_busy(False)

    def _running_full_node_names(self) -> set[str]:
        names: set[str] = set()
        try:
            for name, namespace in self.get_node_names_and_namespaces():
                namespace = str(namespace or "/")
                if namespace == "/":
                    names.add(f"/{name}")
                else:
                    names.add(f"{namespace.rstrip('/')}/{name}")
                names.add(str(name))
        except Exception:
            return names
        return names

    def _wait_for_node_name(self, node_name: str, timeout_sec: float = 1.0) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout_sec))
        while rclpy.ok():
            if node_name in self._running_full_node_names():
                return True
            if time.monotonic() >= deadline:
                return False
            rclpy.spin_once(self, timeout_sec=0.05)
        return False

    def _camera_tf_ready(self, timeout_sec: float = 1.0) -> tuple[bool, str]:
        camera_frame = str(self.get_parameter("harvest_camera_frame").value)
        deadline = time.monotonic() + max(0.0, float(timeout_sec))
        last_error = ""
        while rclpy.ok():
            try:
                self.tf_buffer.lookup_transform(
                    camera_frame,
                    self.base_frame,
                    Time(seconds=0, nanoseconds=0),
                    timeout=Duration(seconds=0.05),
                )
                return True, ""
            except TransformException as exc:
                last_error = str(exc)
                if time.monotonic() >= deadline:
                    break
                rclpy.spin_once(self, timeout_sec=0.05)
        return False, f"{self.base_frame} -> {camera_frame}: {last_error}"

    def _capture_dependency_error(self) -> str:
        errors: list[str] = []
        camera_timeout = max(2.0, float(self.get_parameter("harvest_camera_visibility_timeout_sec").value))
        if not self._wait_for_node_name("/tomato_scene_node", timeout_sec=min(camera_timeout, 5.0)):
            errors.append("/tomato_scene_node is not running.")
        if bool(self.get_parameter("harvest_camera_visible_only").value):
            ready, reason = self._camera_tf_ready(timeout_sec=camera_timeout)
            if not ready:
                errors.append(f"camera TF is unavailable ({reason}).")
        if not errors:
            return ""
        return (
            "Capture requires the tomato RViz/MoveIt launch to be running first.\n"
            + "\n".join(f"- {error}" for error in errors)
            + "\n\nStart it in another terminal with:\n"
            "  cd /root/pybullet_ur_approach\n"
            "  ./run_tomato_rviz.sh"
        )

    def _selected_entry(self) -> dict[str, object] | None:
        selection = self.tomato_list.curselection()
        if not selection:
            return None
        index = int(selection[0])
        if index < 0 or index >= len(self.visible_entries):
            return None
        return self.visible_entries[index]

    def _set_force_rank(self, rank: int) -> None:
        rank = max(1, int(rank))
        self.current_rank = rank
        self.rank_var.set(str(rank))
        self.set_parameters([Parameter("force_valid_candidate_rank", value=rank)])

    def _candidate_iid(self, index: int) -> str:
        return f"candidate_{index}"

    def _new_planning_request_id(self) -> str:
        self._candidate_id_counter = 0
        self.current_planning_request_id = f"req_{int(time.time() * 1000)}"
        return self.current_planning_request_id

    def _ensure_planning_request_id(self) -> str:
        if not self.current_planning_request_id:
            return self._new_planning_request_id()
        return self.current_planning_request_id

    def _assign_candidate_ids(self, records: list[dict[str, object]]) -> None:
        request_id = self._ensure_planning_request_id()
        for record in records:
            record["planning_request_id"] = request_id
            if not record.get("candidate_id"):
                self._candidate_id_counter += 1
                record["candidate_id"] = f"cand_{self._candidate_id_counter:06d}"

    def _candidate_index_from_iid(self, iid: str) -> int | None:
        if not iid.startswith("candidate_"):
            return None
        try:
            index = int(iid.split("_", 1)[1])
        except ValueError:
            return None
        if index < 0 or index >= len(self.latest_valid_records):
            return None
        return index

    def _format_candidate_row(self, index: int, record: dict[str, object]) -> tuple[str, str, str, str, str, str, str, str, str]:
        metrics = record.get("trajectory_metrics", {})
        if not isinstance(metrics, dict):
            metrics = {}
        score = metrics.get("score", "?")
        duration = metrics.get("trajectory_duration_sec", "?")
        points = metrics.get("point_count", "?")
        spin = record.get("gripper_spin_deg", "?")
        sign = record.get("gripper_x_sign", "?")
        retry = f"{record.get('plan_retry', '?')}/{record.get('plan_retry_count', '?')}"
        return (
            "[x]" if index in self.liked_candidate_indices else "[ ]",
            "[x]" if index in self.bad_candidate_indices else "[ ]",
            str(index + 1),
            f"{float(score):.3f}" if isinstance(score, (int, float)) else str(score),
            f"{float(duration):.3f}s" if isinstance(duration, (int, float)) else str(duration),
            f"{float(spin):.1f}deg" if isinstance(spin, (int, float)) else str(spin),
            f"{float(sign):+.0f}" if isinstance(sign, (int, float)) else str(sign),
            str(points),
            retry,
        )

    def _populate_candidate_tree(self, selected_record: dict[str, object] | None = None) -> None:
        if not hasattr(self, "candidate_tree"):
            return
        self._populating_candidate_tree = True
        try:
            self.candidate_tree.delete(*self.candidate_tree.get_children())
            selected_iid = ""
            for index, record in enumerate(self.latest_valid_records):
                iid = self._candidate_iid(index)
                self.candidate_tree.insert("", tk.END, iid=iid, values=self._format_candidate_row(index, record))
                if selected_record is record:
                    selected_iid = iid
            if selected_iid:
                self.candidate_tree.selection_set(selected_iid)
                self.candidate_tree.focus(selected_iid)
                self.candidate_tree.see(selected_iid)
        finally:
            self._populating_candidate_tree = False

    def _refresh_candidate_row(self, index: int) -> None:
        iid = self._candidate_iid(index)
        if self.candidate_tree.exists(iid):
            self.candidate_tree.item(iid, values=self._format_candidate_row(index, self.latest_valid_records[index]))

    def _live_candidate_status_text(self, index: int, record: dict[str, object]) -> str:
        metrics = record.get("trajectory_metrics", {})
        if not isinstance(metrics, dict):
            metrics = {}
        score = metrics.get("score", "?")
        duration = metrics.get("trajectory_duration_sec", "?")
        spin = record.get("gripper_spin_deg", "?")
        sign = record.get("gripper_x_sign", "?")
        score_text = f"{float(score):.3f}" if isinstance(score, (int, float)) else str(score)
        duration_text = f"{float(duration):.3f}s" if isinstance(duration, (int, float)) else str(duration)
        spin_text = f"{float(spin):.1f}deg" if isinstance(spin, (int, float)) else str(spin)
        sign_text = f"{float(sign):+.0f}" if isinstance(sign, (int, float)) else str(sign)
        return (
            f"Found valid plan rank~{index + 1}: "
            f"score={score_text} duration={duration_text} spin={spin_text} xsign={sign_text}"
        )

    def _append_live_candidate_record(self, record: dict[str, object], valid_records: list[dict[str, object]]) -> None:
        if not hasattr(self, "candidate_tree"):
            return
        valid_records = list(valid_records)
        self._assign_candidate_ids(valid_records)
        if any(existing is record for existing in self.latest_valid_records):
            return
        can_append = (
            len(valid_records) == len(self.latest_valid_records) + 1
            and valid_records[-1] is record
            and all(existing is valid_records[index] for index, existing in enumerate(self.latest_valid_records))
        )
        if can_append:
            index = len(self.latest_valid_records)
            self.latest_valid_records.append(record)
            iid = self._candidate_iid(index)
            self.candidate_tree.insert("", tk.END, iid=iid, values=self._format_candidate_row(index, record))
            self.candidate_tree.see(iid)
        else:
            self.latest_valid_records = valid_records
            index = next((candidate_index for candidate_index, candidate in enumerate(valid_records) if candidate is record), 0)
            self._populate_candidate_tree(record)
        self.latest_payload = None
        text = self._live_candidate_status_text(index, record)
        if hasattr(self, "status_var"):
            self.status_var.set(text)
        if hasattr(self, "state_var"):
            self.state_var.set("PLANNING")
        if hasattr(self, "status_text"):
            timestamp = time.strftime("%H:%M:%S")
            self.status_text.insert(tk.END, f"[{timestamp}] {text}\n")
            self.status_text.see(tk.END)
        if hasattr(self, "root"):
            self.root.update_idletasks()

    def _on_preplan_valid_candidate_record(
        self,
        record: dict[str, object],
        valid_records: list[dict[str, object]],
    ) -> None:
        self._append_live_candidate_record(record, valid_records)

    def _selected_candidate_index(self) -> int | None:
        selection = self.candidate_tree.selection()
        if not selection:
            return None
        return self._candidate_index_from_iid(str(selection[0]))

    def _show_candidate_record(self, index: int) -> None:
        record = self.latest_valid_records[index]
        self.latest_record = record
        self.current_rank = index + 1
        self.rank_var.set(str(self.current_rank))
        self.latest_payload = None
        plan_result = record.get("plan_result", {})
        published = False
        if isinstance(plan_result, dict):
            published = self._publish_display_trajectory(
                plan_result.get("trajectory"),
                plan_result.get("trajectory_start"),
            )
        metrics = record.get("trajectory_metrics", {})
        score = metrics.get("score", "?") if isinstance(metrics, dict) else "?"
        duration = metrics.get("trajectory_duration_sec", "?") if isinstance(metrics, dict) else "?"
        rviz_status = "RViz path updated" if published else "RViz path was not updated"
        self._set_status(
            f"Showing candidate rank={self.current_rank} score={score} duration={duration}. {rviz_status}.",
            "PLAN SHOWN",
        )

    @staticmethod
    def _record_plan_trajectory(record: dict[str, object]):
        plan_result = record.get("plan_result", {})
        if not isinstance(plan_result, dict):
            return None, None
        return plan_result.get("trajectory"), plan_result.get("trajectory_start")

    def _robot_state_from_record_goal(self, record: dict[str, object]) -> RobotState:
        trajectory, trajectory_start = self._record_plan_trajectory(record)
        if trajectory is None or not trajectory.joint_trajectory.points:
            raise RuntimeError("Selected record does not contain a planned joint trajectory.")
        joint_names = list(trajectory.joint_trajectory.joint_names)
        final_point = trajectory.joint_trajectory.points[-1]
        if len(joint_names) != len(final_point.positions):
            raise RuntimeError(
                "Planned trajectory final point does not match its joint name list "
                f"({len(final_point.positions)} positions for {len(joint_names)} joints)."
            )

        ordered_names: list[str] = []
        positions_by_name: dict[str, float] = {}

        def set_joint(name: str, position: float) -> None:
            name = str(name)
            if name not in positions_by_name:
                ordered_names.append(name)
            positions_by_name[name] = float(position)

        if trajectory_start is not None:
            start_joint_state = getattr(trajectory_start, "joint_state", None)
            if start_joint_state is not None:
                for name, position in zip(start_joint_state.name, start_joint_state.position):
                    set_joint(str(name), float(position))

        for name, position in self.latest_joint_positions.items():
            if name not in positions_by_name:
                set_joint(name, position)

        for name, position in zip(joint_names, final_point.positions):
            set_joint(str(name), float(position))

        if not ordered_names:
            raise RuntimeError("Could not build a RobotState from the planned trajectory.")

        robot_state = RobotState()
        robot_state.is_diff = False
        robot_state.joint_state.header.stamp = self.get_clock().now().to_msg()
        robot_state.joint_state.header.frame_id = self.base_frame
        robot_state.joint_state.name = ordered_names
        robot_state.joint_state.position = [positions_by_name[name] for name in ordered_names]
        if trajectory_start is not None and getattr(trajectory_start, "multi_dof_joint_state", None) is not None:
            robot_state.multi_dof_joint_state = trajectory_start.multi_dof_joint_state
        return robot_state

    def _publish_rviz_goal_state_from_record(self, record: dict[str, object]) -> bool:
        robot_state = self._robot_state_from_record_goal(record)
        subscriber_count = self.rviz_goal_state_pub.get_subscription_count()
        for _ in range(3):
            self.rviz_goal_state_pub.publish(robot_state)
            rclpy.spin_once(self, timeout_sec=0.03)
        if subscriber_count <= 0:
            self.get_logger().warn(
                "Published RViz custom goal state, but no subscriber was detected on "
                "/rviz/moveit/update_custom_goal_state. Start RViz with external program control enabled."
            )
            return False
        return True

    def _ui_set_rviz_goal_from_selected_tomato(self) -> None:
        entry = self._selected_entry()
        if entry is None:
            messagebox.showwarning("No tomato selected", "Capture and select a tomato first.")
            return
        try:
            self._set_force_rank(int(self.rank_var.get()))
            if not self._ui_apply_planning_options():
                return
            object_id = self._entry_collision_id(entry)
            request_id = self._new_planning_request_id()
            self.latest_record = None
            self.latest_payload = None
            self.latest_valid_records = []
            self.liked_candidate_indices.clear()
            self.bad_candidate_indices.clear()
            self._populate_candidate_tree()
            self._set_busy(
                True,
                f"Planning target pose for {object_id} request={request_id}; RViz goal state will be updated on success.",
                "GOAL PLANNING",
            )
            record = self._preplan_grasp_record_for_entry(
                entry,
                object_id,
                use_rule_grasp=True,
                relative_transform=None,
            )
            valid_records = list(getattr(self, "_preplan_last_valid_records", []))
            self._assign_candidate_ids(valid_records)
            if record is None:
                self.latest_valid_records = valid_records
                self._populate_candidate_tree()
                self._set_status(
                    f"Could not compute a valid target plan for {object_id}; RViz goal state was not changed.",
                    "GOAL PLAN FAILED",
                )
                return
            if record not in valid_records:
                valid_records.append(record)
                self._assign_candidate_ids(valid_records)
            selected_index = next((index for index, candidate in enumerate(valid_records) if candidate is record), 0)
            self.latest_record = record
            self.latest_valid_records = valid_records
            self.current_rank = selected_index + 1
            self.rank_var.set(str(self.current_rank))
            self.latest_payload = self._diagnostics_payload_for_labeler(record, valid_records, "gui_rviz_goal_state")
            self._populate_candidate_tree(record)
            published = self._publish_rviz_goal_state_from_record(record)
            target_pose = record.get("target_pose")
            pose_text = ""
            if target_pose is not None:
                pose_text = (
                    f" target_xyz=({target_pose.position.x:.3f}, "
                    f"{target_pose.position.y:.3f}, {target_pose.position.z:.3f})"
                )
            subscriber_note = "RViz query goal updated" if published else "published, but RViz subscriber was not detected"
            self._set_status(
                f"{subscriber_note}: {object_id} rank={self.current_rank}.{pose_text}",
                "RVIZ GOAL SET" if published else "RVIZ GOAL WARN",
            )
        except Exception as exc:
            messagebox.showerror("Set RViz goal failed", str(exc))
            self._set_status(f"Set RViz goal failed: {exc}", "RVIZ GOAL FAILED")
        finally:
            self._set_busy(False)

    def _ui_candidate_selected(self, _event=None) -> None:
        if self._gui_closed or self._populating_candidate_tree:
            return
        index = self._selected_candidate_index()
        if index is not None:
            self._show_candidate_record(index)

    def _ui_candidate_tree_click(self, event) -> None:
        region = self.candidate_tree.identify("region", event.x, event.y)
        if region != "cell":
            return
        column = self.candidate_tree.identify_column(event.x)
        row = self.candidate_tree.identify_row(event.y)
        if column not in ("#1", "#2") or not row:
            return
        index = self._candidate_index_from_iid(row)
        if index is None:
            return
        if column == "#1":
            self._toggle_candidate_good(index)
        else:
            self._toggle_candidate_bad(index)
        return "break"

    def _toggle_candidate_good(self, index: int) -> None:
        if index in self.liked_candidate_indices:
            self.liked_candidate_indices.remove(index)
        else:
            self.liked_candidate_indices.add(index)
            self.bad_candidate_indices.discard(index)
        self._refresh_candidate_row(index)
        self._set_status(
            f"Candidate rank={index + 1} good-check="
            f"{'on' if index in self.liked_candidate_indices else 'off'}.",
            "GOOD CHECK UPDATED",
        )

    def _toggle_candidate_bad(self, index: int) -> None:
        if index in self.bad_candidate_indices:
            self.bad_candidate_indices.remove(index)
        else:
            self.bad_candidate_indices.add(index)
            self.liked_candidate_indices.discard(index)
        self._refresh_candidate_row(index)
        self._set_status(
            f"Candidate rank={index + 1} bad-check="
            f"{'on' if index in self.bad_candidate_indices else 'off'}.",
            "BAD CHECK UPDATED",
        )

    def _ui_show_selected_candidate(self) -> None:
        if self._gui_closed:
            return
        index = self._selected_candidate_index()
        if index is None:
            messagebox.showwarning("No plan selected", "Select a successful plan first.")
            return
        self._show_candidate_record(index)

    def _ui_toggle_selected_candidate_good(self) -> None:
        index = self._selected_candidate_index()
        if index is None:
            messagebox.showwarning("No plan selected", "Select a successful plan first.")
            return
        self._toggle_candidate_good(index)

    def _ui_toggle_selected_candidate_bad(self) -> None:
        index = self._selected_candidate_index()
        if index is None:
            messagebox.showwarning("No plan selected", "Select a successful plan first.")
            return
        self._toggle_candidate_bad(index)

    def _planning_option_values(self) -> dict[str, object]:
        use_gripper_spin_search = bool(self.spin_search_var.get())
        return {
            "plan_retries_per_grasp_candidate": max(1, int(self.plan_retries_var.get())),
            "planning_attempts": max(1, int(self.planning_attempts_var.get())),
            "allowed_planning_time": max(0.05, float(self.allowed_time_var.get())),
            "move_group_action_timeout_sec": max(0.1, float(self.action_timeout_var.get())),
            "use_excellent_trajectory_early_exit": bool(self.early_exit_var.get()),
            "use_gripper_spin_search": use_gripper_spin_search,
            "planner_selects_gripper_spin": not use_gripper_spin_search,
            "select_best_trajectory_candidate": bool(self.select_best_var.get()),
            "best_trajectory_selection_metric": str(self.selection_metric_var.get()),
            "use_trajectory_naturalness_filter": bool(self.naturalness_filter_var.get()),
            "use_wrist2_vine_guard": bool(self.wrist2_vine_guard_var.get()),
            "limit_wrist_2_from_start": bool(self.limit_wrist2_var.get()),
            "max_trajectory_joint_path_deg": max(0.0, float(self.max_joint_path_deg_var.get())),
            "max_trajectory_total_path_deg": max(0.0, float(self.max_total_path_deg_var.get())),
            "use_joint_waypoint_plan": bool(self.use_joint_waypoint_var.get()),
            "joint_waypoint_pose": str(self.joint_waypoint_pose_var.get()),
        }

    def _set_planning_option_vars(self, values: dict[str, object]) -> None:
        self.plan_retries_var.set(str(int(values["plan_retries_per_grasp_candidate"])))
        self.planning_attempts_var.set(str(int(values["planning_attempts"])))
        self.allowed_time_var.set(f"{float(values['allowed_planning_time']):.2f}")
        self.action_timeout_var.set(f"{float(values['move_group_action_timeout_sec']):.2f}")
        self.early_exit_var.set(bool(values["use_excellent_trajectory_early_exit"]))
        self.spin_search_var.set(bool(values["use_gripper_spin_search"]))
        self.select_best_var.set(bool(values["select_best_trajectory_candidate"]))
        self.selection_metric_var.set(str(values["best_trajectory_selection_metric"]))
        self.naturalness_filter_var.set(
            bool(values.get("use_trajectory_naturalness_filter", self.naturalness_filter_var.get()))
        )
        self.wrist2_vine_guard_var.set(bool(values.get("use_wrist2_vine_guard", self.wrist2_vine_guard_var.get())))
        self.limit_wrist2_var.set(bool(values.get("limit_wrist_2_from_start", self.limit_wrist2_var.get())))
        self.max_joint_path_deg_var.set(
            f"{float(values.get('max_trajectory_joint_path_deg', self.max_joint_path_deg_var.get())):.1f}"
        )
        self.max_total_path_deg_var.set(
            f"{float(values.get('max_trajectory_total_path_deg', self.max_total_path_deg_var.get())):.1f}"
        )
        self.use_joint_waypoint_var.set(bool(values.get("use_joint_waypoint_plan", self.use_joint_waypoint_var.get())))
        waypoint_pose = str(values.get("joint_waypoint_pose", self.joint_waypoint_pose_var.get()))
        if waypoint_pose in {"c_pre", "c-pre", "pre_c", "cartesian_c_pre"}:
            waypoint_pose = "b"
        self.joint_waypoint_pose_var.set(waypoint_pose)

    def _ui_apply_planning_preset(self) -> None:
        preset = self.planning_preset_var.get()
        if preset == "current":
            self._ui_apply_planning_options()
            return
        presets: dict[str, dict[str, object]] = {
            "quick": {
                "plan_retries_per_grasp_candidate": 1,
                "planning_attempts": 1,
                "allowed_planning_time": 0.5,
                "move_group_action_timeout_sec": 5.0,
                "use_excellent_trajectory_early_exit": True,
                "use_gripper_spin_search": False,
                "select_best_trajectory_candidate": True,
                "best_trajectory_selection_metric": "duration",
                "use_trajectory_naturalness_filter": True,
                "use_wrist2_vine_guard": True,
                "limit_wrist_2_from_start": True,
                "max_trajectory_joint_path_deg": 240.0,
                "max_trajectory_total_path_deg": 620.0,
                "use_joint_waypoint_plan": False,
                "joint_waypoint_pose": "a",
            },
            "review": {
                "plan_retries_per_grasp_candidate": 4,
                "planning_attempts": 1,
                "allowed_planning_time": 0.8,
                "move_group_action_timeout_sec": 8.0,
                "use_excellent_trajectory_early_exit": False,
                "use_gripper_spin_search": False,
                "select_best_trajectory_candidate": True,
                "best_trajectory_selection_metric": "duration",
                "use_trajectory_naturalness_filter": True,
                "use_wrist2_vine_guard": True,
                "limit_wrist_2_from_start": True,
                "max_trajectory_joint_path_deg": 240.0,
                "max_trajectory_total_path_deg": 620.0,
                "use_joint_waypoint_plan": False,
                "joint_waypoint_pose": "a",
            },
            "collect": {
                "plan_retries_per_grasp_candidate": 10,
                "planning_attempts": 1,
                "allowed_planning_time": 1.2,
                "move_group_action_timeout_sec": 12.0,
                "use_excellent_trajectory_early_exit": False,
                "use_gripper_spin_search": True,
                "select_best_trajectory_candidate": True,
                "best_trajectory_selection_metric": "score",
                "use_trajectory_naturalness_filter": True,
                "use_wrist2_vine_guard": True,
                "limit_wrist_2_from_start": True,
                "max_trajectory_joint_path_deg": 240.0,
                "max_trajectory_total_path_deg": 620.0,
                "use_joint_waypoint_plan": False,
                "joint_waypoint_pose": "a",
            },
        }
        self._set_planning_option_vars(presets[preset])
        self._ui_apply_planning_options()

    def _ui_apply_planning_options(self) -> bool:
        try:
            values = self._planning_option_values()
            self.set_parameters(
                [
                    Parameter("plan_retries_per_grasp_candidate", value=int(values["plan_retries_per_grasp_candidate"])),
                    Parameter("planning_attempts", value=int(values["planning_attempts"])),
                    Parameter("allowed_planning_time", value=float(values["allowed_planning_time"])),
                    Parameter("move_group_action_timeout_sec", value=float(values["move_group_action_timeout_sec"])),
                    Parameter(
                        "use_excellent_trajectory_early_exit",
                        value=bool(values["use_excellent_trajectory_early_exit"]),
                    ),
                    Parameter("use_gripper_spin_search", value=bool(values["use_gripper_spin_search"])),
                    Parameter("planner_selects_gripper_spin", value=bool(values["planner_selects_gripper_spin"])),
                    Parameter("select_best_trajectory_candidate", value=bool(values["select_best_trajectory_candidate"])),
                    Parameter("best_trajectory_selection_metric", value=str(values["best_trajectory_selection_metric"])),
                    Parameter(
                        "use_trajectory_naturalness_filter",
                        value=bool(values["use_trajectory_naturalness_filter"]),
                    ),
                    Parameter("use_wrist2_vine_guard", value=bool(values["use_wrist2_vine_guard"])),
                    Parameter("limit_wrist_2_from_start", value=bool(values["limit_wrist_2_from_start"])),
                    Parameter(
                        "max_trajectory_joint_path_deg",
                        value=float(values["max_trajectory_joint_path_deg"]),
                    ),
                    Parameter(
                        "max_trajectory_total_path_deg",
                        value=float(values["max_trajectory_total_path_deg"]),
                    ),
                    Parameter("use_joint_waypoint_plan", value=bool(values["use_joint_waypoint_plan"])),
                    Parameter("joint_waypoint_pose", value=str(values["joint_waypoint_pose"])),
                ]
            )
            self._set_status(
                "Planning options applied: "
                f"preset={self.planning_preset_var.get()} "
                f"retries={values['plan_retries_per_grasp_candidate']} "
                f"attempts={values['planning_attempts']} "
                f"time={values['allowed_planning_time']:.2f}s "
                f"timeout={values['move_group_action_timeout_sec']:.2f}s "
                f"early_exit={values['use_excellent_trajectory_early_exit']} "
                f"spin_search={values['use_gripper_spin_search']} "
                f"spin_mode={'free' if values['planner_selects_gripper_spin'] else 'candidate_search'} "
                f"metric={values['best_trajectory_selection_metric']} "
                f"naturalness_filter={values['use_trajectory_naturalness_filter']} "
                f"wrist2_vine_guard={values['use_wrist2_vine_guard']} "
                f"limit_wrist2={values['limit_wrist_2_from_start']} "
                f"max_joint_path={values['max_trajectory_joint_path_deg']:.1f}deg "
                f"max_total_path={values['max_trajectory_total_path_deg']:.1f}deg "
                f"joint_waypoint={values['use_joint_waypoint_plan']}:{values['joint_waypoint_pose']}",
                "OPTIONS SET",
            )
            return True
        except Exception as exc:
            messagebox.showerror("Invalid planning options", str(exc))
            self._set_status(f"Invalid planning options: {exc}", "OPTION ERROR")
            return False

    def _ui_plan_selected(self) -> None:
        entry = self._selected_entry()
        if entry is None:
            messagebox.showwarning("No tomato selected", "Capture and select a tomato first.")
            return
        try:
            self._set_force_rank(int(self.rank_var.get()))
            if not self._ui_apply_planning_options():
                return
            object_id = self._entry_collision_id(entry)
            request_id = self._new_planning_request_id()
            self.latest_record = None
            self.latest_payload = None
            self.latest_valid_records = []
            self.liked_candidate_indices.clear()
            self.bad_candidate_indices.clear()
            self._populate_candidate_tree()
            self._set_busy(
                True,
                f"Planning {object_id} request={request_id} with forced rank={self.current_rank}; "
                "wait until PLAN DONE/FAILED.",
                "PLANNING",
            )
            record = self._preplan_grasp_record_for_entry(
                entry,
                object_id,
                use_rule_grasp=True,
                relative_transform=None,
            )
            valid_records = list(getattr(self, "_preplan_last_valid_records", []))
            self._assign_candidate_ids(valid_records)
            if record is None:
                self.latest_record = None
                self.latest_payload = None
                self.latest_valid_records = valid_records
                self.liked_candidate_indices.clear()
                self.bad_candidate_indices.clear()
                self._populate_candidate_tree()
                if valid_records:
                    self._set_status(
                        f"Plan failed to select rank={self.current_rank}, but {len(valid_records)} valid plan(s) were found.",
                        "RANK FAILED",
                    )
                else:
                    self._set_status(f"Plan failed: no valid candidate for {object_id} rank={self.current_rank}.", "PLAN FAILED")
                return
            self.latest_record = record
            if not valid_records:
                valid_records = [record]
                self._assign_candidate_ids(valid_records)
            self.latest_valid_records = valid_records
            self.liked_candidate_indices.clear()
            self.bad_candidate_indices.clear()
            payload = self._diagnostics_payload_for_labeler(record, valid_records, "gui_selected")
            self.latest_payload = payload
            plan_result = record.get("plan_result", {})
            published = False
            if isinstance(plan_result, dict):
                published = self._publish_display_trajectory(
                    plan_result.get("trajectory"),
                    plan_result.get("trajectory_start"),
                )
            selected_index = next((index for index, candidate in enumerate(valid_records) if candidate is record), None)
            if selected_index is not None:
                self.current_rank = selected_index + 1
                self.rank_var.set(str(self.current_rank))
            self._populate_candidate_tree(record)
            metrics = record.get("trajectory_metrics", {})
            if isinstance(metrics, dict):
                duration = metrics.get("trajectory_duration_sec", "?")
                score = metrics.get("score", "?")
                points = metrics.get("point_count", "?")
                planning_time = metrics.get("planning_time", "?")
            else:
                duration = "?"
                score = "?"
                points = "?"
                planning_time = "?"
            self._set_status(
                f"PLAN DONE: {object_id} valid_plans={len(valid_records)} selected_rank={self.current_rank} "
                f"duration={duration} score={score} points={points} planning_time={planning_time}. "
                f"{'RViz path updated' if published else 'RViz path was not updated'}.",
                "PLAN DONE",
            )
        except Exception as exc:
            messagebox.showerror("Plan failed", str(exc))
            self._set_status(f"Plan failed: {exc}", "PLAN FAILED")
        finally:
            self._set_busy(False)

    def _ui_next_candidate(self) -> None:
        try:
            self._set_force_rank(int(self.rank_var.get()) + 1)
        except ValueError:
            self._set_force_rank(self.current_rank + 1)
        self._ui_plan_selected()

    def _diagnostics_payload_for_labeler(
        self,
        selected_record: dict[str, object],
        valid_records: list[dict[str, object]],
        selection_reason: str,
    ) -> dict[str, object]:
        self._assign_candidate_ids(valid_records)
        selected_diagnostics = self._record_diagnostics(selected_record)
        selected_diagnostics["planning_request_id"] = selected_record.get("planning_request_id", self.current_planning_request_id)
        selected_diagnostics["candidate_id"] = selected_record.get("candidate_id", "")
        valid_candidate_diagnostics = []
        for record in valid_records:
            diagnostics = self._record_diagnostics(record)
            diagnostics["planning_request_id"] = record.get("planning_request_id", self.current_planning_request_id)
            diagnostics["candidate_id"] = record.get("candidate_id", "")
            valid_candidate_diagnostics.append(diagnostics)
        return {
            "stamp_unix": time.time(),
            "planning_request_id": self.current_planning_request_id,
            "selection_reason": selection_reason,
            "side": self.side,
            "tomato_z_spin_deg": self.tomato_z_spin_deg,
            "target_tomato_index": int(self.get_parameter("target_tomato_index").value),
            "joint_plan_goal_pose": str(self.get_parameter("joint_plan_goal_pose").value),
            "valid_candidate_count": len(valid_records),
            "visible_tomatoes": [self._entry_collision_id(entry) for entry in self.visible_entries],
            "perception_observation": self._perception_observation_for_labeler(selected_record),
            "selected": selected_diagnostics,
            "valid_candidates": valid_candidate_diagnostics,
        }

    @staticmethod
    def _rpy_from_rotation(rotation: np.ndarray) -> tuple[float, float, float]:
        sy = math.sqrt(float(rotation[0, 0] * rotation[0, 0] + rotation[1, 0] * rotation[1, 0]))
        singular = sy < 1e-9
        if not singular:
            roll = math.atan2(float(rotation[2, 1]), float(rotation[2, 2]))
            pitch = math.atan2(float(-rotation[2, 0]), sy)
            yaw = math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))
        else:
            roll = math.atan2(float(-rotation[1, 2]), float(rotation[1, 1]))
            pitch = math.atan2(float(-rotation[2, 0]), sy)
            yaw = 0.0
        return roll, pitch, yaw

    @staticmethod
    def _xyz_list(position: np.ndarray) -> list[float]:
        return [float(position[0]), float(position[1]), float(position[2])]

    def _pose_dict_from_matrix(self, matrix: np.ndarray) -> dict[str, object]:
        rotation = np.array(matrix[:3, :3], dtype=float)
        roll, pitch, yaw = self._rpy_from_rotation(rotation)
        return {
            "xyz": self._xyz_list(np.array(matrix[:3, 3], dtype=float)),
            "rpy_rad": [float(roll), float(pitch), float(yaw)],
        }

    def _pose_dict_from_msg(self, pose) -> dict[str, object]:
        matrix = np.eye(4)
        matrix[:3, 3] = [float(pose.position.x), float(pose.position.y), float(pose.position.z)]
        matrix[:3, :3] = matrix_from_quaternion(
            [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w]
        )
        return self._pose_dict_from_matrix(matrix)

    @staticmethod
    def _rotation_from_z_axis(z_axis: np.ndarray) -> np.ndarray:
        z = np.array(z_axis, dtype=float)
        norm = float(np.linalg.norm(z))
        if norm < 1e-9:
            z = np.array([0.0, 0.0, 1.0], dtype=float)
        else:
            z /= norm
        x_hint = np.array([1.0, 0.0, 0.0], dtype=float)
        if abs(float(np.dot(z, x_hint))) > 0.95:
            x_hint = np.array([0.0, 1.0, 0.0], dtype=float)
        y = np.cross(z, x_hint)
        y /= np.linalg.norm(y)
        x = np.cross(y, z)
        x /= np.linalg.norm(x)
        return np.column_stack((x, y, z))

    def _stem_pose_matrix_for_entry(self, entry: dict[str, object], calyx_position: np.ndarray) -> np.ndarray:
        branch_start = np.array(entry.get("branch_start", calyx_position), dtype=float)
        stem_axis = calyx_position - branch_start
        if float(np.linalg.norm(stem_axis)) < 1e-9:
            stem_axis = np.array(entry.get("stem_axis", [0.0, 0.0, 1.0]), dtype=float)
        matrix = np.eye(4)
        matrix[:3, :3] = self._rotation_from_z_axis(stem_axis)
        matrix[:3, 3] = branch_start
        return matrix

    def _perceived_tomato_entry(self, entry: dict[str, object]) -> dict[str, object]:
        tomato_matrix = self._base_to_tomato_transform(entry)
        tomato_position = tomato_matrix[:3, 3]
        tomato_z = tomato_matrix[:3, 2]
        calyx_position = tomato_position + tomato_z * self._tomato_contact_half_span()
        observation = {
            "object_id": self._entry_collision_id(entry),
            "index": int(entry["index"]),
            "tomato_pose_base": self._pose_dict_from_matrix(tomato_matrix),
            "calyx_position_base": self._xyz_list(calyx_position),
            "stem_pose_base": self._pose_dict_from_matrix(
                self._stem_pose_matrix_for_entry(entry, calyx_position)
            ),
        }
        return observation

    def _perception_observation_for_labeler(self, selected_record: dict[str, object]) -> dict[str, object]:
        selected_entry = selected_record.get("entry", {})

        selected_object_id = ""
        if isinstance(selected_entry, dict) and selected_entry:
            selected_object_id = self._entry_collision_id(selected_entry)

        selected_visible_entry = selected_entry
        for entry in self.visible_entries:
            if isinstance(entry, dict) and self._entry_collision_id(entry) == selected_object_id:
                selected_visible_entry = entry
                break

        selected_grasp_pose = {}
        target_pose = selected_record.get("target_pose")
        if target_pose is not None:
            selected_grasp_pose = self._pose_dict_from_msg(target_pose)

        return {
            "frame": self.base_frame,
            "selected_object_id": selected_object_id,
            "selected_tomato": self._perceived_tomato_entry(selected_visible_entry)
            if isinstance(selected_visible_entry, dict) and selected_visible_entry
            else {},
            "selected_grasp_pose_base": selected_grasp_pose,
        }

    @staticmethod
    def _label_save_summary(sample: dict[str, object], dataset_path: str, operation: str = "saved") -> str:
        candidate = sample.get("candidate", {})
        trajectory = candidate.get("trajectory", {}) if isinstance(candidate, dict) else {}
        points = trajectory.get("points", []) if isinstance(trajectory, dict) else []
        point_count = len(points) if isinstance(points, list) else 0
        return (
            f"Label {operation}: sample_id={sample.get('sample_id')} "
            f"request={sample.get('planning_request_id')} "
            f"candidate={sample.get('candidate_id')} "
            f"label={sample.get('label')} score={sample.get('human_score')} "
            f"points={point_count} -> {dataset_path}"
        )

    def _ui_save_label(self, label: str, human_score: float) -> None:
        if self.latest_record is None:
            messagebox.showwarning("No plan", "Plan a selected tomato before saving a label.")
            return
        try:
            dataset_path = self._active_dataset_path()
            if self.latest_payload is None:
                valid_records = self.latest_valid_records or [self.latest_record]
                self.latest_payload = self._diagnostics_payload_for_labeler(
                    self.latest_record,
                    valid_records,
                    f"gui_candidate_rank_{self.current_rank}",
                )
            sample = make_label_sample(
                self.latest_payload,
                self.latest_payload["selected"],
                label=label,
                human_score=human_score,
                note="gui_label",
                candidate_rank=self.current_rank,
            )
            operation = upsert_jsonl_by_keys(
                dataset_path,
                sample,
                ["planning_request_id", "candidate_id"],
            )
            self._set_status(self._label_save_summary(sample, dataset_path, operation), "SAVED")
        except Exception as exc:
            messagebox.showerror("Save failed", str(exc))
            self._set_status(f"Save failed: {exc}", "SAVE FAILED")

    def _ui_save_score(self) -> None:
        try:
            score = float(self.score_var.get())
        except ValueError:
            messagebox.showwarning("Invalid score", "Score must be numeric.")
            return
        normalized = max(0.0, min(1.0, score / 5.0))
        label = "good" if normalized >= 0.5 else "bad"
        self._ui_save_label(label, normalized)

    def _ui_save_checked_labels(self) -> None:
        if not self.latest_valid_records:
            messagebox.showwarning("No plans", "Plan a selected tomato before saving checked candidates.")
            return
        checked_indices = sorted(self.liked_candidate_indices | self.bad_candidate_indices)
        try:
            dataset_path = self._active_dataset_path()
            samples: list[dict[str, object]] = []
            saved_good = 0
            saved_bad = 0
            for index in checked_indices:
                if index < 0 or index >= len(self.latest_valid_records):
                    continue
                label = "good" if index in self.liked_candidate_indices else "bad"
                human_score = 1.0 if label == "good" else 0.0
                record = self.latest_valid_records[index]
                payload = self._diagnostics_payload_for_labeler(
                    record,
                    self.latest_valid_records,
                    "gui_checked_labels",
                )
                sample = make_label_sample(
                    payload,
                    payload["selected"],
                    label=label,
                    human_score=human_score,
                    note="gui_checked_labels",
                    candidate_rank=index + 1,
                )
                samples.append(sample)
                if label == "good":
                    saved_good += 1
                else:
                    saved_bad += 1
            request_id = str(self.latest_valid_records[0].get("planning_request_id") or self.current_planning_request_id)
            removed, saved = replace_jsonl_by_field_value(
                dataset_path,
                "planning_request_id",
                request_id,
                samples,
            )
            for sample in samples:
                self._set_status(self._label_save_summary(sample, dataset_path, "written"), "SAVED")
            self._set_status(
                f"Overwrote checked labels for request={request_id}: "
                f"removed_previous={removed}, saved={saved}, good={saved_good}, bad={saved_bad}.",
                "SAVED",
            )
        except Exception as exc:
            messagebox.showerror("Save checked failed", str(exc))
            self._set_status(f"Save checked failed: {exc}", "SAVE FAILED")

    def _ui_move_rail(self, delta_y: float) -> None:
        try:
            self._set_busy(True, f"Moving robot_y_offset by {delta_y:+.3f}m ...", "MOVING RAIL")
            self.robot_y_offset += float(delta_y)
            self.rail_var.set(f"{self.robot_y_offset:.3f}")
            self._set_mobile_base_robot_offset()
            self._set_status(f"Moved robot_y_offset by {delta_y:+.3f}m -> {self.robot_y_offset:.3f}m", "RAIL DONE")
        except Exception as exc:
            messagebox.showerror("Rail move failed", str(exc))
            self._set_status(f"Rail move failed: {exc}", "RAIL FAILED")
        finally:
            self._set_busy(False)

    def _ui_move_rail_absolute(self) -> None:
        try:
            self.robot_y_offset = float(self.rail_var.get())
        except ValueError:
            messagebox.showwarning("Invalid rail offset", "Rail offset must be numeric.")
            return
        try:
            self._set_busy(True, f"Moving robot_y_offset -> {self.robot_y_offset:.3f}m ...", "MOVING RAIL")
            self.rail_var.set(f"{self.robot_y_offset:.3f}")
            self._set_mobile_base_robot_offset()
            self._set_status(f"Moved robot_y_offset -> {self.robot_y_offset:.3f}m", "RAIL DONE")
        except Exception as exc:
            messagebox.showerror("Rail move failed", str(exc))
            self._set_status(f"Rail move failed: {exc}", "RAIL FAILED")
        finally:
            self._set_busy(False)


def main() -> None:
    if any(arg in {"-h", "--help"} for arg in sys.argv[1:]):
        print(
            "usage: trajectory_labeler_gui [--ros-args -p name:=value ...]\n\n"
            "Tk GUI for capturing camera-visible tomatoes, planning C_pre joint trajectories, "
            "and saving Good/Bad/Score trajectory labels."
        )
        return
    rclpy.init()
    node = TrajectoryLabelerGui()
    try:
        node.run_gui()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.destroy_node()
        except KeyboardInterrupt:
            pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
