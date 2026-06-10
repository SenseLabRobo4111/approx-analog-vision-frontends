from __future__ import annotations

import importlib
import math
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import habitat_sim
import numpy as np

from approx_nav.frontend import ApproxFrontEndEmulator, config_from_variant_name
from approx_nav.navigation.sequential import (
    GroundTruthTopdownMap,
    Phase5ModelBundle,
    PlanningStepSnapshot,
    TopdownTransform,
    _apply_local_observation_to_global_map,
    _build_ground_truth_topdown_map,
    _build_global_planner_cost_map,
    _build_global_planner_transform,
    _build_local_grid_coordinates,
    _build_local_observation_grids,
    _build_navigation_simulator_config,
    _choose_action,
    _choose_global_waypoint_cell,
    _choose_route_subgoal,
    _clamp_local_goal,
    _dilate_occupancy,
    _find_nearest_route_index,
    _global_log_odds_to_masks,
    _grid_cell_to_world_position,
    _horizontal_distance,
    _load_json,
    _normalize_episode_id,
    _render_topdown_planning,
    _resolve_episode_dirs,
    _seeded_rng,
    _set_agent_pose,
    _world_delta_to_local,
    _world_position_to_grid_cell,
    build_local_bev_free_grid,
    load_phase5_model_bundle,
    normalize_variant_list,
    predict_free_space_mask,
    resolve_device,
)
from approx_nav.planning.offline import astar_search, build_cost_map, snap_to_nearest_free_with_distance
from approx_nav.utils.io import ensure_dir, resolve_path, write_json, write_jsonl

DEFAULT_ROS_TOPIC_PREFIX = "/approx_nav"
DEFAULT_MAP_FRAME = "map"
DEFAULT_BASE_FRAME = "base_link"
DEFAULT_CAMERA_FRAME = "camera_link"
DEFAULT_OBSERVER_FRAME = "observer_link"
DEFAULT_POINTCLOUD_STRIDE = 4
DEFAULT_OBSERVER_FPS = 10.0
DEFAULT_PUBLISH_RATE_HZ = 4.0
DEFAULT_OBSERVER_UUID = "observer_color_sensor"


@dataclass(frozen=True)
class ObserverCameraConfig:
    uuid: str = DEFAULT_OBSERVER_UUID
    width: int = 640
    height: int = 360
    hfov_deg: float = 90.0
    position_xyz: tuple[float, float, float] = (0.0, 1.15, 1.45)
    orientation_rpy_deg: tuple[float, float, float] = (-18.0, 0.0, 0.0)


@dataclass(frozen=True)
class RosBridgeConfig:
    node_name: str = "approx_nav_bridge"
    ros_distro: str | None = None
    topic_prefix: str = DEFAULT_ROS_TOPIC_PREFIX
    map_frame: str = DEFAULT_MAP_FRAME
    base_frame: str = DEFAULT_BASE_FRAME
    camera_frame: str = DEFAULT_CAMERA_FRAME
    observer_frame: str = DEFAULT_OBSERVER_FRAME
    publish_rate_hz: float = DEFAULT_PUBLISH_RATE_HZ
    pointcloud_stride: int = DEFAULT_POINTCLOUD_STRIDE
    observer_video_fps: float = DEFAULT_OBSERVER_FPS


@dataclass(frozen=True)
class _Ros2Bindings:
    rclpy: Any
    Node: Any
    QoSProfile: Any
    ReliabilityPolicy: Any
    DurabilityPolicy: Any
    HistoryPolicy: Any
    TransformBroadcaster: Any
    Header: Any
    ColorRGBA: Any
    Point: Any
    PoseStamped: Any
    Quaternion: Any
    TransformStamped: Any
    Pose: Any
    OccupancyGrid: Any
    Path: Any
    Image: Any
    PointCloud2: Any
    PointField: Any
    Marker: Any


def _prepend_env_path(name: str, value: str) -> None:
    current = os.environ.get(name, "")
    parts = [item for item in current.split(os.pathsep) if item]
    if value in parts:
        return
    os.environ[name] = value if not current else value + os.pathsep + current


def _ensure_ros2_python_available(ros_distro: str | None = None) -> str:
    distro = ros_distro or os.environ.get("ROS_DISTRO") or "humble"
    ros_prefix = Path("/opt/ros") / distro
    if not ros_prefix.exists():
        raise FileNotFoundError(f"ROS 2 distro '{distro}' was not found under {ros_prefix}.")

    os.environ.setdefault("ROS_DISTRO", distro)
    _prepend_env_path("PATH", str(ros_prefix / "bin"))
    _prepend_env_path("LD_LIBRARY_PATH", str(ros_prefix / "lib"))
    for env_name in ("AMENT_PREFIX_PATH", "COLCON_PREFIX_PATH", "CMAKE_PREFIX_PATH"):
        _prepend_env_path(env_name, str(ros_prefix))

    python_tag = f"python{sys.version_info.major}.{sys.version_info.minor}"
    candidates = [
        ros_prefix / "local" / "lib" / python_tag / "dist-packages",
        ros_prefix / "lib" / python_tag / "dist-packages",
        ros_prefix / "lib" / python_tag / "site-packages",
    ]
    for candidate in candidates:
        if candidate.exists() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
    return distro


def _load_ros2_bindings(ros_distro: str | None = None) -> _Ros2Bindings:
    _ensure_ros2_python_available(ros_distro)
    importlib.import_module("rclpy")
    importlib.import_module("tf2_ros")

    import rclpy
    from geometry_msgs.msg import Point, Pose, PoseStamped, Quaternion, TransformStamped
    from nav_msgs.msg import OccupancyGrid, Path
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image, PointCloud2, PointField
    from std_msgs.msg import ColorRGBA, Header
    from tf2_ros import TransformBroadcaster
    from visualization_msgs.msg import Marker

    return _Ros2Bindings(
        rclpy=rclpy,
        Node=Node,
        QoSProfile=QoSProfile,
        ReliabilityPolicy=ReliabilityPolicy,
        DurabilityPolicy=DurabilityPolicy,
        HistoryPolicy=HistoryPolicy,
        TransformBroadcaster=TransformBroadcaster,
        Header=Header,
        ColorRGBA=ColorRGBA,
        Point=Point,
        PoseStamped=PoseStamped,
        Quaternion=Quaternion,
        TransformStamped=TransformStamped,
        Pose=Pose,
        OccupancyGrid=OccupancyGrid,
        Path=Path,
        Image=Image,
        PointCloud2=PointCloud2,
        PointField=PointField,
        Marker=Marker,
    )


def _habitat_xyz_to_ros_xyz(position_xyz: np.ndarray) -> np.ndarray:
    point = np.asarray(position_xyz, dtype=np.float32)
    return np.array([float(point[0]), float(-point[2]), float(point[1])], dtype=np.float32)


def _habitat_xyz_to_ros_xy(points_xyz: list[np.ndarray]) -> list[tuple[float, float]]:
    return [(float(point[0]), float(-point[2])) for point in points_xyz]


def _habitat_yaw_deg_to_ros_yaw_rad(yaw_deg: float) -> float:
    return math.radians(90.0 - float(yaw_deg))


def _yaw_to_quaternion_xyzw(yaw_rad: float) -> tuple[float, float, float, float]:
    return 0.0, 0.0, math.sin(yaw_rad / 2.0), math.cos(yaw_rad / 2.0)


def _append_marker_point(marker: Any, xyz: np.ndarray, ros: _Ros2Bindings) -> None:
    point_msg = ros.Point()
    point_msg.x = float(xyz[0])
    point_msg.y = float(xyz[1])
    point_msg.z = float(xyz[2])
    marker.points.append(point_msg)


def _make_observer_sensor_spec(config: ObserverCameraConfig) -> habitat_sim.CameraSensorSpec:
    spec = habitat_sim.CameraSensorSpec()
    spec.uuid = str(config.uuid)
    spec.sensor_type = habitat_sim.SensorType.COLOR
    spec.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
    spec.resolution = [int(config.height), int(config.width)]
    spec.hfov = float(config.hfov_deg)
    spec.position = np.asarray(config.position_xyz, dtype=np.float32)
    spec.orientation = np.radians(np.asarray(config.orientation_rpy_deg, dtype=np.float32)).tolist()
    return spec


def _numpy_rgb_to_image_msg(
    rgb: np.ndarray,
    *,
    frame_id: str,
    stamp: Any,
    ros: _Ros2Bindings,
) -> Any:
    image = np.ascontiguousarray(rgb.astype(np.uint8))
    message = ros.Image()
    message.header.frame_id = frame_id
    message.header.stamp = stamp
    message.height = int(image.shape[0])
    message.width = int(image.shape[1])
    message.encoding = "rgb8"
    message.is_bigendian = False
    message.step = int(image.shape[1] * image.shape[2])
    message.data = image.tobytes()
    return message


def _xyz_points_to_pointcloud2_msg(
    points_xyz: np.ndarray,
    *,
    frame_id: str,
    stamp: Any,
    ros: _Ros2Bindings,
) -> Any:
    points = np.ascontiguousarray(points_xyz.astype(np.float32))
    message = ros.PointCloud2()
    message.header.frame_id = frame_id
    message.header.stamp = stamp
    message.height = 1
    message.width = int(points.shape[0])
    message.fields = [
        ros.PointField(name="x", offset=0, datatype=ros.PointField.FLOAT32, count=1),
        ros.PointField(name="y", offset=4, datatype=ros.PointField.FLOAT32, count=1),
        ros.PointField(name="z", offset=8, datatype=ros.PointField.FLOAT32, count=1),
    ]
    message.is_bigendian = False
    message.point_step = 12
    message.row_step = int(message.width * message.point_step)
    message.is_dense = False
    message.data = points.tobytes()
    return message


def _build_ros_occupancy_grid_msg(
    *,
    observed_mask: np.ndarray,
    free_mask: np.ndarray,
    obstacle_mask: np.ndarray,
    transform: TopdownTransform,
    frame_id: str,
    stamp: Any,
    ros: _Ros2Bindings,
) -> Any:
    grid = np.full(observed_mask.shape, fill_value=-1, dtype=np.int8)
    grid[free_mask] = 0
    grid[obstacle_mask] = 100
    message = ros.OccupancyGrid()
    message.header.frame_id = frame_id
    message.header.stamp = stamp
    message.info.resolution = float(transform.resolution_m_per_px)
    message.info.width = int(transform.width)
    message.info.height = int(transform.height)
    message.info.origin.position.x = float(transform.min_x)
    message.info.origin.position.y = float(-transform.max_z)
    message.info.origin.position.z = 0.0
    message.info.origin.orientation.w = 1.0
    message.data = np.flipud(grid).reshape(-1).astype(np.int8).tolist()
    return message


def _depth_to_world_pointcloud(
    *,
    depth: np.ndarray,
    intrinsics: dict[str, Any],
    position_xyz: np.ndarray,
    yaw_deg: float,
    sensor_height_m: float,
    stride: int,
    max_depth_m: float,
) -> np.ndarray:
    step = max(1, int(stride))
    row_coords = np.arange(0, depth.shape[0], step, dtype=np.int32)
    col_coords = np.arange(0, depth.shape[1], step, dtype=np.int32)
    rows, cols = np.meshgrid(row_coords, col_coords, indexing="ij")
    sampled_depth = depth[rows, cols]
    valid = np.isfinite(sampled_depth) & (sampled_depth > 0.05) & (sampled_depth <= float(max_depth_m))
    if not valid.any():
        return np.zeros((0, 3), dtype=np.float32)

    rows = rows[valid].astype(np.float32)
    cols = cols[valid].astype(np.float32)
    sampled_depth = sampled_depth[valid].astype(np.float32)

    x_cam = ((cols - float(intrinsics["cx"])) / float(intrinsics["fx"])) * sampled_depth
    y_cam = ((rows - float(intrinsics["cy"])) / float(intrinsics["fy"])) * sampled_depth
    z_cam = sampled_depth

    yaw_rad = math.radians(float(yaw_deg))
    right = np.array([math.cos(yaw_rad), 0.0, math.sin(yaw_rad)], dtype=np.float32)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    forward = np.array([math.sin(yaw_rad), 0.0, -math.cos(yaw_rad)], dtype=np.float32)
    sensor_origin = np.asarray(position_xyz, dtype=np.float32) + np.array(
        [0.0, float(sensor_height_m), 0.0],
        dtype=np.float32,
    )
    world_points = (
        sensor_origin[None, :]
        + x_cam[:, None] * right[None, :]
        - y_cam[:, None] * up[None, :]
        + z_cam[:, None] * forward[None, :]
    ).astype(np.float32)
    return np.stack(
        [
            world_points[:, 0],
            -world_points[:, 2],
            world_points[:, 1],
        ],
        axis=1,
    ).astype(np.float32)


class HabitatRosBridge:
    def __init__(
        self,
        *,
        config: RosBridgeConfig,
        observer_video_path: Path,
    ) -> None:
        self.config = config
        self._ros = _load_ros2_bindings(config.ros_distro)
        self._owns_rclpy = not self._ros.rclpy.ok()
        if self._owns_rclpy:
            self._ros.rclpy.init(args=None)

        self.node = self._ros.Node(str(config.node_name))
        latched_qos = self._ros.QoSProfile(
            history=self._ros.HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=self._ros.ReliabilityPolicy.RELIABLE,
            durability=self._ros.DurabilityPolicy.TRANSIENT_LOCAL,
        )
        stream_qos = self._ros.QoSProfile(
            history=self._ros.HistoryPolicy.KEEP_LAST,
            depth=5,
            reliability=self._ros.ReliabilityPolicy.RELIABLE,
            durability=self._ros.DurabilityPolicy.VOLATILE,
        )

        prefix = str(config.topic_prefix).rstrip("/")
        self.tf_broadcaster = self._ros.TransformBroadcaster(self.node)
        self.path_publisher = self.node.create_publisher(self._ros.Path, f"{prefix}/path", latched_qos)
        self.map_publisher = self.node.create_publisher(
            self._ros.OccupancyGrid,
            f"{prefix}/occupancy_grid",
            latched_qos,
        )
        self.rgb_publisher = self.node.create_publisher(self._ros.Image, f"{prefix}/camera/rgb", stream_qos)
        self.observer_publisher = self.node.create_publisher(
            self._ros.Image,
            f"{prefix}/observer/rgb",
            stream_qos,
        )
        self.pointcloud_publisher = self.node.create_publisher(
            self._ros.PointCloud2,
            f"{prefix}/camera/points",
            stream_qos,
        )
        self.marker_publisher = self.node.create_publisher(
            self._ros.Marker,
            f"{prefix}/markers",
            latched_qos,
        )

        self._executed_path = self._ros.Path()
        self._executed_path.header.frame_id = str(config.map_frame)
        self._observer_video_path = observer_video_path
        self._observer_video_writer: cv2.VideoWriter | None = None
        self._reference_markers_sent = False

    def _stamp(self) -> Any:
        return self.node.get_clock().now().to_msg()

    def _publish_tf(self, *, position_xyz: np.ndarray, yaw_deg: float, stamp: Any) -> None:
        transform = self._ros.TransformStamped()
        transform.header.frame_id = str(self.config.map_frame)
        transform.header.stamp = stamp
        transform.child_frame_id = str(self.config.base_frame)
        ros_xyz = _habitat_xyz_to_ros_xyz(position_xyz)
        transform.transform.translation.x = float(ros_xyz[0])
        transform.transform.translation.y = float(ros_xyz[1])
        transform.transform.translation.z = float(ros_xyz[2])
        qx, qy, qz, qw = _yaw_to_quaternion_xyzw(_habitat_yaw_deg_to_ros_yaw_rad(yaw_deg))
        transform.transform.rotation.x = qx
        transform.transform.rotation.y = qy
        transform.transform.rotation.z = qz
        transform.transform.rotation.w = qw
        self.tf_broadcaster.sendTransform(transform)

    def _publish_path(self, *, actual_positions: list[np.ndarray], stamp: Any) -> None:
        self._executed_path.header.stamp = stamp
        pose = self._ros.PoseStamped()
        pose.header.frame_id = str(self.config.map_frame)
        pose.header.stamp = stamp
        ros_xyz = _habitat_xyz_to_ros_xyz(actual_positions[-1])
        pose.pose.position.x = float(ros_xyz[0])
        pose.pose.position.y = float(ros_xyz[1])
        pose.pose.position.z = float(ros_xyz[2])
        pose.pose.orientation.w = 1.0
        self._executed_path.poses.append(pose)
        self.path_publisher.publish(self._executed_path)

    def _publish_reference_route_marker(
        self,
        *,
        reference_points: list[np.ndarray],
        stamp: Any,
    ) -> None:
        if self._reference_markers_sent:
            return
        marker = self._ros.Marker()
        marker.header.frame_id = str(self.config.map_frame)
        marker.header.stamp = stamp
        marker.ns = "reference_path"
        marker.id = 0
        marker.type = self._ros.Marker.LINE_STRIP
        marker.action = self._ros.Marker.ADD
        marker.scale.x = 0.03
        marker.color = self._ros.ColorRGBA(r=0.5, g=0.5, b=0.5, a=0.75)
        marker.pose.orientation.w = 1.0
        for point in reference_points:
            ros_xyz = _habitat_xyz_to_ros_xyz(point)
            _append_marker_point(marker, ros_xyz, self._ros)
        self.marker_publisher.publish(marker)
        self._reference_markers_sent = True

    def _publish_goal_and_waypoint_markers(
        self,
        *,
        goal_position: np.ndarray,
        global_waypoint_world: np.ndarray | None,
        stamp: Any,
    ) -> None:
        goal_marker = self._ros.Marker()
        goal_marker.header.frame_id = str(self.config.map_frame)
        goal_marker.header.stamp = stamp
        goal_marker.ns = "goal"
        goal_marker.id = 1
        goal_marker.type = self._ros.Marker.SPHERE
        goal_marker.action = self._ros.Marker.ADD
        goal_xyz = _habitat_xyz_to_ros_xyz(goal_position)
        goal_marker.pose.position.x = float(goal_xyz[0])
        goal_marker.pose.position.y = float(goal_xyz[1])
        goal_marker.pose.position.z = float(goal_xyz[2])
        goal_marker.pose.orientation.w = 1.0
        goal_marker.scale.x = 0.18
        goal_marker.scale.y = 0.18
        goal_marker.scale.z = 0.18
        goal_marker.color = self._ros.ColorRGBA(r=0.9, g=0.2, b=0.2, a=0.95)
        self.marker_publisher.publish(goal_marker)

        goal_text = self._ros.Marker()
        goal_text.header.frame_id = str(self.config.map_frame)
        goal_text.header.stamp = stamp
        goal_text.ns = "goal"
        goal_text.id = 2
        goal_text.type = self._ros.Marker.TEXT_VIEW_FACING
        goal_text.action = self._ros.Marker.ADD
        goal_text.pose.position.x = float(goal_xyz[0])
        goal_text.pose.position.y = float(goal_xyz[1])
        goal_text.pose.position.z = float(goal_xyz[2] + 0.25)
        goal_text.pose.orientation.w = 1.0
        goal_text.scale.z = 0.16
        goal_text.color = self._ros.ColorRGBA(r=0.8, g=0.1, b=0.1, a=0.95)
        goal_text.text = "goal"
        self.marker_publisher.publish(goal_text)

        waypoint_marker = self._ros.Marker()
        waypoint_marker.header.frame_id = str(self.config.map_frame)
        waypoint_marker.header.stamp = stamp
        waypoint_marker.ns = "planner_waypoint"
        waypoint_marker.id = 3
        waypoint_marker.type = self._ros.Marker.SPHERE
        waypoint_marker.action = (
            self._ros.Marker.DELETE if global_waypoint_world is None else self._ros.Marker.ADD
        )
        waypoint_marker.pose.orientation.w = 1.0
        if global_waypoint_world is not None:
            waypoint_xyz = _habitat_xyz_to_ros_xyz(global_waypoint_world)
            waypoint_marker.pose.position.x = float(waypoint_xyz[0])
            waypoint_marker.pose.position.y = float(waypoint_xyz[1])
            waypoint_marker.pose.position.z = float(waypoint_xyz[2])
            waypoint_marker.scale.x = 0.14
            waypoint_marker.scale.y = 0.14
            waypoint_marker.scale.z = 0.14
            waypoint_marker.color = self._ros.ColorRGBA(r=0.12, g=0.38, b=0.87, a=0.95)
        self.marker_publisher.publish(waypoint_marker)

    def _record_observer_frame(self, observer_rgb: np.ndarray) -> None:
        frame = np.asarray(observer_rgb, dtype=np.uint8)
        if self._observer_video_writer is None:
            ensure_dir(self._observer_video_path.parent)
            video_size = (int(frame.shape[1]), int(frame.shape[0]))
            writer = cv2.VideoWriter(
                str(self._observer_video_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                float(self.config.observer_video_fps),
                video_size,
            )
            if not writer.isOpened():
                raise RuntimeError(f"Failed to open video writer for {self._observer_video_path}.")
            self._observer_video_writer = writer
        self._observer_video_writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    def publish_step(
        self,
        *,
        reference_points: list[np.ndarray],
        actual_positions: list[np.ndarray],
        current_position: np.ndarray,
        current_yaw_deg: float,
        goal_position: np.ndarray,
        global_waypoint_world: np.ndarray | None,
        observed_mask: np.ndarray,
        free_mask: np.ndarray,
        obstacle_mask: np.ndarray,
        map_transform: TopdownTransform,
        rgb: np.ndarray,
        observer_rgb: np.ndarray | None,
        depth: np.ndarray,
        intrinsics: dict[str, Any],
        sensor_height_m: float,
        max_depth_m: float,
    ) -> None:
        stamp = self._stamp()
        self._publish_tf(position_xyz=current_position, yaw_deg=current_yaw_deg, stamp=stamp)
        self._publish_path(actual_positions=actual_positions, stamp=stamp)
        self._publish_reference_route_marker(reference_points=reference_points, stamp=stamp)
        self._publish_goal_and_waypoint_markers(
            goal_position=goal_position,
            global_waypoint_world=global_waypoint_world,
            stamp=stamp,
        )
        self.map_publisher.publish(
            _build_ros_occupancy_grid_msg(
                observed_mask=observed_mask,
                free_mask=free_mask,
                obstacle_mask=obstacle_mask,
                transform=map_transform,
                frame_id=str(self.config.map_frame),
                stamp=stamp,
                ros=self._ros,
            )
        )
        self.rgb_publisher.publish(
            _numpy_rgb_to_image_msg(
                rgb,
                frame_id=str(self.config.camera_frame),
                stamp=stamp,
                ros=self._ros,
            )
        )
        if observer_rgb is not None:
            self.observer_publisher.publish(
                _numpy_rgb_to_image_msg(
                    observer_rgb,
                    frame_id=str(self.config.observer_frame),
                    stamp=stamp,
                    ros=self._ros,
                )
            )
            self._record_observer_frame(observer_rgb)
        points_xyz = _depth_to_world_pointcloud(
            depth=depth,
            intrinsics=intrinsics,
            position_xyz=current_position,
            yaw_deg=current_yaw_deg,
            sensor_height_m=sensor_height_m,
            stride=self.config.pointcloud_stride,
            max_depth_m=max_depth_m,
        )
        self.pointcloud_publisher.publish(
            _xyz_points_to_pointcloud2_msg(
                points_xyz,
                frame_id=str(self.config.map_frame),
                stamp=stamp,
                ros=self._ros,
            )
        )
        self._ros.rclpy.spin_once(self.node, timeout_sec=0.0)
        if float(self.config.publish_rate_hz) > 0.0:
            time.sleep(1.0 / float(self.config.publish_rate_hz))

    def close(self) -> None:
        if self._observer_video_writer is not None:
            self._observer_video_writer.release()
            self._observer_video_writer = None
        self.node.destroy_node()
        if self._owns_rclpy and self._ros.rclpy.ok():
            self._ros.rclpy.shutdown()


def _resolve_single_episode_dir(
    *,
    episodes_root: Path,
    scene_id: str | None,
    episode_id: str | None,
) -> Path:
    episode_dirs = _resolve_episode_dirs(
        episodes_root,
        scene_ids=None if scene_id is None else [scene_id],
        episode_ids=None if episode_id is None else [episode_id],
        limit_scenes=None,
        limit_episodes_per_scene=None,
    )
    if not episode_dirs:
        raise FileNotFoundError(f"No episode directories were found under {episodes_root}.")
    if len(episode_dirs) != 1:
        raise ValueError(
            f"Expected exactly one episode directory, but found {len(episode_dirs)}. "
            "Specify --scene-id and --episode-id to disambiguate."
        )
    return episode_dirs[0]


def _create_bridge_simulator_config(
    episode_info: dict[str, Any],
    *,
    forward_step_m: float,
    turn_angle_deg: float,
    observer_camera: ObserverCameraConfig,
) -> habitat_sim.Configuration:
    habitat_config = _build_navigation_simulator_config(
        episode_info,
        forward_step_m=forward_step_m,
        turn_angle_deg=turn_angle_deg,
    )
    agent_config = habitat_config.agents[0]
    sensor_specs = list(agent_config.sensor_specifications)
    sensor_specs.append(_make_observer_sensor_spec(observer_camera))
    agent_config.sensor_specifications = sensor_specs
    return habitat_config


def _run_bridge_episode(
    *,
    episode_dir: Path,
    variant_name: str,
    emulator_seed: int,
    model_bundle: Phase5ModelBundle,
    bridge: HabitatRosBridge,
    observer_camera: ObserverCameraConfig,
    output_root: Path,
    forward_step_m: float,
    turn_angle_deg: float,
    lookahead_m: float,
    success_radius_m: float,
    max_steps_multiplier: float,
    grid_shape: tuple[int, int],
    lateral_extent_m: float,
    forward_extent_m: float,
    obstacle_inflation_iters: int,
    use_cost_map: bool,
    obstacle_cost_weight: float,
    endpoint_snap_radius: int,
) -> dict[str, Any]:
    episode_info = _load_json(episode_dir / "episode_info.json")
    scene_id = str(episode_info["scene_id"])
    episode_id = str(episode_info["episode_id"])
    reference_points = [
        np.asarray(point, dtype=np.float32) for point in episode_info["reference_path_points_xyz"]
    ]
    route_cumulative_distances = [
        float(value) for value in episode_info["reference_path_cumulative_distance_m"]
    ]
    intrinsics = episode_info["intrinsics"]
    camera_cfg = dict(episode_info["camera"])
    goal_position = np.asarray(episode_info["goal_position_xyz"], dtype=np.float32)
    start_position = np.asarray(episode_info["start_position_xyz"], dtype=np.float32)
    current_yaw_deg = float(episode_info["start_yaw_deg"])
    geodesic_distance_m = float(episode_info["geodesic_distance_m"])
    max_steps = max(
        len(reference_points),
        int(math.ceil(max(1.0, geodesic_distance_m / max(forward_step_m, 1e-6)) * max_steps_multiplier)),
    )

    episode_output_root = ensure_dir(output_root / scene_id / episode_id)
    simulator = habitat_sim.Simulator(
        _create_bridge_simulator_config(
            episode_info,
            forward_step_m=forward_step_m,
            turn_angle_deg=turn_angle_deg,
            observer_camera=observer_camera,
        )
    )
    ground_truth_map: GroundTruthTopdownMap | None = None
    try:
        agent = simulator.initialize_agent(0)
        _set_agent_pose(agent, start_position, current_yaw_deg)

        emulator_config = config_from_variant_name(variant_name, seed=emulator_seed)
        emulator = None if emulator_config is None else ApproxFrontEndEmulator(emulator_config)
        global_planner_transform = _build_global_planner_transform(
            reference_points=reference_points,
            start_position=start_position,
            goal_position=goal_position,
            lateral_extent_m=lateral_extent_m,
            forward_extent_m=forward_extent_m,
        )
        global_map_log_odds = np.zeros(
            (int(global_planner_transform.height), int(global_planner_transform.width)),
            dtype=np.float32,
        )
        global_map_observations = np.zeros_like(global_map_log_odds, dtype=np.uint16)
        local_x_grid, local_z_grid = _build_local_grid_coordinates(
            grid_shape,
            lateral_extent_m=lateral_extent_m,
            forward_extent_m=forward_extent_m,
        )
        global_waypoint_lookahead_m = min(
            max(float(lookahead_m), float(forward_step_m) * 2.0),
            max(float(forward_step_m) * 2.0, float(forward_extent_m) * 0.75),
        )

        step_records: list[dict[str, Any]] = []
        planning_snapshots: list[PlanningStepSnapshot] = []
        actual_positions: list[np.ndarray] = [start_position.astype(np.float32)]
        travel_distance_m = 0.0
        min_goal_distance_m = float("inf")
        route_index = 0
        num_collisions = 0
        success = False
        global_path_found_steps = 0
        global_planner_used_steps = 0
        last_rgb: np.ndarray | None = None
        last_observer_rgb: np.ndarray | None = None
        last_depth: np.ndarray | None = None
        last_global_masks: tuple[np.ndarray, np.ndarray, np.ndarray] = (
            np.zeros_like(global_map_log_odds, dtype=bool),
            np.zeros_like(global_map_log_odds, dtype=bool),
            np.zeros_like(global_map_log_odds, dtype=bool),
        )

        for step_index in range(max_steps):
            current_state = agent.get_state()
            current_position = np.asarray(current_state.position, dtype=np.float32)
            distance_to_goal_before = _horizontal_distance(current_position, goal_position)
            min_goal_distance_m = min(min_goal_distance_m, distance_to_goal_before)
            if distance_to_goal_before <= success_radius_m:
                success = True
                break

            observations = simulator.get_sensor_observations()
            clean_rgb = np.asarray(observations["color_sensor"], dtype=np.uint8)[..., :3]
            observer_rgb = np.asarray(observations[observer_camera.uuid], dtype=np.uint8)[..., :3]
            depth = np.asarray(observations["depth_sensor"], dtype=np.float32)
            if emulator is None:
                input_rgb = clean_rgb.copy()
            else:
                input_rgb = emulator.emulate(
                    clean_rgb,
                    rng=_seeded_rng(
                        emulator_seed,
                        scene_id=scene_id,
                        episode_id=episode_id,
                        step_index=step_index,
                    ),
                )

            prediction_mask = predict_free_space_mask(model_bundle, input_rgb)
            route_index = _find_nearest_route_index(current_position, reference_points, start_index=route_index)
            subgoal_world, subgoal_index = _choose_route_subgoal(
                reference_points,
                route_cumulative_distances,
                current_index=route_index,
                lookahead_m=lookahead_m,
            )
            teacher_local_goal_vector = _world_delta_to_local(
                target_position=subgoal_world,
                current_position=current_position,
                current_yaw_deg=current_yaw_deg,
            )

            predicted_free_grid, start_cell = build_local_bev_free_grid(
                free_space_mask=prediction_mask,
                depth=depth,
                intrinsics=intrinsics,
                grid_shape=grid_shape,
                lateral_extent_m=lateral_extent_m,
                forward_extent_m=forward_extent_m,
            )
            observed_free_grid, observed_occupied_grid = _build_local_observation_grids(
                free_space_mask=prediction_mask,
                depth=depth,
                intrinsics=intrinsics,
                grid_shape=grid_shape,
                lateral_extent_m=lateral_extent_m,
                forward_extent_m=forward_extent_m,
            )
            _apply_local_observation_to_global_map(
                observed_free=observed_free_grid,
                observed_occupied=observed_occupied_grid,
                position_xyz=current_position,
                yaw_deg=current_yaw_deg,
                transform=global_planner_transform,
                local_x_grid=local_x_grid,
                local_z_grid=local_z_grid,
                log_odds=global_map_log_odds,
                observations=global_map_observations,
            )

            global_observed_mask, _, global_occupied_mask = _global_log_odds_to_masks(
                log_odds=global_map_log_odds,
                observations=global_map_observations,
            )
            global_planning_occupancy = _dilate_occupancy(
                global_occupied_mask,
                iterations=obstacle_inflation_iters,
            )
            global_start_cell = _world_position_to_grid_cell(
                current_position,
                transform=global_planner_transform,
            )
            global_goal_cell = _world_position_to_grid_cell(
                goal_position,
                transform=global_planner_transform,
            )
            global_start_snap_radius = max(2, int(endpoint_snap_radius))
            global_goal_snap_radius = max(
                int(endpoint_snap_radius),
                int(
                    math.ceil(
                        max(float(success_radius_m), float(forward_step_m))
                        / max(float(global_planner_transform.resolution_m_per_px), 1e-6)
                    )
                ),
            )
            global_planned_start, global_start_snap_distance = snap_to_nearest_free_with_distance(
                global_planning_occupancy,
                global_start_cell,
                max_radius=global_start_snap_radius,
            )
            global_planned_goal, global_goal_snap_distance = snap_to_nearest_free_with_distance(
                global_planning_occupancy,
                global_goal_cell,
                max_radius=global_goal_snap_radius,
            )
            global_cost_map = _build_global_planner_cost_map(
                observed_mask=global_observed_mask,
                occupied_mask=global_planning_occupancy,
                use_cost_map=use_cost_map,
                obstacle_cost_weight=obstacle_cost_weight,
            )
            global_path = None
            global_waypoint_world = None
            planner_source = "teacher_fallback"
            if global_planned_start is not None and global_planned_goal is not None:
                global_path = astar_search(
                    global_planning_occupancy,
                    start=global_planned_start,
                    goal=global_planned_goal,
                    cost_map=global_cost_map,
                )
            if global_path is not None:
                global_path_found_steps += 1
                global_waypoint_cell = _choose_global_waypoint_cell(
                    global_path,
                    resolution_m_per_px=global_planner_transform.resolution_m_per_px,
                    lookahead_m=global_waypoint_lookahead_m,
                )
                global_waypoint_world = _grid_cell_to_world_position(
                    global_waypoint_cell,
                    transform=global_planner_transform,
                    y=float(current_position[1]),
                )
                planner_source = "global_map"
                global_planner_used_steps += 1

            local_goal_vector = (
                teacher_local_goal_vector
                if global_waypoint_world is None
                else _world_delta_to_local(
                    target_position=global_waypoint_world,
                    current_position=current_position,
                    current_yaw_deg=current_yaw_deg,
                )
            )
            clamped_local_goal = _clamp_local_goal(
                local_goal_vector[0],
                local_goal_vector[1],
                lateral_extent_m=lateral_extent_m,
                forward_extent_m=forward_extent_m,
            )
            predicted_occupancy = _dilate_occupancy(
                ~predicted_free_grid,
                iterations=obstacle_inflation_iters,
            )
            planned_start, start_snap_distance = snap_to_nearest_free_with_distance(
                predicted_occupancy,
                start_cell,
                max_radius=endpoint_snap_radius,
            )
            goal_cell = None if clamped_local_goal is None else (
                int(
                    np.clip(
                        np.round(
                            (float(forward_extent_m) - float(clamped_local_goal[1]))
                            / float(forward_extent_m)
                            * (grid_shape[0] - 1)
                        ),
                        0,
                        grid_shape[0] - 1,
                    )
                ),
                int(
                    np.clip(
                        np.round(
                            (float(clamped_local_goal[0]) + float(lateral_extent_m))
                            / (2.0 * float(lateral_extent_m))
                            * (grid_shape[1] - 1)
                        ),
                        0,
                        grid_shape[1] - 1,
                    )
                ),
            )
            planned_goal = None
            goal_snap_distance = None
            if goal_cell is not None:
                planned_goal, goal_snap_distance = snap_to_nearest_free_with_distance(
                    predicted_occupancy,
                    goal_cell,
                    max_radius=endpoint_snap_radius,
                )

            cost_map = build_cost_map(predicted_occupancy, obstacle_cost_weight) if use_cost_map else None
            predicted_path = None
            if planned_start is not None and planned_goal is not None:
                predicted_path = astar_search(
                    predicted_occupancy,
                    start=planned_start,
                    goal=planned_goal,
                    cost_map=cost_map,
                )
            visual_cost_map = cost_map if cost_map is not None else build_cost_map(
                predicted_occupancy,
                obstacle_cost_weight,
            )
            planning_yaw_deg = float(current_yaw_deg)
            planning_snapshots.append(
                PlanningStepSnapshot(
                    position_xyz=current_position.copy(),
                    yaw_deg=planning_yaw_deg,
                    occupancy=predicted_occupancy.copy(),
                    cost_map=visual_cost_map.copy(),
                    path=None if predicted_path is None else tuple(predicted_path),
                    observed_free=observed_free_grid.copy(),
                    observed_occupied=observed_occupied_grid.copy(),
                )
            )
            last_rgb = input_rgb.copy()
            last_observer_rgb = observer_rgb.copy()
            last_depth = depth.copy()
            last_global_masks = (
                global_observed_mask.copy(),
                (~global_planning_occupancy) & global_observed_mask,
                global_planning_occupancy.copy(),
            )

            bridge.publish_step(
                reference_points=reference_points,
                actual_positions=actual_positions,
                current_position=current_position,
                current_yaw_deg=current_yaw_deg,
                goal_position=goal_position,
                global_waypoint_world=global_waypoint_world,
                observed_mask=last_global_masks[0],
                free_mask=last_global_masks[1],
                obstacle_mask=last_global_masks[2],
                map_transform=global_planner_transform,
                rgb=input_rgb,
                observer_rgb=observer_rgb,
                depth=depth,
                intrinsics=intrinsics,
                sensor_height_m=float(camera_cfg["sensor_height_m"]),
                max_depth_m=forward_extent_m,
            )

            action = _choose_action(
                path=predicted_path,
                local_goal_vector=local_goal_vector,
                goal_snap_distance=goal_snap_distance,
                grid_shape=grid_shape,
                lateral_extent_m=lateral_extent_m,
                forward_extent_m=forward_extent_m,
                turn_angle_deg=turn_angle_deg,
            )

            collided = bool(agent.act(action))
            if action == "turn_left":
                current_yaw_deg = float((current_yaw_deg - turn_angle_deg + 180.0) % 360.0 - 180.0)
            elif action == "turn_right":
                current_yaw_deg = float((current_yaw_deg + turn_angle_deg + 180.0) % 360.0 - 180.0)
            if collided:
                num_collisions += 1

            next_position = np.asarray(agent.get_state().position, dtype=np.float32)
            step_distance = _horizontal_distance(current_position, next_position)
            travel_distance_m += step_distance
            actual_positions.append(next_position.copy())

            distance_to_goal_after = _horizontal_distance(next_position, goal_position)
            min_goal_distance_m = min(min_goal_distance_m, distance_to_goal_after)
            step_records.append(
                {
                    "step_index": int(step_index),
                    "action": action,
                    "collided": collided,
                    "path_found": predicted_path is not None,
                    "path_length_cells": None if predicted_path is None else int(len(predicted_path)),
                    "distance_to_goal_before_m": float(distance_to_goal_before),
                    "distance_to_goal_after_m": float(distance_to_goal_after),
                    "current_position_xyz": [float(value) for value in current_position.tolist()],
                    "next_position_xyz": [float(value) for value in next_position.tolist()],
                    "current_yaw_deg": planning_yaw_deg,
                    "next_yaw_deg": float(current_yaw_deg),
                    "planner_source": planner_source,
                    "global_path_found": global_path is not None,
                    "global_path_length_cells": None if global_path is None else int(len(global_path)),
                    "global_start_snap_distance": global_start_snap_distance,
                    "global_goal_snap_distance": global_goal_snap_distance,
                    "global_waypoint_position_xyz": None
                    if global_waypoint_world is None
                    else [float(value) for value in global_waypoint_world.tolist()],
                    "teacher_route_index": int(route_index),
                    "teacher_subgoal_index": int(subgoal_index),
                    "teacher_subgoal_position_xyz": [float(value) for value in subgoal_world.tolist()],
                    "teacher_local_goal_x_m": float(teacher_local_goal_vector[0]),
                    "teacher_local_goal_z_m": float(teacher_local_goal_vector[1]),
                    "planner_local_goal_x_m": float(local_goal_vector[0]),
                    "planner_local_goal_z_m": float(local_goal_vector[1]),
                    "clamped_local_goal": None
                    if clamped_local_goal is None
                    else {
                        "x_m": float(clamped_local_goal[0]),
                        "z_m": float(clamped_local_goal[1]),
                    },
                    "start_snap_distance": start_snap_distance,
                    "goal_snap_distance": goal_snap_distance,
                    "predicted_free_ratio": float(prediction_mask.mean()),
                    "step_distance_m": float(step_distance),
                }
            )

        final_position = np.asarray(agent.get_state().position, dtype=np.float32)
        final_goal_distance_m = _horizontal_distance(final_position, goal_position)
        min_goal_distance_m = min(min_goal_distance_m, final_goal_distance_m)
        success = success or final_goal_distance_m <= success_radius_m
        ground_truth_map = _build_ground_truth_topdown_map(
            pathfinder=simulator.pathfinder,
            floor_height=float(start_position[1]),
            reference_position_xyz=start_position,
        )

        if last_rgb is not None and last_depth is not None:
            final_state = agent.get_state()
            final_position = np.asarray(final_state.position, dtype=np.float32)
            bridge.publish_step(
                reference_points=reference_points,
                actual_positions=actual_positions,
                current_position=final_position,
                current_yaw_deg=current_yaw_deg,
                goal_position=goal_position,
                global_waypoint_world=None,
                observed_mask=last_global_masks[0],
                free_mask=last_global_masks[1],
                obstacle_mask=last_global_masks[2],
                map_transform=global_planner_transform,
                rgb=last_rgb,
                observer_rgb=last_observer_rgb,
                depth=last_depth,
                intrinsics=intrinsics,
                sensor_height_m=float(camera_cfg["sensor_height_m"]),
                max_depth_m=forward_extent_m,
            )

        spl = float(
            geodesic_distance_m / max(travel_distance_m, geodesic_distance_m)
            if success and geodesic_distance_m > 0.0
            else 0.0
        )
    finally:
        simulator.close()

    write_jsonl(episode_output_root / "steps.jsonl", step_records)
    topdown_planning_image = _render_topdown_planning(
        reference_points=reference_points,
        actual_positions=actual_positions,
        planning_snapshots=planning_snapshots,
        ground_truth_map=ground_truth_map,
        title=f"{scene_id} {episode_id} {variant_name}",
        grid_shape=grid_shape,
        lateral_extent_m=lateral_extent_m,
        forward_extent_m=forward_extent_m,
    )
    topdown_planning_path = episode_output_root / "topdown_planning.png"
    topdown_planning_image.save(topdown_planning_path)

    summary = {
        "scene_id": scene_id,
        "episode_id": episode_id,
        "variant_name": variant_name,
        "model_name": model_bundle.model_name,
        "num_reference_frames": int(len(reference_points)),
        "num_steps": int(len(step_records)),
        "geodesic_distance_m": float(geodesic_distance_m),
        "travel_distance_m": float(travel_distance_m),
        "distance_to_goal_final_m": float(final_goal_distance_m),
        "distance_to_goal_min_m": float(min_goal_distance_m),
        "success_radius_m": float(success_radius_m),
        "success": bool(success),
        "num_collisions": int(num_collisions),
        "collision_rate_per_step": float(num_collisions / len(step_records) if step_records else 0.0),
        "spl": spl,
        "path_length_ratio": float(
            travel_distance_m / geodesic_distance_m if geodesic_distance_m > 0.0 else 0.0
        ),
        "global_path_found_rate": float(global_path_found_steps / len(step_records) if step_records else 0.0),
        "global_planner_usage_rate": float(
            global_planner_used_steps / len(step_records) if step_records else 0.0
        ),
        "topdown_planning_path": str(topdown_planning_path.relative_to(episode_output_root)),
        "observer_video_path": str(bridge._observer_video_path.relative_to(episode_output_root)),
    }
    write_json(episode_output_root / "summary.json", summary)
    return summary


def run_ros2_navigation_bridge(
    *,
    episodes_root: str | Path,
    phase5_run_dir: str | Path,
    variant_name: str,
    output_dir: str | Path = "outputs/ros_bridge",
    run_name: str | None = None,
    scene_id: str | None = None,
    episode_id: str | None = None,
    device: str = "auto",
    seed: int = 7,
    forward_step_m: float = 0.25,
    turn_angle_deg: float = 10.0,
    lookahead_m: float = 1.0,
    success_radius_m: float = 0.75,
    max_steps_multiplier: float = 3.0,
    grid_shape: tuple[int, int] = (80, 80),
    lateral_extent_m: float = 4.0,
    forward_extent_m: float = 8.0,
    obstacle_inflation_iters: int = 0,
    use_cost_map: bool = True,
    obstacle_cost_weight: float = 2.0,
    endpoint_snap_radius: int = 8,
    ros_bridge_config: RosBridgeConfig | None = None,
    observer_camera: ObserverCameraConfig | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    episodes_path = Path(episodes_root).resolve()
    phase5_path = Path(phase5_run_dir).resolve()
    output_root = resolve_path(output_dir)
    selected_device = resolve_device(device)
    model_bundle = load_phase5_model_bundle(phase5_path, selected_device)
    normalized_variant = normalize_variant_list([variant_name])[0]
    selected_episode_dir = _resolve_single_episode_dir(
        episodes_root=episodes_path,
        scene_id=scene_id,
        episode_id=None if episode_id is None else _normalize_episode_id(episode_id),
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    resolved_run_name = run_name or f"ros_bridge_{normalized_variant}_{timestamp}"
    run_root = output_root / resolved_run_name
    if run_root.exists():
        if not overwrite:
            raise FileExistsError(f"Run directory already exists: {run_root}")
        import shutil

        shutil.rmtree(run_root)
    ensure_dir(run_root)

    bridge_config = ros_bridge_config or RosBridgeConfig()
    observer_config = observer_camera or ObserverCameraConfig()
    episode_info = _load_json(selected_episode_dir / "episode_info.json")
    summary_root = ensure_dir(run_root / normalized_variant)
    episode_output_root = ensure_dir(summary_root / str(episode_info["scene_id"]) / str(episode_info["episode_id"]))
    bridge = HabitatRosBridge(
        config=bridge_config,
        observer_video_path=episode_output_root / "observer_rgb.mp4",
    )
    try:
        summary = _run_bridge_episode(
            episode_dir=selected_episode_dir,
            variant_name=normalized_variant,
            emulator_seed=seed,
            model_bundle=model_bundle,
            bridge=bridge,
            observer_camera=observer_config,
            output_root=summary_root,
            forward_step_m=forward_step_m,
            turn_angle_deg=turn_angle_deg,
            lookahead_m=lookahead_m,
            success_radius_m=success_radius_m,
            max_steps_multiplier=max_steps_multiplier,
            grid_shape=grid_shape,
            lateral_extent_m=lateral_extent_m,
            forward_extent_m=forward_extent_m,
            obstacle_inflation_iters=obstacle_inflation_iters,
            use_cost_map=use_cost_map,
            obstacle_cost_weight=obstacle_cost_weight,
            endpoint_snap_radius=endpoint_snap_radius,
        )
    finally:
        bridge.close()

    config_payload = {
        "episodes_root": str(episodes_path),
        "phase5_run_dir": str(phase5_path),
        "scene_id": str(episode_info["scene_id"]),
        "episode_id": str(episode_info["episode_id"]),
        "variant_name": normalized_variant,
        "planner_mode": "global_map_hierarchical",
        "device": str(selected_device),
        "seed": int(seed),
        "forward_step_m": float(forward_step_m),
        "turn_angle_deg": float(turn_angle_deg),
        "lookahead_m": float(lookahead_m),
        "success_radius_m": float(success_radius_m),
        "max_steps_multiplier": float(max_steps_multiplier),
        "grid_shape": {"height": int(grid_shape[0]), "width": int(grid_shape[1])},
        "lateral_extent_m": float(lateral_extent_m),
        "forward_extent_m": float(forward_extent_m),
        "obstacle_inflation_iters": int(obstacle_inflation_iters),
        "use_cost_map": bool(use_cost_map),
        "obstacle_cost_weight": float(obstacle_cost_weight),
        "endpoint_snap_radius": int(endpoint_snap_radius),
        "observer_camera": {
            "uuid": observer_config.uuid,
            "width": int(observer_config.width),
            "height": int(observer_config.height),
            "hfov_deg": float(observer_config.hfov_deg),
            "position_xyz": [float(value) for value in observer_config.position_xyz],
            "orientation_rpy_deg": [float(value) for value in observer_config.orientation_rpy_deg],
        },
        "ros_bridge": {
            "node_name": bridge_config.node_name,
            "ros_distro": bridge_config.ros_distro,
            "topic_prefix": bridge_config.topic_prefix,
            "map_frame": bridge_config.map_frame,
            "base_frame": bridge_config.base_frame,
            "camera_frame": bridge_config.camera_frame,
            "observer_frame": bridge_config.observer_frame,
            "publish_rate_hz": float(bridge_config.publish_rate_hz),
            "pointcloud_stride": int(bridge_config.pointcloud_stride),
            "observer_video_fps": float(bridge_config.observer_video_fps),
        },
        "model_bundle": {
            "model_name": model_bundle.model_name,
            "image_size": list(model_bundle.image_size),
            "decision_threshold": float(model_bundle.decision_threshold),
            "checkpoint_path": str(model_bundle.checkpoint_path),
        },
    }
    write_json(run_root / "config.json", config_payload)

    payload = {
        "run_dir": str(run_root),
        "summary": summary,
        "topics": {
            "path": f"{bridge_config.topic_prefix.rstrip('/')}/path",
            "occupancy_grid": f"{bridge_config.topic_prefix.rstrip('/')}/occupancy_grid",
            "rgb": f"{bridge_config.topic_prefix.rstrip('/')}/camera/rgb",
            "observer_rgb": f"{bridge_config.topic_prefix.rstrip('/')}/observer/rgb",
            "points": f"{bridge_config.topic_prefix.rstrip('/')}/camera/points",
            "markers": f"{bridge_config.topic_prefix.rstrip('/')}/markers",
        },
    }
    write_json(run_root / "summary.json", payload)
    return payload
