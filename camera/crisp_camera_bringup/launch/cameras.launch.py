"""Bring up every calibrated RealSense and publish its cloud in the calibrated frame.

Every setting lives in ``config/bringup.yaml``; this file only wires it up.

The RealSense driver's own ``depth/color/points`` is expressed in the *depth*
optical frame, which on the D435i sits 14.9 mm from the colour optical frame the
hand-eye calibration solves for. So the driver's point cloud is disabled and the
cloud is rebuilt from ``aligned_depth_to_color`` plus colour, which is already in
``<camera>_color_optical_frame``.

All of that runs on the host CPU: librealsense's post-processing filters,
``rs2::align``, ``depth_image_proc`` and the voxel grid are host-side. The
cameras only stream depth and colour frames over USB.

Naming the driver node after the calibration role (``hand2``, ``ego``, ``exo``)
makes the driver's frame ids line up with the calibration frames exactly.

``publish_tf`` is off on the driver: it would claim
``<camera>_color_optical_frame`` as a child of its own ``<camera>_color_frame``,
fighting the robot-relative transform published here from the same
``calibration.yaml``.
"""

import copy
import math
import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode


PACKAGE_NAME = "crisp_camera_bringup"
RAW_CLOUD_SUFFIX = "points_unfiltered"


def _read_yaml(path):
    """Load one YAML document and reject an empty or non-mapping file."""
    with open(os.path.expanduser(path), encoding="utf-8") as yaml_file:
        document = yaml.safe_load(yaml_file)
    if not isinstance(document, dict):
        raise RuntimeError(f"Configuration is empty or invalid: {path}")
    return document


def _merge(base, override):
    """Recursively overlay ``override`` onto a copy of ``base``."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _calibrated_camera_names(calibration_file, shared_eye_in_hand=None):
    """Return cameras with solved or explicitly shared extrinsics."""
    calibration = _read_yaml(calibration_file)
    names = set()
    for robot in calibration["robots"].values():
        names.update(robot["cameras"])
    names.update((shared_eye_in_hand or {}).keys())
    return names


def _find_calibrated_camera(calibration, camera_name):
    """Find one calibrated camera and the robot whose result contains it."""
    matches = [
        (robot_name, robot["cameras"][camera_name])
        for robot_name, robot in calibration["robots"].items()
        if camera_name in robot["cameras"]
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"Shared extrinsic source '{camera_name}' must have exactly one "
            f"calibration result; found {len(matches)}"
        )
    return matches[0]


def _matrix_to_translation_quaternion(matrix):
    """Split a 4x4 homogeneous pose into (x, y, z) and (qx, qy, qz, qw)."""
    r = [[float(matrix[row][col]) for col in range(3)] for row in range(3)]
    trace = r[0][0] + r[1][1] + r[2][2]

    # Shepperd's method: pivot on the largest denominator to stay conditioned.
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        quaternion = [
            (r[2][1] - r[1][2]) / s,
            (r[0][2] - r[2][0]) / s,
            (r[1][0] - r[0][1]) / s,
            0.25 * s,
        ]
    elif r[0][0] > r[1][1] and r[0][0] > r[2][2]:
        s = math.sqrt(1.0 + r[0][0] - r[1][1] - r[2][2]) * 2.0
        quaternion = [
            0.25 * s,
            (r[0][1] + r[1][0]) / s,
            (r[0][2] + r[2][0]) / s,
            (r[2][1] - r[1][2]) / s,
        ]
    elif r[1][1] > r[2][2]:
        s = math.sqrt(1.0 + r[1][1] - r[0][0] - r[2][2]) * 2.0
        quaternion = [
            (r[0][1] + r[1][0]) / s,
            0.25 * s,
            (r[1][2] + r[2][1]) / s,
            (r[0][2] - r[2][0]) / s,
        ]
    else:
        s = math.sqrt(1.0 + r[2][2] - r[0][0] - r[1][1]) * 2.0
        quaternion = [
            (r[0][2] + r[2][0]) / s,
            (r[1][2] + r[2][1]) / s,
            0.25 * s,
            (r[1][0] - r[0][1]) / s,
        ]
    norm = math.sqrt(sum(value * value for value in quaternion))
    translation = [float(matrix[row][3]) for row in range(3)]
    return translation, [value / norm for value in quaternion]


def _extrinsic_tf_nodes(
    calibration_file, configured, selected, shared_eye_in_hand=None
):
    """Anchor each camera's optical frame to the arm it was calibrated against.

    The hand-eye calibration solves in the OpenCV camera frame (z forward, x
    right, y down) against the Franka flange and base. That is already the ROS
    optical-frame convention, so the matrices are published as-is. The nominal
    wrist camera modelled in prismatic_fr3_duo_description (<side>_d405) is left
    untouched and will disagree slightly.
    """
    calibration = _read_yaml(calibration_file)
    shared_eye_in_hand = shared_eye_in_hand or {}
    nodes = []

    # Publish transforms produced directly by calibration first.
    for robot_name, robot in calibration["robots"].items():
        if not robot_name.endswith("_fr3"):
            raise RuntimeError(
                f"Calibrated robot '{robot_name}' does not match the <side>_fr3 naming"
            )
        prefix = f"{robot_name[: -len('_fr3')]}_"
        for camera_name, camera in robot["cameras"].items():
            if camera_name not in selected:
                continue
            mount = camera["mount"]
            if mount == "eye_in_hand":
                # The calibration keeps F_T_EE identity, so 'ee' is the flange.
                parent = f"{prefix}fr3_link8"
                matrix = camera[f"T_ee_{camera_name}"]
            elif mount == "static":
                parent = f"{prefix}fr3_link0"
                matrix = camera[f"T_base_{camera_name}"]
            else:
                raise RuntimeError(
                    f"Unknown mount '{mount}' for camera '{camera_name}'"
                )
            translation, quaternion = _matrix_to_translation_quaternion(matrix)
            child = f"{camera_name}_color_optical_frame"
            print(f"[cameras.launch.py] tf {parent} -> {child}")
            nodes.append(
                Node(
                    package="tf2_ros",
                    executable="static_transform_publisher",
                    name=f"{camera_name}_optical_tf",
                    output="log",
                    arguments=[
                        "--x", repr(translation[0]),
                        "--y", repr(translation[1]),
                        "--z", repr(translation[2]),
                        "--qx", repr(quaternion[0]),
                        "--qy", repr(quaternion[1]),
                        "--qz", repr(quaternion[2]),
                        "--qw", repr(quaternion[3]),
                        "--frame-id", parent,
                        "--child-frame-id", child,
                    ],
                )
            )

    # Identical wrist mounts can reuse a calibrated flange-to-camera pose on
    # the other arm while retaining their own robot link as the TF parent.
    for camera_name, source_name in shared_eye_in_hand.items():
        if camera_name not in selected:
            continue
        camera = configured.get(camera_name)
        if camera is None:
            raise RuntimeError(f"Shared extrinsic target '{camera_name}' is not configured")
        if camera.get("mount") != "eye_in_hand" or not camera.get("robot"):
            raise RuntimeError(
                f"Shared extrinsic target '{camera_name}' must be an eye_in_hand "
                "camera with a robot"
            )
        if any(
            camera_name in robot["cameras"]
            for robot in calibration["robots"].values()
        ):
            raise RuntimeError(
                f"Shared extrinsic target '{camera_name}' already has a calibration"
            )

        _, source = _find_calibrated_camera(calibration, source_name)
        if source.get("mount") != "eye_in_hand":
            raise RuntimeError(
                f"Shared extrinsic source '{source_name}' is not eye_in_hand"
            )
        robot_name = camera["robot"]
        if not robot_name.endswith("_fr3"):
            raise RuntimeError(
                f"Configured robot '{robot_name}' does not match the <side>_fr3 naming"
            )
        prefix = f"{robot_name[: -len('_fr3')]}_"
        translation, quaternion = _matrix_to_translation_quaternion(
            source[f"T_ee_{source_name}"]
        )
        parent = f"{prefix}fr3_link8"
        child = f"{camera_name}_color_optical_frame"
        print(
            f"[cameras.launch.py] tf {parent} -> {child} "
            f"(shared from {source_name})"
        )
        nodes.append(
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name=f"{camera_name}_optical_tf",
                output="log",
                arguments=[
                    "--x", repr(translation[0]),
                    "--y", repr(translation[1]),
                    "--z", repr(translation[2]),
                    "--qx", repr(quaternion[0]),
                    "--qy", repr(quaternion[1]),
                    "--qz", repr(quaternion[2]),
                    "--qw", repr(quaternion[3]),
                    "--frame-id", parent,
                    "--child-frame-id", child,
                ],
            )
        )
    return nodes


def _filter_parameters(filters):
    """Flatten the filter block into the driver's dotted parameter names."""
    # The driver names one filter differently from its YAML block, so the map is
    # written out rather than derived.
    blocks = {
        "decimation": "decimation_filter",
        "disparity": "disparity_filter",
        "spatial": "spatial_filter",
        "temporal": "temporal_filter",
        "hole_filling": "hole_filling_filter",
    }
    parameters = {}
    for key, prefix in blocks.items():
        block = filters.get(key)
        if block is None:
            continue
        for name, value in block.items():
            parameters[f"{prefix}.{name}"] = value
    return parameters


def _driver_node(name, camera, config):
    """The RealSense driver, publishing colour and aligned depth only."""
    streams = config["streams"]
    profile = streams.get("profile") or (
        f"{camera['width']}x{camera['height']}x{camera['fps']}"
    )
    infra = bool(streams.get("enable_infra", False))
    imu = bool(streams.get("enable_imu", False))
    parameters = {
        # The leading underscore keeps the serial a string, not a number.
        "serial_no": f"_{camera['serial']}",
        "camera_name": name,
        "enable_color": True,
        "enable_depth": True,
        "align_depth.enable": True,
        # The cloud is built by depth_image_proc instead, in the colour frame.
        "pointcloud.enable": False,
        "publish_tf": False,
        "depth_module.depth_profile": profile,
        # The D405 streams colour from its depth module, the D435i from its RGB
        # module. Both parameters exist on both, so set both.
        "depth_module.color_profile": profile,
        "rgb_camera.color_profile": profile,
        # Infrared comes from the depth sensor, so it must match the depth
        # profile. Left unset the driver requests its default (848x480x30),
        # which conflicts with a 640x480 depth stream and shows up as
        # "Frame Corrupted" (received 614400 B vs expected ~814335 B).
        "depth_module.infra_profile": profile,
        "enable_infra": infra,
        "enable_infra1": infra,
        "enable_infra2": infra,
        "enable_gyro": imu,
        "enable_accel": imu,
        "initial_reset": bool(streams.get("initial_reset", False)),
    }
    # IR projector: 0 off, 1 on, 2 auto. Only the D435i has one; leave the key
    # out of the config for cameras without a projector (D405).
    if "emitter_enabled" in streams:
        parameters["depth_module.emitter_enabled"] = int(streams["emitter_enabled"])
    parameters.update(_filter_parameters(config.get("filters", {})))
    return ComposableNode(
        package="realsense2_camera",
        plugin="realsense2_camera::RealSenseNodeFactory",
        name=name,
        namespace="",
        parameters=[parameters],
        extra_arguments=[{"use_intra_process_comms": True}],
    )


def _cloud_node(name, output_topic):
    """Build the XYZRGB cloud on the host, from hardware-aligned depth."""
    return ComposableNode(
        package="depth_image_proc",
        plugin="depth_image_proc::PointCloudXyzrgbNode",
        name=f"{name}_point_cloud",
        namespace=name,
        remappings=[
            ("rgb/image_rect_color", f"/{name}/color/image_raw"),
            ("rgb/camera_info", f"/{name}/color/camera_info"),
            ("depth_registered/image_rect", f"/{name}/aligned_depth_to_color/image_raw"),
            ("points", output_topic),
        ],
        parameters=[{"approximate_sync": True, "queue_size": 5}],
        extra_arguments=[{"use_intra_process_comms": True}],
    )


def _voxel_node(name, voxel, input_topic, output_topic):
    """Downsample the cloud before it leaves the process."""
    parameters = {
        "leaf_size": float(voxel["leaf_size"]),
        "filter_field_name": voxel.get("filter_field_name", ""),
        "filter_limit_min": float(voxel.get("filter_limit_min", -1.0e3)),
        "filter_limit_max": float(voxel.get("filter_limit_max", 1.0e3)),
    }
    return ComposableNode(
        package="pcl_ros",
        plugin="pcl_ros::VoxelGrid",
        name=f"{name}_voxel_grid",
        namespace=name,
        remappings=[("input", input_topic), ("output", output_topic)],
        parameters=[parameters],
        extra_arguments=[{"use_intra_process_comms": True}],
    )


def _camera_container(name, camera, config):
    """Run the driver and optional cloud pipeline in one process for zero-copy."""
    driver = _driver_node(name, camera, config)
    if not config.get("pointcloud", {}).get("publish", True):
        return ComposableNodeContainer(
            name=f"{name}_container",
            namespace="",
            package="rclcpp_components",
            executable="component_container",
            composable_node_descriptions=[driver],
            output="screen",
        )

    published = f"/{name}/depth/color/points"
    voxel = config.get("voxel_grid", {})
    enabled = bool(voxel.get("enable", False))
    # With the voxel grid on, the cloud builder feeds it instead of the world.
    cloud_topic = f"/{name}/depth/color/{RAW_CLOUD_SUFFIX}" if enabled else published

    nodes = [driver, _cloud_node(name, cloud_topic)]
    if enabled:
        nodes.append(_voxel_node(name, voxel, cloud_topic, published))
    return ComposableNodeContainer(
        name=f"{name}_container",
        namespace="",
        package="rclcpp_components",
        executable="component_container",
        composable_node_descriptions=nodes,
        output="screen",
    )


def _launch_setup(context):
    """Start one container per camera that is both configured and calibrated."""
    config = _read_yaml(LaunchConfiguration("config_file").perform(context))
    sources = config["sources"]
    cameras_file = sources["cameras_file"]
    calibration_file = sources["calibration_file"]

    configured = _read_yaml(cameras_file)["cameras"]
    extrinsics = config.get("extrinsics", {})
    shared_eye_in_hand = extrinsics.get("shared_eye_in_hand") or {}
    calibrated = _calibrated_camera_names(calibration_file, shared_eye_in_hand)

    names = config.get("cameras") or sorted(configured)
    unknown = [name for name in names if name not in configured]
    if unknown:
        raise RuntimeError(f"Cameras not present in {cameras_file}: {unknown}")

    # A cloud is only useful in a frame something anchors to the robot, so a
    # camera without an extrinsic is skipped rather than published adrift.
    selected = [name for name in names if name in calibrated]
    skipped = [name for name in names if name not in calibrated]
    if skipped:
        print(f"[cameras.launch.py] skipping uncalibrated cameras: {sorted(skipped)}")
    if not selected:
        raise RuntimeError(
            f"No camera in {cameras_file} has an extrinsic in {calibration_file}"
        )

    overrides = config.get("per_camera") or {}
    containers = []
    for name in selected:
        camera_config = _merge(config, overrides.get(name, {}))
        publish_cloud = camera_config.get("pointcloud", {}).get("publish", True)
        if publish_cloud:
            voxel = camera_config.get("voxel_grid", {})
            detail = (
                f"voxel {voxel['leaf_size']} m"
                if voxel.get("enable")
                else "no voxel grid"
            )
            print(
                f"[cameras.launch.py] {name}: /{name}/depth/color/points "
                f"in {name}_color_optical_frame ({detail})"
            )
        else:
            print(f"[cameras.launch.py] {name}: point cloud disabled")
        containers.append(_camera_container(name, configured[name], camera_config))

    if extrinsics.get("publish", True):
        containers.extend(
            _extrinsic_tf_nodes(
                calibration_file, configured, selected, shared_eye_in_hand
            )
        )
    return containers


def generate_launch_description():
    """Expose only the config file; everything else is set inside it."""
    default_config = os.path.join(
        get_package_share_directory(PACKAGE_NAME), "config", "bringup.yaml"
    )
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "config_file",
                default_value=default_config,
                description="YAML file containing all bring-up parameters",
            ),
            OpaqueFunction(function=_launch_setup),
        ]
    )
