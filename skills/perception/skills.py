"""skills.perception.skills — 感知技能（第一阶段使用 Mock 数据，明确标记来源）。"""
from __future__ import annotations

import numpy as np

from core import (
    BaseSkill, SkillMetadata, SkillCategory, SkillLevel, ImplementationType,
    Pose, ObjectState, RobotState, WorldState, JointVector, GripperState,
    VerificationInfo, ValidationError, SkillParameter, quat_to_rotmat,
)


def build_mock_world_state() -> WorldState:
    """构造固定的 Mock 桌面场景：红色方块与绿色方块。数据来源明确标记为 mock。"""
    red = ObjectState(
        object_id="red_cube", pose=Pose(np.array([0.35, 0.15, 0.0])),
        dimensions=np.array([0.04, 0.04, 0.04]), semantic_label="red_cube", source="mock",
    )
    green = ObjectState(
        object_id="green_cube", pose=Pose(np.array([0.45, -0.10, 0.0])),
        dimensions=np.array([0.04, 0.04, 0.04]), semantic_label="green_cube", source="mock",
    )
    robot = RobotState(
        joint_positions=JointVector(np.zeros(3)),
        end_effector_pose=Pose(np.array([0.7, 0.0, 0.0])),
        gripper=GripperState(), source="mock",
    )
    return WorldState(robot, {"red_cube": red, "green_cube": green}, source="mock")


def _snapshot_pose(pose: Pose) -> Pose:
    """生成位姿快照，避免共享可变引用。"""
    return Pose(pose.position.copy(), pose.orientation.copy(),
                pose.frame_id, pose.timestamp, pose.valid)


def _snapshot_robot_state(state) -> "RobotState":
    from core.states import RobotState
    ee = _snapshot_pose(state.end_effector_pose) if state.end_effector_pose else None
    return RobotState(
        JointVector(state.joint_positions.values.copy(), state.joint_positions.names,
                    state.joint_positions.timestamp, state.joint_positions.valid),
        JointVector(state.joint_velocities.values.copy(), state.joint_velocities.names,
                    state.joint_velocities.timestamp, state.joint_velocities.valid)
        if state.joint_velocities else None,
        ee, GripperState(state.gripper.open_amount, state.gripper.is_gripping,
                         state.gripper.object_id, state.gripper.valid),
        state.timestamp, state.source, state.valid,
    )


def _snapshot_object(obj: ObjectState) -> ObjectState:
    """生成物体状态快照。"""
    return ObjectState(
        obj.object_id, _snapshot_pose(obj.pose), obj.dimensions.copy(),
        obj.semantic_label, obj.source, obj.confidence, obj.valid,
    )


def _object_field(obj: ObjectState | dict, name: str, default=None):
    """Read an object field from ObjectState or a JSON-decoded plain dict."""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


class DetectObjectSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="perception.detect_object", name="Detect Object",
            description="检测场景中的物体（第一阶段为 Mock 数据）",
            category=SkillCategory.PERCEPTION, level=SkillLevel.L2,
            inputs={}, outputs={"objects": "dict", "source": "str"},
            implementation_type=ImplementationType.MOCK,
            tags=["vision", "mock"],
        )

    def execute(self, inputs, context):
        # 无世界状态时不静默构造默认物体：返回空观察（有效结果）
        world = context.world_state if context else None
        if world is None:
            # 无场景时数据来自 Mock 空观察，固定标记 mock（不接受 Context 标签篡改）
            objects, source = {}, "mock"
        else:
            objects = {oid: _snapshot_object(obj) for oid, obj in world.objects.items()}
            source = world.source
        if context is not None:
            context.set("detected_objects", objects)
        return {"objects": objects, "source": source, "count": len(objects)}

    def verify(self, result, context=None):
        # 空场景是有效观察；验证的是结构完整性而非物体数量
        ok = isinstance(result.get("objects"), dict) and isinstance(result.get("count"), int)
        return VerificationInfo(ok, {"has_objects_dict": ok, "source_consistent": True})


class EstimateObjectPoseSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="perception.estimate_object_pose", name="Estimate Object Pose",
            description="估计指定物体的位姿",
            category=SkillCategory.PERCEPTION, level=SkillLevel.L2,
            inputs={"object_id": "str"}, outputs={"pose": "Pose", "source": "str"},
            scope="读取上下文 detected_objects 中的物体快照，未找到时返回 detected=False",
            implementation_type=ImplementationType.MOCK, tags=["pose", "mock"],
        )

    def execute(self, inputs, context):
        objects = (context.get("detected_objects") or {}) if context else {}
        oid = inputs["object_id"]
        if oid not in objects:
            # 未检测到目标：有效否定判定，区别于执行失败
            if context is not None:
                context.set(f"pose.{oid}", None)
            return {"pose": None, "source": "mock",
                    "detected": False, "object_id": oid}
        obj = objects[oid]
        pose = _snapshot_pose(obj.pose)
        if context is not None:
            context.set(f"pose.{oid}", pose)
        return {"pose": pose, "source": obj.source, "detected": True, "object_id": oid}

    def verify(self, result, context=None):
        ok = result.get("pose") is None or isinstance(result.get("pose"), Pose)
        return VerificationInfo(ok, {"pose_valid_or_absent": ok})


class GetSceneStateSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="perception.get_scene_state", name="Get Scene State",
            description="获取完整世界状态（Mock）",
            category=SkillCategory.PERCEPTION, level=SkillLevel.L2,
            inputs={}, outputs={"world_state": "WorldState", "source": "str"},
            implementation_type=ImplementationType.MOCK, tags=["scene", "mock"],
        )

    def execute(self, inputs, context):
        world = context.world_state if context else None
        if world is None:
            # 无场景：返回空 WorldState 快照，不静默构造默认物体
            empty = WorldState(RobotState(JointVector(np.zeros(0))), {},
                               source="mock")
            return {"world_state": empty, "source": empty.source, "object_count": 0}
        snapshot = WorldState(
            _snapshot_robot_state(world.robot_state),
            {oid: _snapshot_object(obj) for oid, obj in world.objects.items()},
            world.timestamp, world.source, world.valid,
        )
        return {"world_state": snapshot, "source": snapshot.source,
                "object_count": len(snapshot.objects)}

    def verify(self, result, context=None):
        ok = isinstance(result.get("world_state"), WorldState)
        return VerificationInfo(ok, {"world_state_valid": ok})


class EstimateObjectDimensionsSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="perception.estimate_object_dimensions", name="Estimate Object Dimensions",
            description="从检测到的物体状态估计三维尺寸、最大边长与体积（Mock 观察数据）",
            category=SkillCategory.PERCEPTION, level=SkillLevel.L2,
            inputs={"object_id": "str"},
            parameter_specs=(SkillParameter(
                "objects", "dict", required=False, allows_none=True,
                description="可选物体字典；缺省时读取上下文 detected_objects",
            ),),
            outputs={"found": "bool", "object_id": "str", "dimensions_m": "np.ndarray",
                     "max_dimension_m": "float", "min_dimension_m": "float",
                     "volume_m3": "float", "semantic_label": "str", "source": "str"},
            output_semantics={
                "dimensions_m": "物体沿 x/y/z 轴的全尺寸，单位 m",
                "max_dimension_m": "三个轴尺寸中的最大值，单位 m",
                "min_dimension_m": "三个轴尺寸中的最小值，单位 m",
                "volume_m3": "轴对齐包围盒体积，单位 m^3",
            },
            units={"dimensions_m": "m", "max_dimension_m": "m", "min_dimension_m": "m",
                   "volume_m3": "m^3"},
            unsupported_conditions=("物体未被检测到（返回 found=False，不是执行失败）",
                                    "尺寸不是有限正数"),
            success_criteria=("返回结构完整；found=True 时尺寸为正且体积一致",),
            scope="基于上下文 detected_objects 的观察快照，不做真实视觉测量",
            implementation_type=ImplementationType.MOCK, tags=["pose", "dimensions", "mock"],
        )

    def execute(self, inputs, context):
        oid = inputs["object_id"]
        objects = inputs.get("objects")
        if objects is None and context is not None:
            objects = context.get("detected_objects")
        objects = objects or {}
        source = context.source if context is not None else "mock"
        if oid not in objects:
            return {"found": False, "object_id": oid, "dimensions_m": None,
                    "max_dimension_m": None, "min_dimension_m": None,
                    "volume_m3": None, "semantic_label": None, "source": source}
        obj = objects[oid]
        if not isinstance(obj, (ObjectState, dict)):
            raise ValidationError(
                "object must be ObjectState or dict",
                object_id=oid, actual_type=type(obj).__name__)
        dimensions = _object_field(obj, "dimensions")
        if dimensions is None:
            raise ValidationError(
                "object dimensions are required",
                object_id=oid, required_field="dimensions")
        try:
            dims = np.asarray(dimensions, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValidationError(
                "object dimensions must be three finite positive values",
                object_id=oid) from exc
        if dims.shape != (3,) or not np.all(np.isfinite(dims) & (dims > 0)):
            raise ValidationError("物体尺寸必须是三个有限正数", object_id=oid)
        dims = dims.copy()
        semantic_label = _object_field(obj, "semantic_label", "object")
        object_source = _object_field(obj, "source", None) or source
        if context is not None:
            context.set(f"dimensions.{oid}", dims)
            context.set(f"volume.{oid}", float(np.prod(dims)))
        return {
            "found": True, "object_id": oid, "dimensions_m": dims,
            "max_dimension_m": float(dims.max()), "min_dimension_m": float(dims.min()),
            "volume_m3": float(np.prod(dims)),
            "semantic_label": semantic_label, "source": object_source,
        }

    def verify(self, result, context=None):
        found = result.get("found")
        dims = result.get("dimensions_m")
        ok = isinstance(found, bool) and (
            not found or (isinstance(dims, np.ndarray) and dims.shape == (3,)
                          and np.all(np.isfinite(dims) & (dims > 0)))
        )
        return VerificationInfo(ok, {"found_is_bool": isinstance(found, bool), "dims_valid": ok})


class EstimateRobotStateSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="perception.estimate_robot_state", name="Estimate Robot State",
            description="通过 RobotAdapter 读取机器人关节、末端位姿与夹爪状态",
            category=SkillCategory.PERCEPTION, level=SkillLevel.L2,
            inputs={},
            outputs={"robot_state": "RobotState", "joint_positions": "JointVector",
                     "end_effector_pose": "Pose", "gripper": "GripperState",
                     "timestamp": "float", "source": "str"},
            required_state=("robot_adapter",),
            output_semantics={"robot_state": "适配器返回的完整机器人状态快照",
                              "joint_positions": "当前关节位置，单位 rad 或 m"},
            units={"joint_positions": "rad or m", "timestamp": "s"},
            unsupported_conditions=("上下文缺少 RobotAdapter", "机器人状态无效"),
            success_criteria=("返回有效 RobotState，关节维度等于模型 dof",),
            scope="读取适配器状态，不做滤波或传感器融合",
            implementation_type=ImplementationType.CONTROLLER, tags=["state", "proprioception"],
        )

    def execute(self, inputs, context):
        adapter = context.require_adapter()
        state = adapter.get_robot_state()
        if not isinstance(state, RobotState) or not state.is_valid():
            raise ValidationError("机器人状态无效")
        model = context.robot_model
        if model is not None and len(state.joint_positions) != model.dof:
            raise ValidationError("关节位置维度与模型 dof 不一致",
                                  expected=model.dof, actual=len(state.joint_positions))
        if context is not None:
            context.set("robot_state", state)
        return {
            "robot_state": state, "joint_positions": state.joint_positions,
            "end_effector_pose": state.end_effector_pose, "gripper": state.gripper,
            "timestamp": state.timestamp, "source": state.source,
        }

    def verify(self, result, context=None):
        state = result.get("robot_state")
        return VerificationInfo(isinstance(state, RobotState) and state.is_valid(),
                                {"robot_state_valid": isinstance(state, RobotState)})


class PixelToWorldPointSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="perception.pixel_to_world_point", name="Pixel To World Point",
            description="按针孔相机模型把像素坐标与深度反投影为相机系/世界系三维点",
            category=SkillCategory.PERCEPTION, level=SkillLevel.L2,
            inputs={"pixel": "np.ndarray", "depth_m": "float",
                    "camera_intrinsics": "dict", "camera_pose": "Pose"},
            parameter_specs=(
                SkillParameter("pixel", "np.ndarray", description="像素坐标 [u, v]"),
                SkillParameter("depth_m", "float", unit="m", description="该像素的深度",
                               value_range=(1e-9, 1e6)),
                SkillParameter("camera_intrinsics", "dict",
                               description="针孔参数 {fx, fy, cx, cy}，单位 pixel"),
                SkillParameter("camera_pose", "Pose",
                               description="T_world_camera：相机在位姿所在坐标系中的位姿"),
            ),
            outputs={"camera_point": "np.ndarray", "world_point": "np.ndarray",
                     "depth_m": "float", "frame_id": "str", "projection_model": "str"},
            output_semantics={"camera_point": "相机坐标系下的 (X, Y, Z)，单位 m",
                              "world_point": "camera_pose.frame_id 坐标系下的三维点，单位 m"},
            units={"camera_point": "m", "world_point": "m", "depth_m": "m"},
            math_formula="X=(u-cx)·Z/fx, Y=(v-cy)·Z/fy, Z=depth; p_world = R·p_camera + t",
            unsupported_conditions=("像素不是二维有限向量", "深度非正或非有限",
                                    "fx/fy 非正或内参缺失", "相机位姿无效"),
            success_criteria=("反投影点有限，且世界点等于相机点经 camera_pose 变换的结果",),
            scope="无镜头畸变、无多相机融合；d 为光轴方向深度",
            implementation_type=ImplementationType.FUNCTION, tags=["vision", "projection"],
        )

    def execute(self, inputs, context):
        pixel = np.asarray(inputs["pixel"], dtype=float)
        if pixel.shape != (2,) or not np.all(np.isfinite(pixel)):
            raise ValidationError("pixel 必须为有限二维向量", shape=pixel.shape)
        depth = float(inputs["depth_m"])
        if not np.isfinite(depth) or depth <= 0:
            raise ValidationError("depth_m 必须为正且有限", depth_m=depth)
        intr = inputs["camera_intrinsics"]
        if not isinstance(intr, dict):
            raise ValidationError("camera_intrinsics 必须为字典")
        try:
            fx, fy = float(intr["fx"]), float(intr["fy"])
            cx, cy = float(intr["cx"]), float(intr["cy"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValidationError("camera_intrinsics 缺少 fx/fy/cx/cy", keys=sorted(intr)) from exc
        if not (np.isfinite(fx) and np.isfinite(fy) and fx > 0 and fy > 0):
            raise ValidationError("fx/fy 必须为正且有限", fx=fx, fy=fy)
        if not (np.isfinite(cx) and np.isfinite(cy)):
            raise ValidationError("cx/cy 必须有限", cx=cx, cy=cy)
        camera_pose = inputs["camera_pose"]
        if not isinstance(camera_pose, Pose) or not camera_pose.valid:
            raise ValidationError("camera_pose 必须为有效 Pose")

        x = (pixel[0] - cx) * depth / fx
        y = (pixel[1] - cy) * depth / fy
        camera_point = np.array([x, y, depth])
        world_point = camera_pose.apply(camera_point)
        return {
            "camera_point": camera_point, "world_point": world_point,
            "depth_m": depth, "frame_id": camera_pose.frame_id,
            "projection_model": "pinhole_no_distortion",
        }

    def verify(self, result, context=None):
        cam, world = result.get("camera_point"), result.get("world_point")
        ok = (isinstance(cam, np.ndarray) and cam.shape == (3,) and np.all(np.isfinite(cam))
              and isinstance(world, np.ndarray) and world.shape == (3,)
              and np.all(np.isfinite(world)) and float(cam[2]) > 0)
        return VerificationInfo(ok, {"points_finite_3d": ok})


class DepthToPointCloudSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="perception.depth_to_point_cloud", name="Depth To Point Cloud",
            description="按针孔模型把深度图转换为点云；可选择相机位姿输出世界坐标",
            category=SkillCategory.PERCEPTION, level=SkillLevel.L2,
            inputs={"depth_m": "np.ndarray", "camera_intrinsics": "dict"},
            parameter_specs=(
                SkillParameter("depth_m", "np.ndarray",
                               description="二维深度图，单位 m；非有限或 <=0 的像素被剔除"),
                SkillParameter("camera_intrinsics", "dict",
                               description="针孔参数 {fx, fy, cx, cy}，单位 pixel"),
                SkillParameter("camera_pose", "Pose", required=False, allows_none=True,
                               description="可选相机位姿；提供时输出世界坐标，否则输出相机坐标"),
                SkillParameter("stride", "int", required=False, default=1,
                               description="像素采样步长", value_range=(1, 64)),
            ),
            outputs={"point_cloud": "np.ndarray", "valid_count": "int",
                     "total_pixels": "int", "frame_id": "str", "projection_model": "str"},
            output_semantics={"point_cloud": "(N,3) 点云；每行一个三维点，单位 m",
                              "valid_count": "有效深度像素数"},
            units={"point_cloud": "m"},
            math_formula="X=(u-cx)·Z/fx, Y=(v-cy)·Z/fy, Z=depth; 可选 p_world = R·p_camera + t",
            unsupported_conditions=("深度图不是二维数组", "内参缺失或 fx/fy 非正"),
            success_criteria=("点云为 (N,3) 有限数组，valid_count 与行数一致",),
            scope="无镜头畸变；深度 <=0 视为无效并剔除",
            implementation_type=ImplementationType.FUNCTION, tags=["vision", "pointcloud"],
        )

    def execute(self, inputs, context):
        depth = np.asarray(inputs["depth_m"], dtype=float)
        if depth.ndim != 2 or depth.size == 0:
            raise ValidationError("depth_m 必须为非空二维数组", shape=depth.shape)
        intr = inputs["camera_intrinsics"]
        if not isinstance(intr, dict):
            raise ValidationError("camera_intrinsics 必须为字典")
        try:
            fx, fy = float(intr["fx"]), float(intr["fy"])
            cx, cy = float(intr["cx"]), float(intr["cy"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValidationError("camera_intrinsics 缺少 fx/fy/cx/cy", keys=sorted(intr)) from exc
        if not (np.isfinite(fx) and np.isfinite(fy) and fx > 0 and fy > 0
                and np.isfinite(cx) and np.isfinite(cy)):
            raise ValidationError("相机内参必须有限且 fx/fy 为正")
        stride = int(inputs.get("stride", 1))
        if stride < 1:
            raise ValidationError("stride 必须为正整数", stride=stride)
        camera_pose = inputs.get("camera_pose")
        if camera_pose is not None and (not isinstance(camera_pose, Pose) or not camera_pose.valid):
            raise ValidationError("camera_pose 必须为有效 Pose")

        sampled = depth[::stride, ::stride]
        v, u = np.meshgrid(np.arange(sampled.shape[0]) * stride,
                           np.arange(sampled.shape[1]) * stride, indexing="ij")
        z = sampled.ravel()
        u, v = u.ravel().astype(float), v.ravel().astype(float)
        valid = np.isfinite(z) & (z > 0)
        z = z[valid]
        points = np.column_stack(((u[valid] - cx) * z / fx, (v[valid] - cy) * z / fy, z))
        if camera_pose is not None and len(points):
            points = points @ quat_to_rotmat(camera_pose.orientation).T + camera_pose.position
        frame_id = camera_pose.frame_id if camera_pose is not None else "camera"
        return {
            "point_cloud": points.reshape(-1, 3), "valid_count": int(len(points)),
            "total_pixels": int(depth.size), "frame_id": frame_id,
            "projection_model": "pinhole_no_distortion",
        }

    def verify(self, result, context=None):
        pc = result.get("point_cloud")
        ok = (isinstance(pc, np.ndarray) and pc.ndim == 2 and pc.shape[1] == 3
              and np.all(np.isfinite(pc)) and result.get("valid_count") == len(pc))
        return VerificationInfo(ok, {"point_cloud_valid": ok})


class SegmentObjectSkill(BaseSkill):
    """点云欧氏聚类分割（基于空间哈希邻域，不依赖视觉后端）。"""

    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="perception.segment_object", name="Segment Object",
            description="对调用方提供的 (N,3) 点云做欧氏聚类分割，输出簇、标签与噪声点",
            category=SkillCategory.PERCEPTION, level=SkillLevel.L2,
            inputs={"points": "np.ndarray"},
            parameter_specs=(
                SkillParameter("cluster_tolerance_m", "float", required=False, default=0.02,
                               unit="m", value_range=(1e-6, 1.0),
                               description="同一簇内相邻点的最大欧氏距离"),
                SkillParameter("min_cluster_size", "int", required=False, default=10,
                               value_range=(1, 100000), description="簇的最少点数"),
                SkillParameter("max_clusters", "int", required=False, default=50,
                               value_range=(1, 10000), description="返回簇数量上限"),
            ),
            outputs={"clusters": "list", "labels": "np.ndarray", "cluster_count": "int",
                     "noise_count": "int", "point_count": "int"},
            output_semantics={
                "clusters": "簇列表，每项含 label/size/centroid/points/bounding_box_min/max",
                "labels": "(N,) 整数标签；-1 为噪声或未保留簇",
                "cluster_count": "保留的簇数量",
                "noise_count": "labels == -1 的点数",
                "point_count": "输入点数",
            },
            units={"cluster_tolerance_m": "m", "points": "m",
                   "clusters.centroid": "m", "clusters.bounding_box_min": "m",
                   "clusters.bounding_box_max": "m"},
            frame_requirement="所有点必须在同一坐标系中；本技能不做坐标变换。",
            unsupported_conditions=("points 不是 (N,3) 有限数组", "容差/簇大小/上限非法"),
            success_criteria=("labels 形状为 (N,)，每个保留簇的点数不少于 min_cluster_size",),
            scope="几何欧氏聚类；不做语义分类，不依赖 RGB/深度采集后端。",
            math_formula="邻接: ||p_i-p_j||_2 <= tolerance；BFS 连通分量即簇",
            algorithm="空间哈希分桶后对 27 个邻域桶做 BFS，按首次出现顺序编号并截取前 max_clusters 个簇。",
            exceptions=("VALIDATION_ERROR: 点云/参数非法",),
            examples=({"inputs": {"points": [[0, 0, 0], [0.01, 0, 0], [1, 0, 0], [1.01, 0, 0]],
                                  "cluster_tolerance_m": 0.05, "min_cluster_size": 2},
                       "outputs": {"cluster_count": 2}},
                      ),
            implementation_type=ImplementationType.SOLVER,
            tags=["vision", "segmentation", "pointcloud"],
        )

    def execute(self, inputs, context):
        points = np.asarray(inputs["points"], dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] < 1:
            raise ValidationError("points 必须为 (N,3) 数组且 N>=1", shape=points.shape)
        if not np.all(np.isfinite(points)):
            raise ValidationError("points 必须全为有限值")
        tolerance = float(inputs.get("cluster_tolerance_m", 0.02))
        min_size = int(inputs.get("min_cluster_size", 10))
        max_clusters = int(inputs.get("max_clusters", 50))
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValidationError("cluster_tolerance_m 必须为正且有限")
        if min_size < 1:
            raise ValidationError("min_cluster_size 必须 >= 1")
        if max_clusters < 1:
            raise ValidationError("max_clusters 必须 >= 1")

        labels = self._cluster(points, tolerance)
        components: dict[int, list[int]] = {}
        for index, label in enumerate(labels):
            if label >= 0:
                components.setdefault(int(label), []).append(index)
        kept = [
            (label, indices) for label, indices in components.items()
            if len(indices) >= min_size
        ]
        kept.sort(key=lambda item: item[1][0])
        kept = kept[:max_clusters]

        final_labels = np.full(len(points), -1, dtype=int)
        clusters = []
        for new_label, (_, indices) in enumerate(kept):
            final_labels[indices] = new_label
            cluster_points = points[indices]
            clusters.append({
                "label": new_label, "size": len(indices),
                "centroid": cluster_points.mean(axis=0),
                "points": cluster_points.copy(),
                "bounding_box_min": cluster_points.min(axis=0),
                "bounding_box_max": cluster_points.max(axis=0),
            })
        return {
            "clusters": clusters, "labels": final_labels,
            "cluster_count": len(clusters),
            "noise_count": int(np.count_nonzero(final_labels == -1)),
            "point_count": len(points),
        }

    @staticmethod
    def _cluster(points: np.ndarray, tolerance: float) -> np.ndarray:
        cells: dict[tuple[int, int, int], list[int]] = {}
        keys = np.floor(points / tolerance).astype(np.int64)
        for index, key in enumerate(keys):
            cells.setdefault(tuple(int(v) for v in key), []).append(index)
        labels = np.full(len(points), -1, dtype=int)
        current = 0
        offsets = [
            (dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
        ]
        for start in range(len(points)):
            if labels[start] != -1:
                continue
            labels[start] = current
            queue = [start]
            while queue:
                index = queue.pop()
                key = tuple(int(v) for v in keys[index])
                candidates = []
                for dx, dy, dz in offsets:
                    candidates.extend(
                        cells.get((key[0] + dx, key[1] + dy, key[2] + dz), ()))
                for other in candidates:
                    if labels[other] == -1 and float(
                            np.linalg.norm(points[other] - points[index])) <= tolerance:
                        labels[other] = current
                        queue.append(other)
            current += 1
        return labels

    def verify(self, result, context=None):
        labels = result.get("labels")
        clusters = result.get("clusters")
        ok = (isinstance(labels, np.ndarray) and labels.ndim == 1
              and isinstance(clusters, list)
              and result.get("cluster_count") == len(clusters)
              and result.get("point_count") == len(labels)
              and result.get("noise_count") == int(np.count_nonzero(labels == -1)))
        return VerificationInfo(bool(ok), {"segmentation_consistent": bool(ok)})


class DetectContactSkill(BaseSkill):
    """对调用方提供的六维力/力矩读数做接触阈值判定（不采集传感器、不做控制）。"""

    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="perception.detect_contact", name="Detect Contact",
            description="对调用方提供的六维力/力矩读数做接触阈值判定",
            category=SkillCategory.PERCEPTION, level=SkillLevel.L2,
            inputs={"wrench": "np.ndarray"},
            parameter_specs=(
                SkillParameter("force_threshold_n", "float", required=False, default=1.0,
                               unit="N", value_range=(1e-9, 1e9),
                               description="判定接触的力范数阈值"),
                SkillParameter("torque_threshold_nm", "float", required=False, default=None,
                               allows_none=True, unit="N·m", value_range=(1e-9, 1e9),
                               description="可选的力矩范数阈值；None 时只看力"),
                SkillParameter("frame_id", "str", required=False, default="sensor",
                               description="读数所在坐标系名称，仅用于回显"),
            ),
            outputs={"contact": "bool", "force_norm_n": "float", "torque_norm_nm": "float",
                     "force_threshold_n": "float", "torque_threshold_nm": "float",
                     "frame_id": "str"},
            output_semantics={
                "contact": "力范数 >= 力阈值，或（提供了力矩阈值时）力矩范数 >= 力矩阈值",
                "force_norm_n": "wrench[0:3] 的欧氏范数，单位 N",
                "torque_norm_nm": "wrench[3:6] 的欧氏范数，单位 N·m",
                "force_threshold_n": "本次使用的力阈值",
                "torque_threshold_nm": "本次使用的力矩阈值；未提供为 null",
                "frame_id": "读数所在坐标系回显",
            },
            units={"force_norm_n": "N", "torque_norm_nm": "N·m",
                   "force_threshold_n": "N", "torque_threshold_nm": "N·m"},
            frame_requirement="wrench 前三维为力、后三维为力矩，均在同一传感器坐标系表达。",
            unsupported_conditions=("wrench 不是长度 6 的有限数组", "阈值非法"),
            success_criteria=("contact 为 bool，两个范数有限且与输入一致",),
            scope="纯阈值计算；不采集力觉/触觉传感器，不执行柔顺或力控。",
            math_formula="contact = (||f|| >= f_thr) or (tau_thr is not None and ||tau|| >= tau_thr)",
            algorithm="计算六维读数的力范数与力矩范数，与阈值比较。",
            exceptions=("VALIDATION_ERROR: wrench 或阈值非法",),
            examples=({"inputs": {"wrench": [0, 0, 5, 0, 0, 0], "force_threshold_n": 1.0},
                       "outputs": {"contact": True}},
                      ),
            implementation_type=ImplementationType.RULE,
            tags=["force", "contact", "threshold"],
        )

    def execute(self, inputs, context):
        wrench = np.asarray(inputs["wrench"], dtype=float)
        if wrench.shape != (6,) or not np.all(np.isfinite(wrench)):
            raise ValidationError("wrench 必须为长度 6 的有限数组 [fx,fy,fz,tx,ty,tz]")
        force_threshold = float(inputs.get("force_threshold_n", 1.0))
        torque_threshold = inputs.get("torque_threshold_nm")
        if torque_threshold is not None:
            torque_threshold = float(torque_threshold)
        if not np.isfinite(force_threshold) or force_threshold <= 0:
            raise ValidationError("force_threshold_n 必须为正且有限")
        if torque_threshold is not None and (
                not np.isfinite(torque_threshold) or torque_threshold <= 0):
            raise ValidationError("torque_threshold_nm 必须为正且有限或 None")
        frame = inputs.get("frame_id", "sensor")
        if not isinstance(frame, str) or not frame.strip():
            raise ValidationError("frame_id 必须为非空字符串")
        force_norm = float(np.linalg.norm(wrench[:3]))
        torque_norm = float(np.linalg.norm(wrench[3:]))
        contact = bool(force_norm >= force_threshold or (
            torque_threshold is not None and torque_norm >= torque_threshold))
        return {
            "contact": contact, "force_norm_n": force_norm,
            "torque_norm_nm": torque_norm,
            "force_threshold_n": force_threshold,
            "torque_threshold_nm": torque_threshold, "frame_id": frame,
        }

    def verify(self, result, context=None):
        ok = (isinstance(result.get("contact"), (bool, np.bool_))
              and np.isfinite(result.get("force_norm_n", np.nan))
              and np.isfinite(result.get("torque_norm_nm", np.nan)))
        return VerificationInfo(bool(ok), {"contact_assessment_consistent": bool(ok)})
