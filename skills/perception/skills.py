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
        dims = np.asarray(obj.dimensions, dtype=float)
        if dims.shape != (3,) or not np.all(np.isfinite(dims) & (dims > 0)):
            raise ValidationError("物体尺寸必须是三个有限正数", object_id=oid)
        dims = dims.copy()
        if context is not None:
            context.set(f"dimensions.{oid}", dims)
            context.set(f"volume.{oid}", float(np.prod(dims)))
        return {
            "found": True, "object_id": oid, "dimensions_m": dims,
            "max_dimension_m": float(dims.max()), "min_dimension_m": float(dims.min()),
            "volume_m3": float(np.prod(dims)),
            "semantic_label": obj.semantic_label, "source": obj.source if obj.source else source,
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
