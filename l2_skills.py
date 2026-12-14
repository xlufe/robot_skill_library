"""Robot Skill Library | 39 个 L2 原子技能的 Python 实现

代码基线为 wait 分支的 fa283df。按技能注册表中的 level 和 category 分组。
在库根目录执行 python l2_skills.py 可查看本索引。类定义和 execute 两列均为本文件行号。
使用 Python 3.10+、NumPy、PyYAML，以及库内的 core 和 common 模块。

序号   类定义   execute   技能 ID                                 功能

感知  /  perception  ·  9 项
 01     155      167     perception.detect_object                 物体检测与场景快照（Mock）
 02     190      202     perception.estimate_object_pose          查询目标物体位姿
 03     226      237     perception.get_scene_state               读取世界状态快照（Mock）
 04     261      291     perception.estimate_object_dimensions    估计物体尺寸和体积
 05     347      368     perception.estimate_robot_state          读取关节、末端和夹爪状态
 06     395      426     perception.pixel_to_world_point          像素与深度反投影到三维点
 07     471      501     perception.depth_to_point_cloud          深度图转点云
 08     551      597     perception.segment_object                点云欧氏聚类分割
 09     690      737     perception.detect_contact                力与力矩阈值接触判定

决策  /  decision  ·  4 项
 10     838      849     decision.select_target_object            按语义标签或排序选择目标
 11     879      898     decision.select_grasp_strategy           按尺寸选择单臂抓取策略
 12     926      955     decision.select_skill                    按任务描述检索和排序技能
 13    1021     1045     decision.decide_recovery_action          选择重试、重新规划或终止

规划  /  planning  ·  8 项
 14    1126     1155     planning.compute_grasp_pose              计算平面抓取位姿
 15    1205     1225     planning.solve_constrained_ik            带关节限位的平面位置逆解
 16    1277     1299     planning.plan_trajectory                 五次多项式关节轨迹规划
 17    1400     1412     planning.compute_lift_pose               计算沿 Z 轴抬升的目标位姿
 18    1439     1479     planning.compute_target_pose             将物体局部偏移换算为目标位姿
 19    1519     1553     planning.compute_placement_pose          计算台面放置或堆叠位姿
 20    1613     1652     planning.plan_cartesian_trajectory       笛卡尔位置与四元数姿态插值
 21    1733     1789     planning.check_collision                 物体包围盒和末端球体碰撞检查

执行  /  execution  ·  7 项
 22    1852     2131     execution.move_to_pose                   运动到目标位姿并用正运动学验证
 23    2258     2312     execution.execute_trajectory             执行关节或笛卡尔轨迹并验证终点
 24    2466     2481     execution.grasp                          抓取并确认持有指定物体
 25    2505     2532     execution.place                          验证物体位置并释放
 26    2624     2672     execution.move_to_joints                 执行关节目标并核验实际关节位置
 27    2731     2747     execution.open_gripper                   张开夹爪并读取释放状态
 28    2773     2796     execution.close_gripper                  闭合夹爪并读取抓取状态

反馈  /  feedback  ·  11 项
 29    2847     2859     feedback.verify_grasp                    验证夹持关系与物体位置
 30    2885     2907     feedback.verify_placement                验证三维或平面放置误差
 31    2955     2979     feedback.verify_stack                    验证堆叠对中、重叠和间隙
 32    3047     3060     feedback.verify_lift                     验证持续持有和实际抬升高度
 33    3086     3098     feedback.diagnose_failure                诊断失败原因并给出建议
 34    3124     3149     feedback.compare_scene_changes           比较物体增减与移动
 35    3197     3226     feedback.verify_target_pose              验证位置与姿态误差
 36    3265     3288     feedback.evaluate_task_success           汇总必需检查项并判定任务结果
 37    3332     3357     feedback.detect_object_slippage          检查物体脱离或滑移
 38    3401     3463     feedback.detect_collision_event          识别新增、解除和持续的碰撞
 39    3516     3591     feedback.verify_insertion                验证插入同轴度、偏移和深度

调用示例

>>> import numpy as np
>>> from l2_skills import DetectContactSkill
>>> reading = np.array([0., 0., 5., 0., 0., 0.])
>>> result = DetectContactSkill().run({"wrench": reading, "force_threshold_n": 1.0})
>>> result.success, result.outputs["contact"]
(True, True)

执行入口 run() 由 core.BaseSkill 提供，负责输入校验、执行和结果验证。
文件末尾的 ALL_SKILL_CLASSES 可用于注册全部 L2 技能。依赖模型、场景或适配器的
技能需传入相应的 SkillContext。验证类技能的判定结果见 outputs 中的具体字段。
"""

from __future__ import annotations

import re

import numpy as np

from common.geometry.collision import collision_pairs, common_frame, end_effector_collisions
from common.kinematics import forward_kinematics, forward_kinematics_3d, inverse_kinematics
from core import (
    BaseSkill, ConfigurationError, GripperState, ImplementationType, JointVector,
    ObjectState, PlanningConstraints, Pose, RobotState, SkillCategory, SkillLevel,
    SkillMetadata, SkillParameter, Trajectory, ValidationError, VerificationInfo,
    WorldState, quat_conjugate, quat_multiply, quat_to_rotmat,
)


# ============================================================================
# region 感知 / perception · 9 项
# 读取场景和机器人状态，处理相机、点云和力矩数据。
# 源文件  skills/perception/skills.py
# ============================================================================

# region 感知辅助函数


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

# endregion


# region 01  物体检测与场景快照（Mock）  |  perception.detect_object
# 原实现  skills/perception/skills.py  第 67–95 行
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

# endregion


# region 02  查询目标物体位姿  |  perception.estimate_object_pose
# 原实现  skills/perception/skills.py  第 98–127 行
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

# endregion


# region 03  读取世界状态快照（Mock）  |  perception.get_scene_state
# 原实现  skills/perception/skills.py  第 130–158 行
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

# endregion


# region 04  估计物体尺寸和体积  |  perception.estimate_object_dimensions
# 原实现  skills/perception/skills.py  第 161–240 行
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

# endregion


# region 05  读取关节、末端和夹爪状态  |  perception.estimate_robot_state
# 原实现  skills/perception/skills.py  第 243–284 行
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

# endregion


# region 06  像素与深度反投影到三维点  |  perception.pixel_to_world_point
# 原实现  skills/perception/skills.py  第 287–356 行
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

# endregion


# region 07  深度图转点云  |  perception.depth_to_point_cloud
# 原实现  skills/perception/skills.py  第 359–432 行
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

# endregion


# region 08  点云欧氏聚类分割  |  perception.segment_object
# 原实现  skills/perception/skills.py  第 435–567 行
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

# endregion


# region 09  力与力矩阈值接触判定  |  perception.detect_contact
# 原实现  skills/perception/skills.py  第 570–648 行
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

# endregion

# endregion


# ============================================================================
# region 决策 / decision · 4 项
# 根据目标、物体属性和失败原因选择技能及后续动作。
# 源文件  skills/decision/skills.py
# ============================================================================

# region 决策辅助函数


def _query_tokens(text: str) -> set[str]:
    """与 MCP 检索一致的检索词：英文/数字词 + 中文双字 bigram。"""
    words = set(re.findall(r"[a-z0-9_]+", text))
    for phrase in re.findall(r"[一-鿿]{2,}", text):
        words.update(phrase[i:i + 2] for i in range(len(phrase) - 1))
    return {word for word in words if word}


def _score_metadata(meta, text: str, words: set[str]) -> tuple[int, list[str]]:
    skill_id, name = meta.skill_id.lower(), meta.name.lower()
    tags = [tag.lower() for tag in meta.tags]
    description, scope = (meta.description or "").lower(), (meta.scope or "").lower()
    score, matched = 0, []

    def hit(points: int, field: str) -> None:
        nonlocal score
        score += points
        matched.append(field)

    if text == skill_id:
        hit(100, "skill_id")
    elif text == name:
        hit(90, "name")
    elif text in tags:
        hit(85, "tags")
    else:
        if text and text in skill_id:
            hit(60, "skill_id")
        if text and text in name:
            hit(50, "name")
        if text and any(text in tag for tag in tags):
            hit(40, "tags")
        if text and text in description:
            hit(20, "description")
        if text and text in scope:
            hit(10, "scope")
    for word in words:
        if word in skill_id:
            hit(12, "skill_id")
        if word in name:
            hit(10, "name")
        if any(word in tag for tag in tags):
            hit(8, "tags")
        if word in description:
            hit(4, "description")
        if word in scope:
            hit(2, "scope")
    return score, list(dict.fromkeys(matched))

# endregion


# region 10  按语义标签或排序选择目标  |  decision.select_target_object
# 原实现  skills/decision/skills.py  第 14–48 行
class SelectTargetObjectSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="decision.select_target_object", name="Select Target Object",
            description="按语义标签或规则选择目标物体",
            category=SkillCategory.DECISION, level=SkillLevel.L2,
            inputs={"objects": "dict"}, outputs={"object_id": "str", "reason": "str"},
            implementation_type=ImplementationType.RULE, tags=["selection"],
        )

    def execute(self, inputs, context):
        objects = inputs["objects"]
        if not objects:
            raise ValidationError("物体列表为空")
        target_label = None
        if context is not None:
            target_label = context.get("target_label")
        if target_label is None:
            # 默认选择首个物体，规则确定可复现
            selected = sorted(objects.keys())[0]
            reason = "default_first_sorted"
        else:
            matches = [oid for oid, obj in objects.items() if obj.semantic_label == target_label]
            if not matches:
                raise ValidationError("未找到匹配语义标签的物体", target_label=target_label)
            selected = sorted(matches)[0]
            reason = "semantic_label_match"
        if context is not None:
            context.set("target_object_id", selected)
        return {"object_id": selected, "reason": reason}

    def verify(self, result, context=None):
        ok = bool(result.get("object_id"))
        return VerificationInfo(ok, {"has_target": ok})

# endregion


# region 11  按尺寸选择单臂抓取策略  |  decision.select_grasp_strategy
# 原实现  skills/decision/skills.py  第 51–91 行
class SelectGraspStrategySkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="decision.select_grasp_strategy", name="Select Grasp Strategy",
            description="按物体尺寸选择当前单臂模型可执行的抓取策略",
            category=SkillCategory.DECISION, level=SkillLevel.L2,
            inputs={"object_state": "ObjectState"}, outputs={"strategy": "str"},
            output_semantics={
                "strategy": "top_grasp（最大边 <= 0.06 m）或 side_grasp（<= 0.15 m）；"
                            "更大的物体需要双臂，当前明确不支持",
            },
            unsupported_conditions=("object_state 不是有效 ObjectState",
                                    "最大边 > 0.15 m，需要 two_hand_grasp（双臂未实现）"),
            success_criteria=("只返回 top_grasp 或 side_grasp",),
            scope="单臂平面抓取策略选择；不返回双臂策略，也不把 two_hand 改名伪装为单臂策略",
            implementation_type=ImplementationType.RULE, tags=["strategy"],
        )

    def execute(self, inputs, context):
        obj = inputs["object_state"]
        if not hasattr(obj, "dimensions") or not getattr(obj, "valid", False):
            raise ValidationError("object_state 必须为有效 ObjectState")
        max_dim = max(float(v) for v in obj.dimensions)
        if not np.isfinite(max_dim) or max_dim <= 0:
            raise ValidationError("物体尺寸必须为正且有限", max_dimension=max_dim)
        if max_dim <= 0.06:
            strategy = "top_grasp"
        elif max_dim <= 0.15:
            strategy = "side_grasp"
        else:
            raise ConfigurationError(
                "two_hand_grasp 需要双臂能力，当前单臂模型未实现；"
                "拒绝返回下游无法执行的策略",
                strategy="two_hand_grasp", max_dimension_m=max_dim,
                supported_strategies=["top_grasp", "side_grasp"])
        return {"strategy": strategy}

    def verify(self, result, context=None):
        ok = result.get("strategy") in ("top_grasp", "side_grasp")
        return VerificationInfo(ok, {"valid_single_arm_strategy": ok})

# endregion


# region 12  按任务描述检索和排序技能  |  decision.select_skill
# 原实现  skills/decision/skills.py  第 180–268 行
class SelectSkillSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="decision.select_skill", name="Select Skill",
            description="按任务描述从注册表检索候选技能，返回相关性最高的 skill_id",
            category=SkillCategory.DECISION, level=SkillLevel.L2,
            inputs={"task_description": "str"},
            parameter_specs=(
                SkillParameter("category", "str", required=False, allows_none=True,
                               description="可选能力域过滤（perception/decision/planning/execution/feedback/common）"),
                SkillParameter("level", "str", required=False, allows_none=True,
                               description="可选层级过滤（L1/L2/L3）"),
                SkillParameter("top_k", "int", required=False, default=5,
                               description="返回候选数量上限", value_range=(1, 20)),
            ),
            outputs={"skill_id": "str", "candidates": "list", "match_mode": "str",
                     "total": "int"},
            output_semantics={
                "skill_id": "最相关技能的 ID；无匹配时为 None（有效否定判定）",
                "candidates": "按相关性降序的候选列表，含 score 与 matched_fields",
            },
            required_state=("skill_executor",),
            unsupported_conditions=("任务描述为空", "未知 category 或 level", "无任何技能匹配"),
            success_criteria=("返回有序候选；match_mode=ranked 时 skill_id 为最高分候选",),
            scope="仅基于 skill_id/name/description/tags/scope 的规则打分，不做语义模型匹配",
            implementation_type=ImplementationType.RULE, tags=["selection", "retrieval"],
        )

    def execute(self, inputs, context):
        text = inputs["task_description"].strip().lower()
        if not text:
            raise ValidationError("task_description 不能为空")
        if context is None:
            raise ConfigurationError("select_skill 需要 ExecutionContext 以访问技能注册表")
        registry = context.require_executor().registry

        category = inputs.get("category")
        domain = None
        if category is not None:
            try:
                domain = SkillCategory(str(category).strip().lower())
            except ValueError as exc:
                raise ValidationError("未知 category", category=category) from exc
        level = inputs.get("level")
        wanted_level = None
        if level is not None:
            try:
                wanted_level = SkillLevel(str(level).strip().upper())
            except ValueError as exc:
                raise ValidationError("未知 level", level=level) from exc
        top_k = int(inputs.get("top_k", 5))
        if top_k < 1:
            raise ValidationError("top_k 必须为正整数", top_k=top_k)
        top_k = min(top_k, 20)

        words = _query_tokens(text)
        ranked = []
        for skill in registry.list_all():
            meta = skill.metadata
            if meta.skill_id == self.metadata.skill_id:
                continue
            if domain is not None and meta.category != domain:
                continue
            if wanted_level is not None and meta.level != wanted_level:
                continue
            score, fields = _score_metadata(meta, text, words)
            if score > 0:
                ranked.append((-score, meta.skill_id, {
                    "skill_id": meta.skill_id, "name": meta.name,
                    "level": meta.level.value, "category": meta.category.value,
                    "score": score, "matched_fields": fields,
                }))
        ranked.sort(key=lambda item: (item[0], item[1]))
        candidates = [item[2] for item in ranked[:top_k]]
        best = candidates[0]["skill_id"] if candidates else None
        if context is not None:
            context.set("selected_skill_id", best)
        return {
            "skill_id": best, "candidates": candidates,
            "match_mode": "ranked" if candidates else "no_match",
            "total": len(candidates),
        }

    def verify(self, result, context=None):
        cands, mode = result.get("candidates"), result.get("match_mode")
        ok = (isinstance(cands, list) and mode in ("ranked", "no_match")
              and ((mode == "no_match" and not cands) or (mode == "ranked" and bool(cands))))
        return VerificationInfo(ok, {"candidates_consistent": ok})

# endregion


# region 13  选择重试、重新规划或终止  |  decision.decide_recovery_action
# 原实现  skills/decision/skills.py  第 271–330 行
class DecideRecoveryActionSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="decision.decide_recovery_action", name="Decide Recovery Action",
            description="根据失败技能、错误信息与已尝试次数，规则化决定 retry / replan / abort",
            category=SkillCategory.DECISION, level=SkillLevel.L2,
            inputs={"failed_skill_id": "str", "error": "str"},
            parameter_specs=(
                SkillParameter("attempt", "int", required=False, default=0,
                               description="已重试次数（从 0 开始）", value_range=(0, 100)),
                SkillParameter("max_attempts", "int", required=False, default=2,
                               description="最大重试次数", value_range=(1, 100)),
            ),
            outputs={"action": "str", "reason": "str", "attempt": "int",
                     "max_attempts": "int", "retry_allowed": "bool",
                     "failed_skill_id": "str"},
            output_semantics={"action": "retry=原样重试；replan=调整目标或重新规划；abort=停止任务"},
            unsupported_conditions=("attempt 或 max_attempts 非法",),
            success_criteria=("action 为 retry/replan/abort 之一，且重试次数未超上限",),
            scope="基于错误文本关键词的确定性规则；不包含安全性裁决",
            implementation_type=ImplementationType.RULE, tags=["recovery", "failure"],
        )

    def execute(self, inputs, context):
        skill_id = inputs["failed_skill_id"]
        text = (inputs.get("error") or "").lower()
        attempt = int(inputs.get("attempt", 0))
        max_attempts = int(inputs.get("max_attempts", 2))
        if attempt < 0 or max_attempts < 1:
            raise ValidationError("attempt 必须非负且 max_attempts 必须为正",
                                  attempt=attempt, max_attempts=max_attempts)
        retry_allowed = attempt < max_attempts
        unsafe = ("collision", "碰撞", "unsupported", "不支持", "capability", "能力",
                  "force", "力控", "emergency", "急停", "penetration", "穿透")
        replan = ("unreachable", "不可达", "limit", "限位", "ik", "逆解", "out of range")
        transient = ("timeout", "超时", "distance", "距离", "verification", "验证",
                     "grasp", "抓取", "lost", "丢失")
        if any(key in text for key in unsafe):
            action, reason = "abort", "unsafe_or_unsupported"
        elif any(key in text for key in replan):
            action, reason = "replan", "adjust_target_or_plan"
        elif any(key in text for key in transient):
            action = "retry" if retry_allowed else "abort"
            reason = "transient_failure_retry" if retry_allowed else "retry_budget_exhausted"
        else:
            action = "retry" if retry_allowed else "abort"
            reason = "unknown_failure_retry" if retry_allowed else "retry_budget_exhausted"
        if context is not None:
            context.set("recovery_action", action)
            context.set("recovery_reason", reason)
        return {
            "action": action, "reason": reason, "attempt": attempt,
            "max_attempts": max_attempts, "retry_allowed": retry_allowed,
            "failed_skill_id": skill_id,
        }

    def verify(self, result, context=None):
        ok = result.get("action") in ("retry", "replan", "abort")
        return VerificationInfo(ok, {"valid_action": ok})

# endregion

# endregion


# ============================================================================
# region 规划 / planning · 8 项
# 由目标位姿、模型与运动约束生成关节解和轨迹，并检查几何碰撞。
# 源文件  skills/planning/skills.py
# ============================================================================

# region 规划辅助函数


def _planning_constraints(inputs, model):
    constraints = inputs.get("constraints")
    if constraints is None:
        return PlanningConstraints.from_robot_model(model)
    if not isinstance(constraints, PlanningConstraints):
        raise ValidationError("constraints 必须为 PlanningConstraints")
    return constraints.for_model(model)


def _slerp(q0: np.ndarray, q1: np.ndarray, s: float) -> np.ndarray:
    """四元数球面插值（xyzw，始终走短弧，返回单位四元数）。"""
    q0 = np.asarray(q0, dtype=float) / np.linalg.norm(q0)
    q1 = np.asarray(q1, dtype=float) / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        blended = (1 - s) * q0 + s * q1
        return blended / np.linalg.norm(blended)
    theta0 = float(np.arccos(np.clip(dot, -1.0, 1.0)))
    theta = theta0 * s
    perp = q1 - dot * q0
    perp = perp / np.linalg.norm(perp)
    return np.cos(theta) * q0 + np.sin(theta) * perp

# endregion


# region 14  计算平面抓取位姿  |  planning.compute_grasp_pose
# 原实现  skills/planning/skills.py  第 30–102 行
class ComputeGraspPoseSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="planning.compute_grasp_pose", name="Compute Grasp Pose",
            description="根据平面物体位姿与抓取策略生成抓取位姿（含绕 z 旋转的局部偏移）",
            category=SkillCategory.PLANNING, level=SkillLevel.L2,
            inputs={"object_pose": "Pose", "strategy": "str"},
            outputs={"grasp_pose": "Pose", "approach_height_m": "float",
                     "object_yaw_rad": "float"},
            output_semantics={
                "grasp_pose": "抓取位姿；位置 = 物体 XY + 按物体 yaw 旋转后的局部偏移，"
                              "Z=0，frame_id 与 object_pose 一致",
                "approach_height_m": "任务语义接近高度，不参与 position-only IK",
                "object_yaw_rad": "从物体姿态提取的绕 z 偏航角，用于旋转局部偏移",
            },
            units={"approach_height_m": "m", "object_yaw_rad": "rad"},
            frame_requirement="object_pose 必须为有效 Pose，frame_id 仅支持 base 或 world；"
                              "输出保留输入坐标系，不把 world/camera 直接改标为 base。",
            unsupported_conditions=("object_pose 无效", "frame_id 不是 base/world",
                                    "物体 Z 非零", "姿态含绕 x/y 的分量（非平面）",
                                    "strategy 为 two_hand_grasp（双臂未实现）"),
            success_criteria=("grasp_pose 为有限 Pose，frame_id 与 object_pose 一致，"
                              "side_grasp 的局部偏移已按物体 yaw 旋转",),
            scope="平面机械臂 position-only 抓取位姿；仅处理绕 z 的姿态；"
                  "不实现双臂抓取，不静默忽略物体旋转",
            implementation_type=ImplementationType.SOLVER, tags=["grasp"],
        )

    def execute(self, inputs, context):
        obj_pose = inputs["object_pose"]
        strategy = inputs.get("strategy", "top_grasp")
        if not isinstance(obj_pose, Pose) or not obj_pose.valid:
            raise ValidationError("object_pose 必须为有效 Pose")
        if strategy not in ("top_grasp", "side_grasp"):
            raise ConfigurationError(
                "不支持的抓取策略；two_hand_grasp 需要双臂能力，当前未实现",
                strategy=strategy, supported=["top_grasp", "side_grasp"])
        if obj_pose.frame_id not in ("base", "world"):
            raise ConfigurationError(
                "平面抓取位姿仅支持 base/world 坐标系，拒绝混用其他坐标系",
                frame_id=obj_pose.frame_id)
        position = np.asarray(obj_pose.position, dtype=float)
        if abs(float(position[2])) > 1e-6:
            raise ConfigurationError("平面抓取要求物体 Z=0", z=float(position[2]))
        quaternion = np.asarray(obj_pose.orientation, dtype=float)
        if abs(float(quaternion[0])) > 1e-6 or abs(float(quaternion[1])) > 1e-6:
            raise ConfigurationError(
                "平面抓取仅支持绕 z 的姿态，拒绝含 x/y 旋转的物体",
                orientation=quaternion.tolist())
        yaw = 2.0 * float(np.arctan2(float(quaternion[2]), float(quaternion[3])))

        # 平面机械臂 position-only IK 仅支持 XY：抓取位姿 Z 保持 0。
        # 接近高度作为任务语义输出，供 Mock 场景状态模拟使用，不参与 IK。
        approach_height = 0.02 if strategy == "top_grasp" else 0.0
        lateral = np.array([-0.03, 0.0]) if strategy == "side_grasp" else np.array([0.0, 0.0])
        rotation = np.array([[np.cos(yaw), -np.sin(yaw)],
                             [np.sin(yaw), np.cos(yaw)]])
        target_xy = position[:2] + rotation @ lateral
        grasp_pose = Pose(
            np.array([target_xy[0], target_xy[1], 0.0]),
            np.array([0.0, 0.0, 0.0, 1.0]), frame_id=obj_pose.frame_id,
        )
        if context is not None:
            context.set("grasp_pose", grasp_pose)
            context.set("grasp_strategy", strategy)
        return {"grasp_pose": grasp_pose, "approach_height_m": approach_height,
                "object_yaw_rad": yaw}

    def verify(self, result, context=None):
        pose = result.get("grasp_pose")
        ok = isinstance(pose, Pose) and pose.valid
        return VerificationInfo(ok, {"grasp_pose_valid": ok})

# endregion


# region 15  带关节限位的平面位置逆解  |  planning.solve_constrained_ik
# 原实现  skills/planning/skills.py  第 105–170 行
class SolveConstrainedIKSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="planning.solve_constrained_ik", name="Solve Constrained IK",
            scope="planar_revolute 的 XY 位置求解；目标须为 base 或 world 系、Z 为零、无末端姿态约束",
            parameter_specs=(SkillParameter("constraints", "PlanningConstraints", required=False,
                                            description="可选附加约束，关节限位与模型硬限位取交集"),),
            description="带关节限位、位置容差与超时的 position-only 约束逆解",
            category=SkillCategory.PLANNING, level=SkillLevel.L2,
            inputs={"target_pose": "Pose"},
            unsupported_conditions=("非零 Z 目标", "非恒等末端姿态", "坐标系不匹配",
                                    "请求碰撞检测但无检测器", "有效关节限位无交集"),
            success_criteria=("IK 收敛、位置误差达标且解满足有效关节限位",),
            units={"error_m": "m"},
            outputs={"joint_positions": "np.ndarray", "converged": "bool",
                     "error_m": "float", "status": "str", "reason": "str"},
            implementation_type=ImplementationType.SOLVER, tags=["ik", "constrained"],
        )

    def execute(self, inputs, context):
        model = context.require_model()
        constraints = _planning_constraints(inputs, model)

        report: dict[str, str] = {
            "joint_limits": "verified", "position_tolerance": "verified",
            "collision_free": "unsupported", "orientation": "not_requested",
            "velocity": "not_requested", "acceleration": "not_requested",
            "timeout": "verified",
        }
        # 请求碰撞检测但无检测器：强制约束 -> 失败
        if constraints.collision_free:
            raise ConfigurationError(
                "请求了 collision_free 约束，但当前无碰撞检测器，明确不支持",
                constraint="collision_free", report=report,
            )

        eff_lo, eff_hi = constraints.joint_lower, constraints.joint_upper

        # 姿态：position-only IK 不满足完整姿态约束
        target_pose = inputs["target_pose"]
        if not np.allclose(target_pose.orientation, [0, 0, 0, 1], atol=1e-6):
            raise ConfigurationError("position-only IK 不支持末端姿态约束", report=report)
        report["orientation"] = "not_requested"

        tolerance = min(constraints.position_tolerance, 1e-3)
        result = inverse_kinematics(
            target_pose, model, position_tolerance=tolerance,
            timeout_s=constraints.timeout_s, joint_limits=(eff_lo, eff_hi),
        )
        if not result.success:
            raise ValidationError(f"IK 失败: {result.status} - {result.reason}",
                                  status=result.status, error_m=result.error_m, report=report)
        q = result.joint_positions
        if not np.all((q >= eff_lo) & (q <= eff_hi)):
            raise ValidationError("IK 解超出有效关节限位")
        return {
            "joint_positions": q, "converged": True,
            "error_m": result.error_m, "status": result.status, "reason": result.reason,
            "constraint_report": report,
        }

    def verify(self, result, context=None):
        ok = (bool(result["converged"]) and result["status"] == "ok"
              and result["error_m"] <= 1e-3)
        return VerificationInfo(ok, {"converged": ok, "status": result["status"]})

# endregion


# region 16  五次多项式关节轨迹规划  |  planning.plan_trajectory
# 原实现  skills/planning/skills.py  第 173–289 行
class PlanTrajectorySkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="planning.plan_trajectory", name="Plan Trajectory",
            scope="关节空间五次插值，起终点满足模型限位；不验证碰撞",
            parameter_specs=(
                SkillParameter("constraints", "PlanningConstraints", required=False,
                               description="附加关节、速度及加速度约束"),
                SkillParameter("steps", "int", required=False, default=10, description="轨迹点数，至少 2"),
                SkillParameter("duration_s", "float", required=False, default=2.0, unit="s",
                               description="请求时长，速度或加速度受限时可延长"),
            ),
            description="五次多项式时间参数化关节轨迹（真实速度/加速度计算与约束验证）",
            category=SkillCategory.PLANNING, level=SkillLevel.L2,
            inputs={"start_joints": "np.ndarray", "goal_joints": "np.ndarray"},
            outputs={"trajectory": "Trajectory", "max_joint_velocity": "float",
                     "max_joint_acceleration": "float", "trajectory_type": "str",
                     "duration_s": "float", "constraint_report": "dict"},
            implementation_type=ImplementationType.SOLVER, tags=["trajectory"],
        )

    def execute(self, inputs, context):
        start = np.asarray(inputs["start_joints"], dtype=float)
        goal = np.asarray(inputs["goal_joints"], dtype=float)
        if context is None:
            raise ConfigurationError("轨迹规划需要机器人模型以确定硬限位")
        model = context.require_model()
        if start.shape != (model.dof,) or goal.shape != (model.dof,):
            raise ValidationError("起终点关节维度必须等于模型 dof", start=start.shape, goal=goal.shape)
        if not (np.all(np.isfinite(start)) and np.all(np.isfinite(goal))):
            raise ValidationError("起终点关节向量必须有限")
        constraints = _planning_constraints(inputs, model)

        # 关节限位：所有插值点必须在限位内（五次多项式单调 between endpoints）
        lo, hi = constraints.joint_lower, constraints.joint_upper
        if not np.all((start >= lo) & (start <= hi) & (goal >= lo) & (goal <= hi)):
            raise ValidationError("轨迹起终点超出关节限位")

        # 时间参数化：五次多项式，根据速度/加速度约束自动重新参数化时长。
        # 速度限制按有效掩码逐关节使用：部分关节没有模型限制且请求未覆盖时，
        # 这些关节保持未约束（不得按 0 或 Inf 处理）。
        delta = goal - start
        velocity = constraints.max_velocity
        velocity_mask = constraints.effective_velocity_mask()
        has_velocity = (velocity is not None and velocity_mask is not None
                        and bool(np.any(velocity_mask)))
        requested_duration = float(inputs.get("duration_s", 2.0))
        if requested_duration <= 0 or not np.isfinite(requested_duration):
            raise ValidationError("duration_s 必须为正且有限")
        duration = requested_duration
        if has_velocity:
            need = np.max(1.875 * np.abs(delta[velocity_mask]) / velocity[velocity_mask])
            duration = max(duration, float(need))
        if constraints.max_acceleration is not None:
            need = np.max(np.sqrt(5.774 * np.abs(delta) / constraints.max_acceleration))
            duration = max(duration, float(need))
        if not np.isfinite(duration) or duration <= 0:
            raise ValidationError("无法生成满足约束的轨迹时长")

        # 五次多项式 q(t)=a0+a1 t+a2 t²+a3 t³+a4 t⁴+a5 t⁵，起止速度/加速度=0
        # 峰值速度 ≈ 1.875*delta/T，峰值加速度 ≈ 5.774*delta/T²
        peak_vel_est = 1.875 * np.abs(delta) / duration
        peak_acc_est = 5.774 * np.abs(delta) / (duration ** 2)

        # 约束：若给定 max_velocity/max_acceleration，则检查；不满足则报错（不做虚假验证）
        report: dict[str, str] = {
            "joint_limits": "verified",
            "position_tolerance": "not_requested",
            "collision_free": "unsupported",
            "orientation": "not_requested",
            "velocity": "not_requested",
            "acceleration": "not_requested",
        }
        if has_velocity:
            report["velocity"] = "verified"
            if np.any(peak_vel_est[velocity_mask] > velocity[velocity_mask] + 1e-9):
                raise ValidationError("轨迹峰值速度超过 max_velocity 约束（需重新时间参数化）",
                                      peak_velocity=peak_vel_est[velocity_mask].tolist(),
                                      max_velocity=velocity[velocity_mask].tolist())
        if constraints.max_acceleration is not None:
            report["acceleration"] = "verified"
            if np.any(peak_acc_est > constraints.max_acceleration + 1e-9):
                raise ValidationError("轨迹峰值加速度超过 max_acceleration 约束（需重新时间参数化）",
                                      peak_acceleration=peak_acc_est.tolist(),
                                      max_acceleration=constraints.max_acceleration.tolist())

        steps = int(inputs.get("steps", 10))
        if steps < 2:
            raise ValidationError("轨迹点数至少为 2")
        times = np.linspace(0.0, duration, steps)

        points, velocities = [], []
        for t in times:
            u = t / duration
            # 五次多项式平滑函数 s(u)=10u³-15u⁴+6u⁵，s'(0)=s'(1)=0, s''(0)=s''(1)=0
            s = 10 * u**3 - 15 * u**4 + 6 * u**5
            # 起终点已校验；避免接近硬限位时插值的浮点舍入越界。
            q = goal if t == duration else np.clip(start + delta * s, lo, hi)
            points.append(JointVector(q.copy(), timestamp=float(t)))
            velocities.append(JointVector(delta * (30*u**2 - 60*u**3 + 30*u**4) / duration,
                                          timestamp=float(t)))

        traj = Trajectory(points=points, kind="joint", timestamps=[float(t) for t in times])
        max_vel = float(np.max(np.abs(peak_vel_est)))
        max_acc = float(np.max(np.abs(peak_acc_est)))
        return {
            "trajectory": traj, "max_joint_velocity": max_vel,
            "max_joint_acceleration": max_acc, "trajectory_type": "timed_quintic",
            "duration_s": duration, "constraint_report": report,
        }

    def verify(self, result, context=None):
        traj = result.get("trajectory")
        ok = (traj is not None and len(traj) >= 2
              and traj.timestamps and all(b > a for a, b in zip(traj.timestamps, traj.timestamps[1:])))
        return VerificationInfo(ok, {"has_trajectory": ok, "strictly_increasing_timestamps": ok})

# endregion


# region 17  计算沿 Z 轴抬升的目标位姿  |  planning.compute_lift_pose
# 原实现  skills/planning/skills.py  第 292–324 行
class ComputeLiftPoseSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="planning.compute_lift_pose", name="Compute Lift Pose",
            description="生成抬升目标位姿（仅适用于支持 Z 轴运动的机器人）",
            category=SkillCategory.PLANNING, level=SkillLevel.L2,
            inputs={"object_pose": "Pose", "lift_height_m": "float"},
            outputs={"lift_pose": "Pose", "lift_height_m": "float"},
            implementation_type=ImplementationType.SOLVER, tags=["lift"],
        )

    def execute(self, inputs, context):
        model = context.require_model()
        missing = model.capabilities.missing("vertical_motion")
        if missing:
            raise ConfigurationError(
                "机器人不支持垂直抬升运动，无法规划抬升位姿",
                missing_capabilities=missing, execution_mode=model.capabilities.execution_mode,
            )
        obj_pose = inputs["object_pose"]
        height = float(inputs["lift_height_m"])
        if height <= 0 or not np.isfinite(height):
            raise ValidationError("抬升高度必须为正且有限")
        lift_pose = Pose(
            obj_pose.position + np.array([0.0, 0.0, height]),
            obj_pose.orientation, frame_id=obj_pose.frame_id,
        )
        return {"lift_pose": lift_pose, "lift_height_m": height}

    def verify(self, result, context=None):
        ok = isinstance(result.get("lift_pose"), Pose)
        return VerificationInfo(ok, {"has_lift_pose": ok})

# endregion


# region 18  将物体局部偏移换算为目标位姿  |  planning.compute_target_pose
# 原实现  skills/planning/skills.py  第 344–417 行
class ComputeTargetPoseSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="planning.compute_target_pose", name="Compute Target Pose",
            description="以物体位姿为基准，将物体局部偏移经姿态旋转变换后叠加接近高度生成目标位姿",
            category=SkillCategory.PLANNING, level=SkillLevel.L2,
            inputs={"object_pose": "Pose"},
            parameter_specs=(
                SkillParameter("offset_m", "np.ndarray", required=False,
                               default=np.zeros(3), unit="m",
                               description="物体局部坐标系下的 (dx,dy,dz) 偏移，"
                                           "经 R_obj=quat_to_rotmat(orientation) 变换到 frame_id"),
                SkillParameter("approach_height_m", "float", required=False, default=0.0,
                               unit="m", description="沿 object_pose.frame_id 世界 +Z 的接近高度",
                               value_range=(0.0, 1.0)),
                SkillParameter("frame_id", "str", required=False, allows_none=True,
                               description="目标坐标系；缺省与 object_pose 相同，不同则拒绝"),
            ),
            outputs={"target_pose": "Pose", "offset_m": "np.ndarray",
                     "approach_height_m": "float"},
            output_semantics={
                "target_pose": "p_obj + R_obj·offset_m + [0,0,approach] 得到的目标位姿；"
                               "姿态与坐标系保持与 object_pose 一致",
                "offset_m": "原样回显的物体局部偏移（不是世界坐标偏移），单位 m",
                "approach_height_m": "沿 object_pose.frame_id +Z 的接近高度，单位 m",
            },
            units={"offset_m": "m", "approach_height_m": "m"},
            math_formula="R_obj = quat_to_rotmat(q_obj); "
                         "p_target = p_obj + R_obj @ offset_m + [0, 0, approach_height_m]",
            unsupported_conditions=("object_pose 无效", "offset_m 不是有限三维向量",
                                    "approach_height_m 为负或非有限",
                                    "目标坐标系与物体坐标系不一致",
                                    "计算结果不是有限三维位置"),
            success_criteria=("target_pose 位置有限，姿态与 frame_id 均与 object_pose 一致",),
            scope="只做几何变换：offset_m 在物体局部系，approach 沿 frame_id 的 +Z；"
                  "不检查可达性或碰撞，不查询 TF",
            implementation_type=ImplementationType.SOLVER, tags=["pose", "target"],
        )

    def execute(self, inputs, context):
        obj_pose = inputs["object_pose"]
        if not isinstance(obj_pose, Pose) or not obj_pose.valid:
            raise ValidationError("object_pose 必须为有效 Pose")
        offset = np.asarray(inputs.get("offset_m", np.zeros(3)), dtype=float)
        if offset.shape != (3,) or not np.all(np.isfinite(offset)):
            raise ValidationError("offset_m 必须为有限三维向量", shape=offset.shape)
        approach = float(inputs.get("approach_height_m", 0.0))
        if not np.isfinite(approach) or approach < 0:
            raise ValidationError("approach_height_m 必须为非负有限值", value=approach)
        frame = inputs.get("frame_id")
        if frame is None:
            frame = obj_pose.frame_id
        if frame != obj_pose.frame_id:
            raise ValidationError("目标坐标系与物体坐标系不一致，拒绝叠加偏移",
                                  object_frame=obj_pose.frame_id, target_frame=frame)
        # offset_m 在物体局部坐标系中定义：先经物体姿态旋转到 frame_id 坐标系，
        # 再叠加沿 frame_id +Z 的接近高度。不得把局部偏移当作世界偏移直接相加。
        rotation = quat_to_rotmat(obj_pose.orientation)
        offset_in_frame = rotation @ offset
        position = (obj_pose.position + offset_in_frame
                    + np.array([0.0, 0.0, approach]))
        if position.shape != (3,) or not np.all(np.isfinite(position)):
            raise ValidationError("计算结果不是有限三维位置", position=position.tolist())
        target_pose = Pose(position, obj_pose.orientation.copy(), frame_id=frame)
        if context is not None:
            context.set("target_pose", target_pose)
        return {"target_pose": target_pose, "offset_m": offset.copy(),
                "approach_height_m": approach}

    def verify(self, result, context=None):
        pose = result.get("target_pose")
        return VerificationInfo(isinstance(pose, Pose) and pose.valid,
                                {"target_pose_valid": isinstance(pose, Pose)})

# endregion


# region 19  计算台面放置或堆叠位姿  |  planning.compute_placement_pose
# 原实现  skills/planning/skills.py  第 420–507 行
class ComputePlacementPoseSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="planning.compute_placement_pose", name="Compute Placement Pose",
            description="按桌面支撑面或堆叠目标计算物体放置中心位姿",
            category=SkillCategory.PLANNING, level=SkillLevel.L2,
            inputs={"object_state": "ObjectState"},
            parameter_specs=(
                SkillParameter("target_xy", "np.ndarray", required=False, allows_none=True,
                               unit="m", description="目标 XY (x,y)；缺省沿用物体或堆叠目标 XY"),
                SkillParameter("support_surface_z", "float", required=False, default=0.0,
                               unit="m", description="支撑面高度"),
                SkillParameter("mode", "str", required=False, default="on_surface",
                               description="on_surface=物体底面贴合支撑面；center=物体中心在支撑面"),
                SkillParameter("stack_on", "ObjectState", required=False, allows_none=True,
                               description="可选堆叠目标物体；提供时按其顶面计算中心高度"),
            ),
            outputs={"placement_pose": "Pose", "placement_mode": "str",
                     "release_height_m": "float", "target_xy": "np.ndarray",
                     "support_surface_z": "float"},
            output_semantics={
                "placement_pose": "物体中心的目标位姿",
                "release_height_m": "目标中心高度相对物体当前中心的高度变化，单位 m",
            },
            units={"target_xy": "m", "support_surface_z": "m", "release_height_m": "m"},
            math_formula="on_surface: z=support_z+h/2; stack: z=stack_z+(stack_h+h)/2",
            unsupported_conditions=("物体尺寸非法", "stack_on 与物体坐标系不一致",
                                    "未知 mode"),
            success_criteria=("返回有限目标位姿且坐标系一致",),
            scope="轴对齐长方体、无姿态旋转；不检查可达性或碰撞",
            implementation_type=ImplementationType.SOLVER, tags=["placement", "pose"],
        )

    def execute(self, inputs, context):
        obj = inputs["object_state"]
        if not isinstance(obj, ObjectState) or not obj.valid:
            raise ValidationError("object_state 必须为有效 ObjectState")
        dims = np.asarray(obj.dimensions, dtype=float)
        if dims.shape != (3,) or not np.all(np.isfinite(dims) & (dims > 0)):
            raise ValidationError("物体尺寸必须是三个有限正数", object_id=obj.object_id)
        stack_on = inputs.get("stack_on")
        if stack_on is not None and not isinstance(stack_on, ObjectState):
            raise ValidationError("stack_on 必须为 ObjectState")
        target_xy = inputs.get("target_xy")
        if target_xy is not None:
            target_xy = np.asarray(target_xy, dtype=float)
            if target_xy.shape != (2,) or not np.all(np.isfinite(target_xy)):
                raise ValidationError("target_xy 必须为有限二维向量", shape=target_xy.shape)

        if stack_on is not None:
            if stack_on.pose.frame_id != obj.pose.frame_id:
                raise ValidationError("stack_on 与物体坐标系不一致",
                                      object_frame=obj.pose.frame_id,
                                      stack_frame=stack_on.pose.frame_id)
            target_xy = target_xy if target_xy is not None else stack_on.pose.position[:2]
            stack_z = float(stack_on.pose.position[2])
            center_z = stack_z + (float(stack_on.dimensions[2]) + float(dims[2])) / 2
            mode = "stack"
            frame = stack_on.pose.frame_id
        else:
            mode = str(inputs.get("mode", "on_surface"))
            if mode not in ("on_surface", "center"):
                raise ValidationError("不支持的 placement mode", mode=mode)
            target_xy = target_xy if target_xy is not None else obj.pose.position[:2]
            support = float(inputs.get("support_surface_z", 0.0))
            if not np.isfinite(support):
                raise ValidationError("support_surface_z 必须有限")
            center_z = support + float(dims[2]) / 2 if mode == "on_surface" else support
            frame = obj.pose.frame_id
        placement_pose = Pose(
            np.array([target_xy[0], target_xy[1], center_z]),
            obj.pose.orientation.copy(), frame_id=frame,
        )
        release_height = center_z - float(obj.pose.position[2])
        if context is not None:
            context.set("placement_pose", placement_pose)
        return {
            "placement_pose": placement_pose, "placement_mode": mode,
            "release_height_m": float(release_height),
            "target_xy": target_xy.copy(),
            "support_surface_z": float(inputs.get("support_surface_z", 0.0)),
        }

    def verify(self, result, context=None):
        pose = result.get("placement_pose")
        ok = isinstance(pose, Pose) and pose.valid and np.all(np.isfinite(pose.position))
        return VerificationInfo(ok, {"placement_pose_valid": ok})

# endregion


# region 20  笛卡尔位置与四元数姿态插值  |  planning.plan_cartesian_trajectory
# 原实现  skills/planning/skills.py  第 510–623 行
class PlanCartesianTrajectorySkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="planning.plan_cartesian_trajectory", name="Plan Cartesian Trajectory",
            description="在笛卡尔空间生成五阶平滑位置插值 + 四元数球面插值轨迹",
            category=SkillCategory.PLANNING, level=SkillLevel.L2,
            inputs={"start_pose": "Pose", "goal_pose": "Pose"},
            parameter_specs=(
                SkillParameter("steps", "int", required=False, default=10,
                               description="轨迹点数，至少 2", value_range=(2, 1000)),
                SkillParameter("duration_s", "float", required=False, default=2.0,
                               unit="s", description="运动时长", value_range=(1e-6, 1e6)),
                SkillParameter("constraints", "PlanningConstraints", required=False,
                               allows_none=True,
                               description="可选约束；关节空间约束在当前笛卡尔规划中明确不支持"),
            ),
            outputs={"trajectory": "Trajectory", "duration_s": "float", "steps": "int",
                     "max_step_m": "float", "max_orientation_step_rad": "float",
                     "trajectory_type": "str", "constraint_report": "dict"},
            output_semantics={
                "trajectory": "kind=cartesian 的 Pose 轨迹，时间戳严格递增",
                "max_step_m": "相邻轨迹点最大位置步长，单位 m",
                "constraint_report": "逐项约束状态：not_requested / not_applicable；"
                                     "关节限位、速度、加速度、collision_free 被显式拒绝时不返回成功",
            },
            units={"max_step_m": "m", "max_orientation_step_rad": "rad", "duration_s": "s"},
            math_formula="s(u)=10u³-15u⁴+6u⁵; p=(1-s)p0+s·p1; q=slerp(q0,q1,s)",
            unsupported_conditions=("起终点坐标系不一致", "请求 collision_free",
                                    "提供关节限位约束", "提供 max_velocity",
                                    "提供 max_acceleration", "时长或点数非法",
                                    "执行端仅支持位置求解时的非恒等姿态轨迹"),
            success_criteria=("轨迹点有限、时间戳严格递增，首末点等于起终点；"
                              "不静默忽略任何已提供的关节空间约束",),
            scope="位置用五阶平滑参数化，姿态用球面插值；不求解 IK，因此无法验证关节限位/"
                  "速度/加速度；这些约束被明确拒绝而不是标记为 verified",
            implementation_type=ImplementationType.SOLVER, tags=["trajectory", "cartesian"],
        )

    def execute(self, inputs, context):
        start, goal = inputs["start_pose"], inputs["goal_pose"]
        for name, pose in (("start_pose", start), ("goal_pose", goal)):
            if not isinstance(pose, Pose) or not pose.valid:
                raise ValidationError(f"{name} 必须为有效 Pose", name=name)
        if start.frame_id != goal.frame_id:
            raise ConfigurationError("起终点坐标系不一致",
                                     start_frame=start.frame_id, goal_frame=goal.frame_id)
        steps = int(inputs.get("steps", 10))
        duration = float(inputs.get("duration_s", 2.0))
        if steps < 2:
            raise ValidationError("轨迹点数至少为 2", steps=steps)
        if not np.isfinite(duration) or duration <= 0:
            raise ValidationError("duration_s 必须为正且有限", duration_s=duration)
        constraints = inputs.get("constraints")
        report = {
            "joint_limits": "not_requested",
            "velocity": "not_requested",
            "acceleration": "not_requested",
            "collision_free": "not_requested",
            "position_tolerance": "not_applicable",
            "orientation_tolerance": "not_applicable",
            "timeout": "not_applicable",
        }
        if constraints is not None:
            if not isinstance(constraints, PlanningConstraints):
                raise ValidationError("constraints 必须为 PlanningConstraints")
            if constraints.collision_free:
                report["collision_free"] = "unsupported"
                raise ConfigurationError(
                    "请求了 collision_free 约束，但当前无碰撞检测器，明确不支持",
                    constraint="collision_free", report=report)
            if constraints.joint_lower is not None or constraints.joint_upper is not None:
                report["joint_limits"] = "unsupported"
                raise ConfigurationError(
                    "笛卡尔轨迹规划不求解 IK，无法验证关节限位约束；明确拒绝",
                    constraint="joint_limits", report=report)
            if constraints.max_velocity is not None:
                report["velocity"] = "unsupported"
                raise ConfigurationError(
                    "笛卡尔轨迹规划不求解 IK，无法验证关节速度约束；明确拒绝",
                    constraint="max_velocity", report=report)
            if constraints.max_acceleration is not None:
                report["acceleration"] = "unsupported"
                raise ConfigurationError(
                    "笛卡尔轨迹规划不求解 IK，无法验证关节加速度约束；明确拒绝",
                    constraint="max_acceleration", report=report)
        times = np.linspace(0.0, duration, steps)
        points, last_pos, last_ori = [], None, None
        max_step, max_ori_step = 0.0, 0.0
        for t in times:
            u = float(t / duration)
            s = 10 * u**3 - 15 * u**4 + 6 * u**5
            position = (1 - s) * start.position + s * goal.position
            orientation = _slerp(start.orientation, goal.orientation, s)
            if last_pos is not None:
                max_step = max(max_step, float(np.linalg.norm(position - last_pos)))
                dot = float(np.clip(abs(np.dot(orientation, last_ori)), -1.0, 1.0))
                max_ori_step = max(max_ori_step, 2 * float(np.arccos(dot)))
            points.append(Pose(position, orientation, frame_id=start.frame_id,
                               timestamp=float(t)))
            last_pos, last_ori = position, orientation
        trajectory = Trajectory(points=points, kind="cartesian",
                                timestamps=times.tolist(), frame_id=start.frame_id)
        return {
            "trajectory": trajectory, "duration_s": float(duration), "steps": int(steps),
            "max_step_m": max_step, "max_orientation_step_rad": max_ori_step,
            "trajectory_type": "quintic_cartesian_slerp", "constraint_report": report,
        }

    def verify(self, result, context=None):
        traj = result.get("trajectory")
        ok = (isinstance(traj, Trajectory) and traj.kind == "cartesian" and len(traj) >= 2
              and all(b > a for a, b in zip(traj.timestamps, traj.timestamps[1:])))
        return VerificationInfo(ok, {"cartesian_trajectory_valid": ok})

# endregion


# region 21  物体包围盒和末端球体碰撞检查  |  planning.check_collision
# 原实现  skills/planning/skills.py  第 626–729 行
class CheckCollisionSkill(BaseSkill):
    """基于 ObjectState 包围盒的物体间/末端球体碰撞检查。"""

    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="planning.check_collision", name="Check Collision",
            description="用有向包围盒（OBB）检查物体两两碰撞，可选检查末端球体碰撞",
            category=SkillCategory.PLANNING, level=SkillLevel.L2,
            inputs={"objects": "dict"},
            parameter_specs=(
                SkillParameter("padding_m", "float", required=False, default=0.0,
                               unit="m", value_range=(0.0, 1.0),
                               description="每个包围盒向外扩张的余量"),
                SkillParameter("end_effector_pose", "Pose", required=False, default=None,
                               allows_none=True, description="可选末端位姿；提供时按球体检查"),
                SkillParameter("end_effector_radius_m", "float", required=False, default=None,
                               allows_none=True, unit="m", value_range=(1e-9, 1.0),
                               description="末端球体半径；提供末端位姿时必填"),
            ),
            outputs={"collision": "bool", "colliding_pairs": "list", "pair_count": "int",
                     "checked_pair_count": "int", "object_count": "int",
                     "end_effector_collisions": "list", "frame_id": "str"},
            output_semantics={
                "collision": "存在物体间碰撞或末端球体碰撞时为 true",
                "colliding_pairs": "相交物体对 [[id_a, id_b], ...]，按字典序稳定排序",
                "pair_count": "相交物体对数量",
                "checked_pair_count": "实际检查的物体对数量 n(n-1)/2",
                "object_count": "输入物体数量",
                "end_effector_collisions": "与末端球体相交的物体 ID 升序列表；未提供末端位姿为空",
                "frame_id": "所有物体与末端所在的坐标系",
            },
            units={"padding_m": "m", "end_effector_radius_m": "m"},
            frame_requirement="所有 ObjectState.pose.frame_id 必须一致；提供末端位姿时其 frame_id 也必须一致。",
            unsupported_conditions=("物体/末端坐标系不一致", "末端位姿缺少半径",
                                    "不检查机器人连杆网格或三角面片"),
            success_criteria=("collision 与碰撞对/末端碰撞列表一致", "检查对数为 n(n-1)/2"),
            scope=("把 ObjectState.dimensions 视为全边长、pose.position 视为盒中心的有向盒近似；"
                   "不做网格/点云精确碰撞，也不检查机器人关节链自碰撞。"),
            math_formula="OBB SAT（3+3+9 分离轴）；球-OBB 最近点距离 <= 半径",
            algorithm="逐个物体构造 OBB，两两执行分离轴测试；末端按球体与每个 OBB 求最近距离。",
            exceptions=("VALIDATION_ERROR: 物体/位姿/半径/坐标系非法",),
            examples=({"inputs": {"objects": {
                "a": {"$type": "ObjectState", "object_id": "a",
                      "pose": {"$type": "Pose", "position": [0, 0, 0], "frame_id": "base"},
                      "dimensions": [0.1, 0.1, 0.1]},
                "b": {"$type": "ObjectState", "object_id": "b",
                      "pose": {"$type": "Pose", "position": [0.05, 0, 0], "frame_id": "base"},
                      "dimensions": [0.1, 0.1, 0.1]}},
                "padding_m": 0.0},
                "outputs": {"collision": True, "pair_count": 1}},
                      ),
            implementation_type=ImplementationType.SOLVER,
            tags=["collision", "geometry", "planning"],
        )

    def execute(self, inputs, context):
        objects = inputs["objects"]
        if not isinstance(objects, dict):
            raise ValidationError("objects 必须为 object_id → ObjectState 字典")
        for name, obj in objects.items():
            if not isinstance(obj, ObjectState) or not obj.valid:
                raise ValidationError("objects 的值必须为有效 ObjectState", object_id=name)
        padding = float(inputs.get("padding_m", 0.0))
        if not np.isfinite(padding) or padding < 0:
            raise ValidationError("padding_m 必须为非负有限值")
        frame_id = common_frame(objects)
        ee_pose = inputs.get("end_effector_pose")
        ee_radius = inputs.get("end_effector_radius_m")
        ee_hits: list[str] = []
        if ee_pose is not None:
            if not isinstance(ee_pose, Pose) or not ee_pose.valid:
                raise ValidationError("end_effector_pose 必须为有效 Pose")
            if objects and ee_pose.frame_id != frame_id:
                raise ValidationError("末端位姿与物体坐标系不一致",
                                      ee_frame=ee_pose.frame_id, object_frame=frame_id)
            if ee_radius is None:
                raise ValidationError("提供 end_effector_pose 时必须提供 end_effector_radius_m")
            ee_radius = float(ee_radius)
            if not np.isfinite(ee_radius) or ee_radius <= 0:
                raise ValidationError("end_effector_radius_m 必须为正且有限")
            ee_hits = end_effector_collisions(
                objects, ee_pose.position, ee_radius, padding)
            frame_id = ee_pose.frame_id
        pairs = collision_pairs(objects, padding)
        n = len(objects)
        return {
            "collision": bool(pairs or ee_hits),
            "colliding_pairs": [[first, second] for first, second in pairs],
            "pair_count": len(pairs),
            "checked_pair_count": n * (n - 1) // 2,
            "object_count": n,
            "end_effector_collisions": ee_hits,
            "frame_id": frame_id,
        }

    def verify(self, result, context=None):
        pairs = result.get("colliding_pairs")
        hits = result.get("end_effector_collisions")
        ok = (isinstance(result.get("collision"), (bool, np.bool_))
              and isinstance(pairs, list) and isinstance(hits, list)
              and result.get("pair_count") == len(pairs)
              and bool(result.get("collision")) == bool(pairs or hits))
        return VerificationInfo(bool(ok), {"collision_result_consistent": bool(ok)})

# endregion

# endregion


# ============================================================================
# region 执行 / execution · 7 项
# 通过上下文中的 RobotAdapter 执行动作，再读取状态核验结果。
# 源文件  skills/execution/skills.py
# ============================================================================


# region 22  运动到目标位姿并用正运动学验证  |  execution.move_to_pose
# 原实现  skills/execution/skills.py  第 208–607 行
class MoveToPoseSkill(BaseSkill):
    """移动到位姿，并在执行后用实际关节状态做独立 FK 回代验证。

    机器人报告“执行完成”不等于“已到达目标”。本技能不信任适配器返回的
    position_error_m，也不使用命令关节值冒充实际状态；只有从适配器读回
    执行后的关节位置、经当前 RobotModel 的 FK 回代，并与目标位姿比较通过
    容差后，才报告 SUCCESS。
    """

    # planar_revolute 的 base/world 重合是项目既有明确约定；serial_chain 不适用。
    _PLANAR_FRAME_ALIASES = ("base", "world")
    _IDENTITY_QUAT_ATOL = 1e-6

    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="execution.move_to_pose", name="Move To Pose",
            description="移动到目标位姿；执行后读取实际关节状态并做 FK 回代验证",
            category=SkillCategory.EXECUTION, level=SkillLevel.L2,
            inputs={"target_pose": "Pose"},
            parameter_specs=(
                SkillParameter(
                    "joint_positions", "np.ndarray", required=False,
                    description="Planning 给出的关节解；提供时直接执行，不再求解 IK",
                ),
                SkillParameter(
                    "position_tolerance_m", "float", required=False, default=0.01,
                    unit="m", description="执行后位置误差容差", value_range=(1e-9, 1.0),
                ),
                SkillParameter(
                    "orientation_tolerance_rad", "float", required=False, default=0.05,
                    unit="rad", description="执行后姿态角误差容差",
                    value_range=(1e-9, 3.15),
                ),
            ),
            required_capabilities=("translation_xy",),
            unsupported_conditions=(
                "目标超出平面工作空间",
                "模型未声明 orientation_control 时提供非恒等目标姿态",
                "无法读取执行后的实际关节状态",
                "执行后状态无法证明已更新（时间戳不新或接口不可读）",
                "关节名称重复、未知、缺失、数量与 dof 不一致或无法建立映射",
                "提供的 joint_positions 超出模型硬限位（执行前拒绝）",
                "执行后 FK 无法完成",
                "目标与实际位姿坐标系不一致且平面 base/world 约定不适用（无变换来源）",
                "位置或姿态误差超过容差",
            ),
            success_criteria=("运动执行成功，执行后实际关节状态可证明为新数据，"
                              "且 FK 回代位姿满足位置与姿态容差",),
            outputs={"position_error_m": "float", "orientation_error_rad": "float",
                     "target_pose": "Pose", "actual_pose": "Pose",
                     "actual_joint_positions": "np.ndarray",
                     "position_tolerance_m": "float", "orientation_tolerance_rad": "float",
                     "orientation_checked": "bool", "execution_confirmed": "bool",
                     "verified": "bool", "verification_status": "str",
                     "failure_stage": "str", "source_of_motion": "str",
                     "evidence_source": "str", "joint_state_timestamp": "float",
                     "joint_order_remapped": "bool"},
            output_semantics={
                "position_error_m": "actual_pose 与 target_pose 的位置欧氏距离，单位 m",
                "orientation_error_rad": "actual_pose 与 target_pose 的相对四元数最短弧角，单位 rad",
                "actual_pose": "执行后实际关节经当前 RobotModel FK 回代的末端位姿",
                "actual_joint_positions": "执行后从适配器读回并证明新鲜的关节位置",
                "orientation_checked": "仅当模型声明 orientation_control 时姿态误差参与判定；"
                                       "不支持时非恒等目标姿态会在执行前被拒绝",
                "verified": "实际状态证据存在且新鲜、位置/姿态（如启用）均在容差内",
                "failure_stage": "空串表示成功；result_verification 表示执行后验证失败",
                "evidence_source": "robot_state 或 get_joint_positions，标明实际关节证据来源",
                "joint_state_timestamp": "实际关节样本的采集/更新时间戳（Unix 秒）",
                "joint_order_remapped": "关节名称集合一致但顺序不同时，是否已重排为模型顺序",
            },
            units={"position_error_m": "m", "orientation_error_rad": "rad",
                   "position_tolerance_m": "m", "orientation_tolerance_rad": "rad",
                   "joint_state_timestamp": "s"},
            scope="执行后独立 FK 回代；关节样本时间戳必须严格大于执行前基线，相等即拒绝；"
                  "关节名称须与模型一致，顺序不同自动重排，名称空按 Adapter 模型顺序契约；"
                  "姿态检查仅在模型声明 orientation_control 时生效；serial_chain 不套用 base/world 重合",
            implementation_type=ImplementationType.CONTROLLER, tags=["motion"],
        )

    @staticmethod
    def _orientation_error_rad(actual_q: np.ndarray, target_q: np.ndarray) -> float:
        """用归一化相对四元数 + atan2 计算最短弧旋转角（rad）。

        ``theta = 2·atan2(||q_err[:3]||, |q_err[3]|)``。
        相比 ``arccos(dot)``，在点积接近 1（极小旋转）时不会丢失精度，
        并通过取标量绝对值保持 q 与 -q 表示同一旋转。
        """
        a = np.asarray(actual_q, dtype=float)
        b = np.asarray(target_q, dtype=float)
        norm_a, norm_b = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if norm_a <= 1e-12 or norm_b <= 1e-12:
            raise ValidationError("四元数零范数，无法计算姿态误差")
        a, b = a / norm_a, b / norm_b
        q_error = quat_multiply(a, quat_conjugate(b))
        norm_error = float(np.linalg.norm(q_error))
        if norm_error <= 1e-12:
            raise ValidationError("相对四元数范数为零，无法计算姿态误差")
        q_error = q_error / norm_error
        return 2.0 * float(np.arctan2(
            float(np.linalg.norm(q_error[:3])), abs(float(q_error[3]))))

    @classmethod
    def _is_identity_orientation(cls, quaternion: np.ndarray) -> bool:
        q = np.asarray(quaternion, dtype=float)
        return bool(q.shape == (4,) and np.allclose(
            np.abs(q), np.array([0.0, 0.0, 0.0, 1.0]),
            atol=cls._IDENTITY_QUAT_ATOL, rtol=0))

    @staticmethod
    def _fk_pose(model, q: np.ndarray) -> Pose:
        """按模型类型复用现有 FK：平面臂用 2D FK，串联链用 3D FK。"""
        if model.kinematics_type == "serial_chain":
            return forward_kinematics_3d(q, model).end_effector_pose
        return forward_kinematics(q, model)

    @staticmethod
    def _try_robot_state(adapter):
        try:
            state = adapter.get_robot_state()
        except Exception:
            return None
        if (isinstance(state, RobotState) and state.is_valid()
                and state.joint_positions is not None and state.joint_positions.valid):
            return state
        return None

    @staticmethod
    def _try_joint_positions(adapter):
        try:
            joint_vector = adapter.get_joint_positions()
        except Exception:
            return None
        return joint_vector if getattr(joint_vector, "valid", False) else None

    @classmethod
    def _align_joint_values(cls, values, names, model):
        """校验关节名称契约，并把关节值重排为 RobotModel.joint_names 顺序。

        返回 ``(q_aligned, remapped)``。名称集合一致但顺序不同时重排；
        names 为空时按 Adapter 契约视为已按模型关节顺序排列；模型无名称时
        无法建立映射，保守拒绝。
        """
        q = np.asarray(values, dtype=float)
        if q.shape != (model.dof,) or not np.all(np.isfinite(q)):
            raise ValidationError("关节状态维度或数值非法", reason="shape_or_finite",
                                  shape=q.shape, expected=model.dof)
        model_names = tuple(model.joint_names or ())
        if names is None:
            provided = ()
        elif isinstance(names, (tuple, list)):
            provided = tuple(names)
        else:
            raise ValidationError("JointVector.names 必须为序列", reason="names_not_sequence")
        if provided:
            if len(provided) != model.dof:
                raise ValidationError("关节名称数量与 dof 不一致",
                                      reason="name_count_mismatch",
                                      count=len(provided), expected=model.dof)
            if any(not isinstance(name, str) or not name.strip() for name in provided):
                raise ValidationError("关节名称必须为非空字符串",
                                      reason="invalid_name")
            if len(set(provided)) != len(provided):
                duplicates = sorted({n for n in provided if provided.count(n) > 1})
                raise ValidationError("关节名称重复", reason="duplicate_names",
                                      duplicates=duplicates)
            if not model_names:
                raise ValidationError("RobotModel.joint_names 为空，无法建立关节映射",
                                      reason="model_joint_names_missing")
            missing = sorted(set(model_names) - set(provided))
            unknown = sorted(set(provided) - set(model_names))
            if missing or unknown:
                raise ValidationError("关节名称集合与模型不一致",
                                      reason="name_set_mismatch",
                                      missing=missing, unknown=unknown)
            if provided == model_names:
                return q, False
            index = np.array([provided.index(name) for name in model_names], dtype=int)
            return q[index], True
        # names 为空：Adapter 契约要求 values 已按 RobotModel.joint_names 顺序排列。
        if not model_names:
            raise ValidationError(
                "RobotModel.joint_names 为空且 Adapter 未提供名称，无法证明关节映射",
                reason="model_joint_names_missing")
        return q, False

    @classmethod
    def _capture_baseline(cls, adapter, model):
        """运动执行前抓取关节样本时间戳基线。

        只使用通过关节名称契约校验的 ``JointVector.timestamp``；RobotState
        容器时间戳不能证明其内部关节数据的新鲜度，不作为基线来源。
        """
        timestamps = []
        state = cls._try_robot_state(adapter)
        if state is not None:
            try:
                cls._align_joint_values(
                    state.joint_positions.values,
                    getattr(state.joint_positions, "names", ()), model)
            except ValidationError:
                pass
            else:
                timestamps.append(float(state.joint_positions.timestamp))
        joints = cls._try_joint_positions(adapter)
        if joints is not None:
            try:
                cls._align_joint_values(
                    joints.values, getattr(joints, "names", ()), model)
            except ValidationError:
                pass
            else:
                timestamps.append(float(joints.timestamp))
        baseline_ts = None
        for timestamp in timestamps:
            if not np.isfinite(timestamp) or timestamp <= 0:
                continue
            if baseline_ts is None or timestamp > baseline_ts:
                baseline_ts = timestamp
        return {"joint_timestamp": baseline_ts}

    @staticmethod
    def _is_fresh(joint_timestamp, baseline) -> bool:
        """关节样本时间戳必须严格大于执行前基线，否则不能证明新鲜。

        时间戳等于基线时，即使关节值不同也可能来自更早的旧缓存，因此一律拒绝。
        """
        baseline_ts = baseline.get("joint_timestamp")
        if baseline_ts is None:
            return False
        if not np.isfinite(joint_timestamp) or joint_timestamp <= 0:
            return False
        return joint_timestamp > baseline_ts

    @classmethod
    def _read_actual_joint_positions(cls, adapter, model, baseline):
        """读取执行后的实际关节位置，并严格验证其新鲜度。

        优先完整 RobotState；若其关节样本时间戳不能证明更新，则独立检查
        get_joint_positions()。两个接口都不满足严格时间戳条件时保守失败。
        """
        state = cls._try_robot_state(adapter)
        joints = cls._try_joint_positions(adapter)
        candidates = []
        if state is not None:
            candidates.append(("robot_state", state.joint_positions.values,
                               getattr(state.joint_positions, "names", ()),
                               float(state.joint_positions.timestamp)))
        if joints is not None:
            candidates.append(("get_joint_positions", joints.values,
                               getattr(joints, "names", ()),
                               float(joints.timestamp)))
        observed = []
        for source, values, names, joint_ts in candidates:
            record = {"evidence_source": source,
                      "joint_timestamp": joint_ts if np.isfinite(joint_ts) else None}
            observed.append(record)
            try:
                q, remapped = cls._align_joint_values(values, names, model)
            except ValidationError as exc:
                record["rejected_reason"] = exc.details.get("reason", "invalid_joint_names")
                record["rejected_detail"] = dict(exc.details)
                continue
            if not cls._is_fresh(joint_ts, baseline):
                record["rejected_reason"] = "stale_timestamp"
                continue
            return {"joint_positions": q, "evidence_source": source,
                    "joint_timestamp": joint_ts, "joint_order_remapped": remapped}
        if not candidates:
            raise ValidationError("无法读取执行后的实际关节状态",
                                  stage="result_verification")
        raise ValidationError(
            "无法获得满足新鲜度与关节名称契约的实际关节状态"
            "（拒绝旧缓存或错误关节映射）",
            stage="result_verification",
            baseline_joint_timestamp=baseline.get("joint_timestamp"),
            observed=observed,
        )

    def execute(self, inputs, context):
        adapter = context.require_adapter()
        model = context.require_model()
        target = inputs["target_pose"]
        if not isinstance(target, Pose) or not target.valid:
            raise ValidationError("target_pose 必须为有效 Pose", stage="motion_execution")

        position_tolerance = float(inputs.get("position_tolerance_m", 0.01))
        orientation_tolerance = float(inputs.get("orientation_tolerance_rad", 0.05))
        if not np.isfinite(position_tolerance) or position_tolerance <= 0:
            raise ValidationError("position_tolerance_m 必须为正且有限",
                                  stage="input_validation", value=position_tolerance)
        if not np.isfinite(orientation_tolerance) or orientation_tolerance <= 0:
            raise ValidationError("orientation_tolerance_rad 必须为正且有限",
                                  stage="input_validation", value=orientation_tolerance)

        orientation_supported = bool(model.capabilities.requires("orientation_control"))
        if not orientation_supported and not self._is_identity_orientation(target.orientation):
            raise ConfigurationError(
                "模型未声明 orientation_control，拒绝非恒等目标姿态",
                stage="input_validation", orientation=target.orientation.tolist(),
            )

        # 0) 运动执行前抓取时间戳基线，执行后用于证明状态已更新。
        baseline = self._capture_baseline(adapter, model)

        # 1) 执行运动：优先使用 Planning 给出的关节解，否则由适配器求解 IK。
        planned_q = inputs.get("joint_positions")
        if planned_q is not None:
            target_q = np.asarray(planned_q, dtype=float)
            if target_q.shape != (model.dof,) or not np.all(np.isfinite(target_q)):
                raise ValidationError("joint_positions 必须为与模型 dof 一致的有限向量",
                                      stage="motion_execution", shape=target_q.shape,
                                      expected=model.dof)
            if not model.within_limits(target_q):
                raise ValidationError(
                    "joint_positions 超出模型硬限位，拒绝调用适配器",
                    stage="input_validation", target=target_q.tolist(),
                    lower=model.joint_lower.tolist(), upper=model.joint_upper.tolist())
            move = adapter.move_to_joints(target_q)
            source_of_motion = "planned_joint_positions"
        else:
            move = adapter.move_to_pose(target)
            source_of_motion = "adapter_ik"
        if move is None or not getattr(move, "success", False):
            raise ValidationError(
                "运动执行失败", stage="motion_execution",
                detail=getattr(move, "error", "适配器未返回执行结果"),
                source_of_motion=source_of_motion,
            )

        # 2) 读取执行后的实际关节状态：拒绝命令值、旧缓存或不新鲜读数。
        evidence = self._read_actual_joint_positions(adapter, model, baseline)
        actual_q = evidence["joint_positions"]

        # 3) 用当前模型 FK 回代实际末端位姿。
        try:
            actual_pose = self._fk_pose(model, actual_q)
        except Exception as exc:
            raise ValidationError("执行后 FK 验证失败", stage="result_verification",
                                  detail=str(exc)) from exc

        # 4) 坐标系一致性：同系可直接比较；仅 planar_revolute 保留 base/world
        #    重合约定。serial_chain 或缺少变换来源时明确失败。
        if actual_pose.frame_id != target.frame_id:
            planar_alias = (
                model.kinematics_type == "planar_revolute"
                and target.frame_id in self._PLANAR_FRAME_ALIASES
                and actual_pose.frame_id in self._PLANAR_FRAME_ALIASES
            )
            if not planar_alias:
                raise ConfigurationError(
                    "目标与实际末端位姿坐标系不一致且无可用变换",
                    stage="result_verification", target_frame=target.frame_id,
                    actual_frame=actual_pose.frame_id, missing_transform=True,
                )

        # 5) 独立计算位置/姿态误差并与容差比较。
        position_error = float(np.linalg.norm(actual_pose.position - target.position))
        orientation_error = self._orientation_error_rad(
            actual_pose.orientation, target.orientation)
        position_ok = position_error <= position_tolerance
        orientation_ok = (not orientation_supported
                          or orientation_error <= orientation_tolerance)
        verified = bool(position_ok and orientation_ok)

        if context is not None:
            context.set("actual_end_effector_pose", actual_pose)
            context.set("actual_joint_positions", actual_q.copy())
        return {
            "position_error_m": position_error,
            "orientation_error_rad": orientation_error,
            "target_pose": target,
            "actual_pose": actual_pose,
            "actual_joint_positions": actual_q.copy(),
            "position_tolerance_m": position_tolerance,
            "orientation_tolerance_rad": orientation_tolerance,
            "orientation_checked": orientation_supported,
            "execution_confirmed": True,
            "verified": verified,
            "verification_status": "passed" if verified else "failed",
            "failure_stage": "" if verified else "result_verification",
            "source_of_motion": source_of_motion,
            "evidence_source": evidence["evidence_source"],
            "joint_state_timestamp": evidence["joint_timestamp"],
            "joint_order_remapped": evidence["joint_order_remapped"],
        }

    def verify(self, result, context=None):
        if not result.get("execution_confirmed") or "verified" not in result:
            return VerificationInfo(False, {"execution_evidence": False},
                                    "缺少执行后实际状态或 FK 验证证据")
        checks = {
            "execution_evidence": True,
            "position_within_tolerance": (
                result["position_error_m"] <= result["position_tolerance_m"]),
            "orientation_within_tolerance": (
                not result["orientation_checked"]
                or result["orientation_error_rad"] <= result["orientation_tolerance_rad"]),
        }
        return VerificationInfo(bool(result["verified"]), checks)

# endregion


# region 23  执行关节或笛卡尔轨迹并验证终点  |  execution.execute_trajectory
# 原实现  skills/execution/skills.py  第 610–810 行
class ExecuteTrajectorySkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="execution.execute_trajectory", name="Execute Trajectory",
            description="执行关节或笛卡尔轨迹；执行前校验轨迹，执行后验证实际状态",
            category=SkillCategory.EXECUTION, level=SkillLevel.L2,
            inputs={"trajectory": "Trajectory"},
            parameter_specs=(
                SkillParameter("joint_tolerance", "float", required=False, default=1e-3,
                               unit="rad or m", value_range=(1e-12, 1.0),
                               description="关节轨迹执行后实际关节与轨迹终点的逐关节容差"),
                SkillParameter("position_tolerance_m", "float", required=False, default=0.01,
                               unit="m", value_range=(1e-9, 1.0),
                               description="笛卡尔轨迹执行后末端位置容差"),
                SkillParameter("orientation_tolerance_rad", "float", required=False, default=0.05,
                               unit="rad", value_range=(1e-9, 3.15),
                               description="笛卡尔轨迹执行后末端姿态容差（仅模型支持姿态控制时）"),
            ),
            required_capabilities=("translation_xy",),
            unsupported_conditions=("轨迹无效或点类型错误", "关节维度与 dof 不一致",
                                    "关节轨迹含非有限值或超限点", "时间戳非严格递增",
                                    "笛卡尔轨迹点坐标系不一致", "模型不支持姿态控制时含非恒等姿态",
                                    "执行后无法读取新鲜的实际关节状态",
                                    "执行后实际状态未到达轨迹终点"),
            success_criteria=("轨迹执行前校验通过，适配器报告成功，执行后关节状态可证明新鲜，"
                              "且实际关节/末端位姿达到轨迹终点容差",),
            outputs={"steps": "int", "verified": "bool", "verification_status": "str",
                     "evidence_source": "str", "joint_state_timestamp": "float",
                     "joint_order_remapped": "bool", "actual_joint_positions": "np.ndarray",
                     "final_target_joint_positions": "np.ndarray", "joint_error": "float",
                     "position_error_m": "float", "orientation_error_rad": "float",
                     "orientation_checked": "bool", "actual_pose": "Pose",
                     "joint_tolerance": "float", "position_tolerance_m": "float",
                     "orientation_tolerance_rad": "float"},
            output_semantics={
                "steps": "适配器报告的轨迹步数，缺省为轨迹点数",
                "verified": "执行后状态新鲜且达到终点容差；本技能仅在 true 时返回成功",
                "actual_joint_positions": "执行后读回并证明新鲜、按模型顺序对齐的关节位置",
                "final_target_joint_positions": "关节轨迹的最终目标关节位置；笛卡尔轨迹为 null",
                "joint_error": "关节轨迹实际与终点的逐关节最大偏差；笛卡尔轨迹为 null",
                "position_error_m": "笛卡尔轨迹实际末端与终点位置误差；关节轨迹为 null",
                "orientation_error_rad": "笛卡尔轨迹实际末端与终点姿态角误差",
                "orientation_checked": "模型声明 orientation_control 时姿态误差参与判定",
                "actual_pose": "执行后实际关节经 FK 回代的末端位姿；关节轨迹为 null",
            },
            units={"joint_tolerance": "rad or m", "position_error_m": "m",
                   "orientation_error_rad": "rad", "position_tolerance_m": "m",
                   "orientation_tolerance_rad": "rad", "joint_state_timestamp": "s"},
            scope="执行前逐点校验类型/维度/有限性/硬限位/时间戳/坐标系；执行后读取新鲜关节状态"
                  "并独立验证终点，不把适配器成功标志直接当作轨迹完成",
            implementation_type=ImplementationType.CONTROLLER, tags=["trajectory"],
        )

    def execute(self, inputs, context):
        adapter = context.require_adapter()
        model = context.require_model()
        trajectory = inputs["trajectory"]
        if not isinstance(trajectory, Trajectory):
            raise ValidationError("trajectory 必须为 Trajectory 实例")
        if not trajectory.valid or not trajectory.is_valid():
            raise ValidationError("trajectory 必须为有效轨迹", stage="input_validation")
        joint_tolerance = float(inputs.get("joint_tolerance", 1e-3))
        position_tolerance = float(inputs.get("position_tolerance_m", 0.01))
        orientation_tolerance = float(inputs.get("orientation_tolerance_rad", 0.05))
        for name, value, upper in (("joint_tolerance", joint_tolerance, 1.0),
                                   ("position_tolerance_m", position_tolerance, 1.0),
                                   ("orientation_tolerance_rad", orientation_tolerance, 3.15)):
            if not np.isfinite(value) or value <= 0 or value > upper:
                raise ValidationError(f"{name} 必须为正有限且不超过 {upper}", value=value)

        times = np.asarray(trajectory.timestamps, dtype=float)
        if times.shape != (len(trajectory),) or not np.all(np.isfinite(times)):
            raise ValidationError("轨迹时间戳必须与轨迹点一一对应且有限",
                                  stage="input_validation")
        if np.any(times[1:] <= times[:-1]):
            raise ValidationError("轨迹时间戳必须严格递增", stage="input_validation")
        if trajectory.kind not in ("joint", "cartesian"):
            raise ValidationError("不支持的轨迹类型", kind=trajectory.kind)

        final_target_joint = None
        final_target_pose = None
        orientation_checked = False
        execution_trajectory = trajectory
        if trajectory.kind == "joint":
            normalized_points = []
            for index, point in enumerate(trajectory.points):
                if not isinstance(point, JointVector):
                    raise ValidationError("关节轨迹点必须为 JointVector",
                                          index=index, stage="input_validation")
                q, _ = MoveToPoseSkill._align_joint_values(
                    point.values, getattr(point, "names", ()), model)
                if not model.within_limits(q):
                    raise ValidationError("关节轨迹点超出模型硬限位", index=index,
                                          stage="input_validation", target=q.tolist())
                final_target_joint = q
                normalized_points.append(JointVector(
                    q.copy(), tuple(model.joint_names), point.timestamp, point.valid))
            execution_trajectory = Trajectory(
                normalized_points, kind="joint",
                timestamps=list(trajectory.timestamps), frame_id=trajectory.frame_id)
        else:
            for index, point in enumerate(trajectory.points):
                if not isinstance(point, Pose) or not point.valid:
                    raise ValidationError("笛卡尔轨迹点必须为有效 Pose",
                                          index=index, stage="input_validation")
                if point.frame_id != trajectory.frame_id:
                    raise ConfigurationError("笛卡尔轨迹点坐标系不一致",
                                             index=index,
                                             expected=trajectory.frame_id,
                                             actual=point.frame_id,
                                             stage="input_validation")
                if (not model.capabilities.requires("orientation_control")
                        and not MoveToPoseSkill._is_identity_orientation(point.orientation)):
                    raise ConfigurationError(
                        "模型未声明 orientation_control，拒绝含非恒等姿态的笛卡尔轨迹",
                        index=index, stage="input_validation")
                final_target_pose = point
            orientation_checked = bool(
                model.capabilities.requires("orientation_control"))

        baseline = MoveToPoseSkill._capture_baseline(adapter, model)
        result = adapter.execute_trajectory(execution_trajectory)
        if result is None or not getattr(result, "success", False):
            raise ValidationError("轨迹执行失败", stage="motion_execution",
                                  detail=getattr(result, "error", "适配器未返回执行结果"))

        evidence = MoveToPoseSkill._read_actual_joint_positions(adapter, model, baseline)
        actual_q = evidence["joint_positions"]
        joint_error = position_error = orientation_error = None
        actual_pose = None
        if trajectory.kind == "joint":
            joint_error = float(np.max(np.abs(actual_q - final_target_joint)))
            verified = bool(joint_error <= joint_tolerance)
            failure_detail = {"joint_error": joint_error,
                              "joint_tolerance": joint_tolerance}
        else:
            try:
                actual_pose = MoveToPoseSkill._fk_pose(model, actual_q)
            except Exception as exc:
                raise ValidationError("执行后 FK 验证失败", stage="result_verification",
                                      detail=str(exc)) from exc
            if actual_pose.frame_id != final_target_pose.frame_id:
                planar_alias = (
                    model.kinematics_type == "planar_revolute"
                    and final_target_pose.frame_id in MoveToPoseSkill._PLANAR_FRAME_ALIASES
                    and actual_pose.frame_id in MoveToPoseSkill._PLANAR_FRAME_ALIASES)
                if not planar_alias:
                    raise ConfigurationError(
                        "轨迹终点与实际末端位姿坐标系不一致且无可用变换",
                        stage="result_verification",
                        target_frame=final_target_pose.frame_id,
                        actual_frame=actual_pose.frame_id)
            position_error = float(np.linalg.norm(
                actual_pose.position - final_target_pose.position))
            orientation_error = MoveToPoseSkill._orientation_error_rad(
                actual_pose.orientation, final_target_pose.orientation)
            verified = bool(
                position_error <= position_tolerance
                and (not orientation_checked
                     or orientation_error <= orientation_tolerance))
            failure_detail = {"position_error_m": position_error,
                              "orientation_error_rad": orientation_error,
                              "position_tolerance_m": position_tolerance,
                              "orientation_tolerance_rad": orientation_tolerance,
                              "orientation_checked": orientation_checked}
        if not verified:
            raise ValidationError("执行后实际状态未到达轨迹终点",
                                  stage="result_verification",
                                  evidence_source=evidence["evidence_source"],
                                  **failure_detail)
        if context is not None:
            context.set("actual_joint_positions", actual_q.copy())
            if actual_pose is not None:
                context.set("actual_end_effector_pose", actual_pose)
        return {
            "steps": int((getattr(result, "outputs", None) or {}).get(
                "steps", len(trajectory))),
            "verified": True, "verification_status": "passed",
            "evidence_source": evidence["evidence_source"],
            "joint_state_timestamp": evidence["joint_timestamp"],
            "joint_order_remapped": evidence["joint_order_remapped"],
            "actual_joint_positions": actual_q.copy(),
            "final_target_joint_positions": (
                None if final_target_joint is None else final_target_joint.copy()),
            "joint_error": joint_error,
            "position_error_m": position_error,
            "orientation_error_rad": orientation_error,
            "orientation_checked": orientation_checked,
            "actual_pose": actual_pose,
            "joint_tolerance": joint_tolerance,
            "position_tolerance_m": position_tolerance,
            "orientation_tolerance_rad": orientation_tolerance,
        }

    def verify(self, result, context=None):
        actual = result.get("actual_joint_positions")
        ok = (isinstance(actual, np.ndarray) and actual.ndim == 1
              and np.all(np.isfinite(actual)) and result.get("verified") is True
              and isinstance(result.get("steps"), int))
        return VerificationInfo(bool(ok), {"trajectory_execution_verified": bool(ok)})

# endregion


# region 24  抓取并确认持有指定物体  |  execution.grasp
# 原实现  skills/execution/skills.py  第 813–844 行
# 结果验证沿用 BaseSkill.verify。
class GraspSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="execution.grasp", name="Grasp",
            description="闭合夹爪抓取目标物体（经过存在性与距离检查）",
            category=SkillCategory.EXECUTION, level=SkillLevel.L2,
            inputs={"object_id": "str"},
            required_capabilities=("grasping",),
            unsupported_conditions=("物体不存在", "末端距物体超过 Mock 抓取容差", "夹爪已持有其他物体"),
            success_criteria=("夹爪持有指定物体且物体随末端附着",),
            outputs={"grasped": "bool", "object_id": "str", "distance_m": "float"},
            implementation_type=ImplementationType.CONTROLLER, tags=["manipulation"],
        )

    def execute(self, inputs, context):
        adapter = context.require_adapter()
        oid = inputs["object_id"]
        # 执行技能：抓取失败是执行失败，必须抛出异常而非返回 grasped=False 的成功结果
        result = adapter.close_gripper(oid)
        if not result.success:
            raise ValidationError("抓取执行失败", detail=result.error, object_id=oid)
        state = adapter.get_robot_state()
        grasped = bool(state.gripper.is_gripping and state.gripper.object_id == oid)
        if not grasped:
            raise ValidationError("抓取后夹爪未持有目标物体", object_id=oid)
        if context is not None:
            context.set("grasped_object_id", oid)
        return {
            "grasped": True, "object_id": oid,
            "distance_m": result.outputs.get("distance_m", 0.0),
        }

# endregion


# region 25  验证物体位置并释放  |  execution.place
# 原实现  skills/execution/skills.py  第 847–959 行
# 结果验证沿用 BaseSkill.verify。
class PlaceSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="execution.place", name="Place",
            description="释放前验证物体位置，verification_mode 默认 full_3d，可显式选择 xy_position",
            category=SkillCategory.EXECUTION, level=SkillLevel.L2,
            inputs={"object_id": "str", "target_pose": "Pose"},
            parameter_specs=(
                SkillParameter("joint_positions", "np.ndarray", required=False,
                               description="已规划的关节目标，提供时直接执行不重复 IK"),
                SkillParameter("tolerance_m", "float", required=False, default=0.01, unit="m",
                               description="释放前物体位置与目标位姿的容差", value_range=(1e-9, 1.0)),
                SkillParameter("verification_mode", "str", required=False, default="full_3d",
                               description="full_3d 检查完整三维；xy_position 仅检查平面"),
            ),
            required_capabilities=("grasping",),
            conditional_required_capabilities={"planned_motion": ("translation_xy",), "release_only": ()},
            unsupported_conditions=("夹爪为空", "持有物体与输入 ID 不一致",
                                    "物体未到达目标容差内", "坐标系不一致"),
            success_criteria=("指定物体已释放且释放前位置误差在容差内",),
            outputs={"released": "bool", "object_id": "str",
                     "object_position": "np.ndarray", "position_error_m": "float",
                     "verification_mode": "str", "z_checked": "bool", "z_error_m": "float"},
            implementation_type=ImplementationType.CONTROLLER, tags=["manipulation"],
        )

    def execute(self, inputs, context):
        adapter = context.require_adapter()
        oid = inputs["object_id"]
        target = inputs["target_pose"]
        tolerance = float(inputs.get("tolerance_m", 0.01))
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValidationError("tolerance_m 必须为正且有限")

        # 前置条件 1：必须持有指定物体（执行前提，优先于目标位姿校验）
        state = adapter.get_robot_state()
        if not state.gripper.is_gripping:
            raise ValidationError("夹爪为空，允许执行 Place 的前提不成立")
        if state.gripper.object_id != oid:
            raise ValidationError("夹爪持有的物体与输入不一致",
                                  held=state.gripper.object_id, requested=oid)

        mode = inputs.get("verification_mode", "full_3d")
        if not isinstance(mode, str) or mode not in ("full_3d", "xy_position"):
            raise ValidationError("不支持的 verification_mode", mode=mode)
        if not isinstance(target, Pose) or not target.valid:
            raise ValidationError("target_pose 必须为有效的 Pose")
        if np.shape(target.position) != (3,) or not np.all(np.isfinite(target.position)):
            raise ValidationError("target_pose 的位置必须是有限的三维向量")
        # 两种模式均只验证位置；恒等四元数（含等价负号）表示无姿态约束。
        if np.shape(target.orientation) != (4,) or not np.allclose(
            np.abs(target.orientation), [0, 0, 0, 1], atol=1e-6, rtol=0
        ):
            raise ValidationError("放置位置验证不支持末端姿态约束")

        def observed_pose():
            pose = adapter.get_object_pose(oid)
            if not isinstance(pose, Pose) or not pose.valid:
                raise ValidationError("目标物体位姿缺失或无效", object_id=oid)
            if pose.frame_id != target.frame_id:
                raise ValidationError("物体与目标位姿坐标系不一致，拒绝放置",
                                      object_frame=pose.frame_id, target_frame=target.frame_id)
            if np.shape(pose.position) != (3,) or not np.all(np.isfinite(pose.position)):
                raise ValidationError("物体位置必须是有限的三维向量", object_id=oid)
            return pose

        obj_pose = observed_pose()
        if target.frame_id not in ("base", "world"):
            raise ValidationError("目标位姿坐标系无效", target_frame=target.frame_id)

        # 运动：优先使用已规划的关节解（不重复 IK）
        planned_q = inputs.get("joint_positions")
        if planned_q is not None:
            move = adapter.move_to_joints(np.asarray(planned_q, dtype=float))
            if not move.success:
                raise ValidationError("执行规划运动失败", detail=move.error)
            # 关节运动后刷新物体位姿（物体随末端移动）
            obj_pose = observed_pose()

        # 目标位姿必须真正使用：释放前校验物体已到达目标容差内
        diff = obj_pose.position - target.position
        z_checked = mode == "full_3d"
        z_error = float(abs(diff[2]))
        error = float(np.linalg.norm(diff if z_checked else diff[:2]))
        if error > tolerance:
            raise ValidationError(
                "物体尚未到达目标位姿，拒绝释放",
                object_id=oid, position_error_m=error, tolerance_m=tolerance,
                verification_mode=mode, z_checked=z_checked, z_error_m=z_error,
                actual_position=obj_pose.position.tolist(),
                target_position=target.position.tolist(),
            )

        # 释放：open_gripper 不接受目标坐标，物体位置由运动状态推导
        opened = adapter.open_gripper()
        if not opened.success:
            raise ValidationError("夹爪释放失败", detail=opened.error)
        released_id = opened.outputs.get("released_object_id")
        after = adapter.get_robot_state()
        released = (not after.gripper.is_gripping) and released_id == oid
        if not released:
            raise ValidationError("释放后物体状态异常", released_id=released_id, expected=oid)
        final_pose = adapter.get_object_pose(oid)
        if context is not None:
            context.set("released", True)
            context.set("placed_object_id", oid)
        return {
            "released": True, "object_id": oid,
            "object_position": final_pose.position.copy() if final_pose else None,
            "position_error_m": error, "verification_mode": mode,
            "z_checked": z_checked, "z_error_m": z_error,
        }

# endregion


# region 26  执行关节目标并核验实际关节位置  |  execution.move_to_joints
# 原实现  skills/execution/skills.py  第 18–118 行
class MoveToJointsSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="execution.move_to_joints", name="Move To Joints",
            description="按关节目标执行运动；执行前检查硬限位，执行后验证实际关节状态",
            category=SkillCategory.EXECUTION, level=SkillLevel.L2,
            inputs={"joint_positions": "np.ndarray"},
            parameter_specs=(
                SkillParameter(
                    "joint_positions", "np.ndarray", unit="rad or m",
                    description="目标关节向量，维度必须等于模型 dof",
                ),
                SkillParameter(
                    "position_tolerance", "float", required=False, default=1e-3,
                    unit="rad or m", description="执行后实际关节与目标的逐关节最大误差容差",
                    value_range=(1e-12, 1.0),
                ),
            ),
            outputs={"joint_positions": "np.ndarray", "target_joint_positions": "np.ndarray",
                     "source_of_motion": "str", "position_error": "float",
                     "position_tolerance": "float", "verified": "bool",
                     "verification_status": "str", "evidence_source": "str",
                     "joint_state_timestamp": "float", "joint_order_remapped": "bool"},
            output_semantics={
                "joint_positions": "执行后从适配器读回并证明新鲜、按模型顺序对齐的关节位置",
                "target_joint_positions": "本次命令的目标关节位置",
                "source_of_motion": "恒为 adapter",
                "position_error": "实际与目标关节位置的逐关节最大绝对偏差",
                "position_tolerance": "本次使用的误差容差",
                "verified": "执行后状态新鲜且误差在容差内",
                "verification_status": "passed 或 failed",
                "evidence_source": "robot_state 或 get_joint_positions",
                "joint_state_timestamp": "实际关节样本的采集/更新时间戳（Unix 秒）",
                "joint_order_remapped": "名称集合一致但顺序不同时是否已重排为模型顺序",
            },
            units={"joint_positions": "rad or m", "position_error": "rad or m",
                   "position_tolerance": "rad or m", "joint_state_timestamp": "s"},
            unsupported_conditions=("关节维度不等于模型 dof", "关节值非有限",
                                    "目标超出关节限位", "机器人处于急停状态",
                                    "执行后无法读取新鲜的实际关节状态",
                                    "实际关节名称重复、未知、缺失或数量不一致",
                                    "执行后实际关节位置与目标误差超容差"),
            success_criteria=("目标在硬限位内；适配器报告成功；执行后关节状态可证明新鲜、"
                              "名称契约正确且实际位置在容差内",),
            implementation_type=ImplementationType.CONTROLLER, tags=["motion", "joints"],
        )

    def execute(self, inputs, context):
        adapter = context.require_adapter()
        model = context.require_model()
        target = np.asarray(inputs["joint_positions"], dtype=float)
        if target.shape != (model.dof,):
            raise ValidationError("关节向量维度必须等于模型 dof",
                                  expected=model.dof, shape=target.shape)
        if not np.all(np.isfinite(target)):
            raise ValidationError("关节向量必须为有限值")
        tolerance = float(inputs.get("position_tolerance", 1e-3))
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValidationError("position_tolerance 必须为正且有限", value=tolerance)
        if not model.within_limits(target):
            raise ValidationError(
                "目标关节超出模型硬限位，拒绝调用适配器",
                stage="input_validation", target=target.tolist(),
                lower=model.joint_lower.tolist(), upper=model.joint_upper.tolist())
        baseline = MoveToPoseSkill._capture_baseline(adapter, model)
        result = adapter.move_to_joints(target)
        if not result.success:
            raise ValidationError("关节运动失败", detail=result.error,
                                  stage="motion_execution")
        evidence = MoveToPoseSkill._read_actual_joint_positions(adapter, model, baseline)
        actual = evidence["joint_positions"]
        error = float(np.max(np.abs(actual - target)))
        verified = bool(error <= tolerance)
        if not verified:
            raise ValidationError(
                "执行后实际关节位置未到达目标", stage="result_verification",
                position_error=error, position_tolerance=tolerance,
                actual=actual.tolist(), target=target.tolist(),
                evidence_source=evidence["evidence_source"])
        if context is not None:
            context.set("actual_joint_positions", actual.copy())
        return {
            "joint_positions": actual.copy(),
            "target_joint_positions": target.copy(),
            "source_of_motion": "adapter",
            "position_error": error,
            "position_tolerance": tolerance,
            "verified": verified,
            "verification_status": "passed",
            "evidence_source": evidence["evidence_source"],
            "joint_state_timestamp": evidence["joint_timestamp"],
            "joint_order_remapped": evidence["joint_order_remapped"],
        }

    def verify(self, result, context=None):
        actual = result.get("joint_positions")
        ok = (isinstance(actual, np.ndarray) and actual.ndim == 1
              and np.all(np.isfinite(actual)) and result.get("verified") is True
              and result.get("verification_status") == "passed")
        return VerificationInfo(bool(ok), {"joint_positions_verified": bool(ok)})

# endregion


# region 27  张开夹爪并读取释放状态  |  execution.open_gripper
# 原实现  skills/execution/skills.py  第 121–156 行
class OpenGripperSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="execution.open_gripper", name="Open Gripper",
            description="张开夹爪；若持有物体则释放，释放位置由当前运动状态推导",
            category=SkillCategory.EXECUTION, level=SkillLevel.L2,
            inputs={},
            outputs={"released": "bool", "released_object_id": "str", "open_amount": "float"},
            output_semantics={"released": "本次调用是否释放了物体（空夹爪张开时为 False）",
                              "released_object_id": "被释放物体 ID；未持有时为 None"},
            unsupported_conditions=("机器人处于急停状态",),
            success_criteria=("适配器报告成功且张开后夹爪不再持有物体",),
            implementation_type=ImplementationType.CONTROLLER, tags=["manipulation", "gripper"],
        )

    def execute(self, inputs, context):
        adapter = context.require_adapter()
        before = adapter.get_robot_state()
        opened = adapter.open_gripper()
        if not opened.success:
            raise ValidationError("夹爪张开失败", detail=opened.error)
        after = adapter.get_robot_state()
        released = bool(before.gripper.is_gripping and not after.gripper.is_gripping)
        if context is not None:
            context.set("gripper_open", True)
        return {
            "released": released,
            "released_object_id": opened.outputs.get("released_object_id") if released else None,
            "open_amount": float(after.gripper.open_amount),
        }

    def verify(self, result, context=None):
        ok = (isinstance(result.get("released"), bool)
              and 0.0 <= float(result.get("open_amount", -1)) <= 1.0)
        return VerificationInfo(ok, {"released_is_bool": ok})

# endregion


# region 28  闭合夹爪并读取抓取状态  |  execution.close_gripper
# 原实现  skills/execution/skills.py  第 159–205 行
class CloseGripperSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="execution.close_gripper", name="Close Gripper",
            description="闭合夹爪；可选携带目标物体 ID，抓取距离检查由适配器执行",
            category=SkillCategory.EXECUTION, level=SkillLevel.L2,
            inputs={},
            parameter_specs=(SkillParameter(
                "object_id", "str", required=False, allows_none=True,
                description="可选目标物体 ID；缺省为空抓闭合",
            ),),
            outputs={"is_gripping": "bool", "object_id": "str", "grasp": "bool",
                     "open_amount": "float"},
            output_semantics={"grasp": "是否真实夹住物体；空抓闭合时为 False",
                              "object_id": "夹爪当前持有物体 ID；未持有为 None"},
            required_capabilities=("grasping",),
            unsupported_conditions=("夹爪已持有其他物体", "目标物体不存在",
                                    "末端距物体超过适配器抓取容差"),
            success_criteria=("适配器报告成功且返回的夹爪状态一致",),
            implementation_type=ImplementationType.CONTROLLER, tags=["manipulation", "gripper"],
        )

    def execute(self, inputs, context):
        adapter = context.require_adapter()
        object_id = inputs.get("object_id")
        if object_id is not None and (not isinstance(object_id, str) or not object_id.strip()):
            raise ValidationError("object_id 必须为非空字符串或 None")
        result = adapter.close_gripper(object_id)
        if not result.success:
            raise ValidationError("夹爪闭合失败", detail=result.error,
                                  object_id=object_id)
        after = adapter.get_robot_state()
        gripper = after.gripper
        grasp = bool(gripper.is_gripping and (
            object_id is None or gripper.object_id == object_id))
        if context is not None:
            context.set("gripper_open", False)
        return {
            "is_gripping": bool(gripper.is_gripping),
            "object_id": gripper.object_id, "grasp": grasp,
            "open_amount": float(gripper.open_amount),
        }

    def verify(self, result, context=None):
        ok = isinstance(result.get("grasp"), bool) and isinstance(result.get("is_gripping"), bool)
        return VerificationInfo(ok, {"gripper_state_valid": ok})

# endregion

# endregion


# ============================================================================
# region 反馈 / feedback · 11 项
# 根据观测或检查结果判断任务是否达成。请分别读取技能运行状态和业务判定字段。
# 源文件  skills/feedback/skills.py
# ============================================================================

# region 反馈辅助函数


def _quat_angle(q0: np.ndarray, q1: np.ndarray) -> float:
    """两个单位四元数之间的旋转角（rad），取最短弧。"""
    a = np.asarray(q0, dtype=float) / np.linalg.norm(q0)
    b = np.asarray(q1, dtype=float) / np.linalg.norm(q1)
    dot = float(np.clip(abs(np.dot(a, b)), -1.0, 1.0))
    return 2.0 * float(np.arccos(dot))

# endregion


# region 29  验证夹持关系与物体位置  |  feedback.verify_grasp
# 原实现  skills/feedback/skills.py  第 27–58 行
class VerifyGraspSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="feedback.verify_grasp", name="Verify Grasp",
            description="验证抓取结果：夹爪附着 + 物体位置同步",
            category=SkillCategory.FEEDBACK, level=SkillLevel.L2,
            inputs={"object_id": "str"},
            outputs={"success": "bool", "source": "str", "object_position": "np.ndarray"},
            implementation_type=ImplementationType.RULE, tags=["verification"],
        )

    def execute(self, inputs, context):
        adapter = context.require_adapter()
        state = adapter.get_robot_state()
        oid = inputs["object_id"]
        attached = state.gripper.is_gripping and state.gripper.object_id == oid
        obj_pose = adapter.get_object_pose(oid)
        # 附着时物体应跟随末端，距离应很小（抓取偏移）
        distance = None
        if attached and obj_pose is not None:
            distance = float(np.linalg.norm(obj_pose.position - state.end_effector_pose.position))
        success = bool(attached and obj_pose is not None and distance is not None and distance <= 0.1)
        return {
            "success": success, "source": state.source,
            "object_position": obj_pose.position.copy() if obj_pose else None,
            "attached": attached, "distance_to_ee_m": distance,
        }

    def verify(self, result, context=None):
        ok = isinstance(result.get("success"), bool)
        return VerificationInfo(ok, {"result_is_bool": ok})

# endregion


# region 30  验证三维或平面放置误差  |  feedback.verify_placement
# 原实现  skills/feedback/skills.py  第 61–124 行
class VerifyPlacementSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="feedback.verify_placement", name="Verify Placement",
            description="验证物体实际放置位姿（支持 full_3d / xy_position 显式模式）",
            category=SkillCategory.FEEDBACK, level=SkillLevel.L2,
            inputs={"object_id": "str", "target_pose": "Pose"},
            parameter_specs=(
                SkillParameter("tolerance_m", "float", required=False, default=0.01, unit="m",
                               description="位置容差", value_range=(1e-9, 1.0)),
                SkillParameter("verification_mode", "str", required=False, default="full_3d",
                               description="full_3d 检查完整三维；xy_position 仅检查平面"),
            ),
            unsupported_conditions=("物体不存在", "物体与目标坐标系不一致"),
            success_criteria=("物体已释放且位置误差在容差内",),
            outputs={"success": "bool", "position_error_m": "float", "xy_error_m": "float",
                     "z_error_m": "float", "source": "str", "object_position": "np.ndarray",
                     "released": "bool", "verification_mode": "str"},
            implementation_type=ImplementationType.RULE, tags=["verification"],
        )

    def execute(self, inputs, context):
        adapter = context.require_adapter()
        oid = inputs["object_id"]
        target = inputs["target_pose"]
        tolerance = float(inputs.get("tolerance_m", 0.01))
        mode = inputs.get("verification_mode", "full_3d")
        if tolerance <= 0 or not np.isfinite(tolerance):
            raise ValidationError("tolerance_m 必须为正且有限")
        if mode not in ("full_3d", "xy_position"):
            raise ValidationError("不支持的 verification_mode", mode=mode)
        if target.frame_id not in ("base", "world"):
            raise ValidationError("目标坐标系无效", frame_id=target.frame_id)

        obj_pose = adapter.get_object_pose(oid)
        if obj_pose is None:
            return {"success": False, "position_error_m": float("inf"),
                    "xy_error_m": float("inf"), "z_error_m": float("inf"),
                    "source": adapter.source, "object_position": None,
                    "released": False, "verification_mode": mode,
                    "failure_reason": "物体不存在"}
        if obj_pose.frame_id != target.frame_id:
            raise ValidationError("物体与目标坐标系不一致，拒绝比较",
                                  object_frame=obj_pose.frame_id, target_frame=target.frame_id)

        state = adapter.get_robot_state()
        released = (not state.gripper.is_gripping) or state.gripper.object_id != oid
        diff = obj_pose.position - target.position
        xy_error = float(np.linalg.norm(diff[:2]))
        z_error = float(abs(diff[2]))
        position_error = float(np.linalg.norm(diff)) if mode == "full_3d" else xy_error
        within = position_error <= tolerance
        success = bool(released and within)
        return {
            "success": success, "position_error_m": position_error,
            "xy_error_m": xy_error, "z_error_m": z_error,
            "source": adapter.source, "object_position": obj_pose.position.copy(),
            "released": released, "verification_mode": mode,
        }

    def verify(self, result, context=None):
        ok = "success" in result and "position_error_m" in result
        return VerificationInfo(ok, {"has_success": ok, "has_error": "position_error_m" in result})

# endregion


# region 31  验证堆叠对中、重叠和间隙  |  feedback.verify_stack
# 原实现  skills/feedback/skills.py  第 127–212 行
class VerifyStackSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="feedback.verify_stack", name="Verify Stack",
            description="验证轴对齐长方体的水平投影重叠、对中偏差和上下表面间隙",
            category=SkillCategory.FEEDBACK, level=SkillLevel.L2,
            inputs={"source_id": "str", "target_id": "str"},
            parameter_specs=(
                SkillParameter("tolerance_m", "float", required=False, default=0.02, unit="m",
                               description="XY 支撑位置容差", value_range=(1e-9, 1.0)),
                SkillParameter("penetration_tolerance_m", "float", required=False, default=0.002, unit="m",
                               description="允许的几何穿透上限", value_range=(1e-9, 1.0)),
                SkillParameter("contact_tolerance_m", "float", required=False, default=0.002, unit="m",
                               description="接触面间隙容差", value_range=(1e-9, 1.0)),
            ),
            unsupported_conditions=("源物体与目标为同一对象", "源物体仍被持有", "物体尺寸非法"),
            success_criteria=("XY 对中、上下表面间隙满足、穿透不超上限",),
            outputs={"success": "bool", "horizontal_offset_m": "float",
                     "vertical_gap_m": "float", "penetration_m": "float",
                     "source": "str", "scope": "str"},
            implementation_type=ImplementationType.RULE, tags=["verification", "stack"],
        )

    def execute(self, inputs, context):
        adapter = context.require_adapter()
        src_id, tgt_id = inputs["source_id"], inputs["target_id"]
        if src_id == tgt_id:
            raise ValidationError("不能把物体堆叠到自身", object_id=src_id)
        horizontal_tol = float(inputs.get("tolerance_m", 0.02))
        contact_tol = float(inputs.get("contact_tolerance_m", 0.002))
        penetration_tol = float(inputs.get("penetration_tolerance_m", 0.002))
        if not all(np.isfinite(t) and t > 0 for t in (horizontal_tol, contact_tol, penetration_tol)):
            raise ValidationError("水平、接触与穿透容差必须为有限正数")

        simulator = getattr(context, "task_simulator", None)
        if simulator is not None:
            src_obj, tgt_obj = simulator.get_object(src_id), simulator.get_object(tgt_id)
            held = simulator.held_object_id == src_id
        else:
            src_obj, tgt_obj = adapter.get_object(src_id), adapter.get_object(tgt_id)
            state = adapter.get_robot_state()
            held = state.gripper.is_gripping and state.gripper.object_id == src_id
        if src_obj is None or tgt_obj is None:
            return {"success": False, "horizontal_offset_m": float("inf"),
                    "vertical_gap_m": float("inf"), "penetration_m": float("inf"),
                    "source": adapter.source, "scope": "axis_aligned_boxes",
                    "failure_reason": "物体不存在"}
        if not src_obj.pose.frame_id or src_obj.pose.frame_id != tgt_obj.pose.frame_id:
            raise ValidationError("堆叠物体必须使用相同的非空坐标系",
                                  source_frame=src_obj.pose.frame_id, target_frame=tgt_obj.pose.frame_id)
        for obj in (src_obj, tgt_obj):
            size = np.asarray(obj.dimensions)
            if size.shape != (3,) or not np.all(np.isfinite(size) & (size > 0)):
                raise ValidationError("物体的三个尺寸必须为有限正数", object_id=obj.object_id)
            q = obj.pose.orientation
            if np.shape(q) != (4,) or not np.allclose(np.abs(q), [0, 0, 0, 1], rtol=0, atol=1e-9):
                raise ValidationError("仅支持单位旋转的轴对齐长方体", object_id=obj.object_id)
        if held:
            return {"success": False, "horizontal_offset_m": float("inf"),
                    "vertical_gap_m": float("inf"), "penetration_m": float("inf"),
                    "source": adapter.source, "scope": "axis_aligned_boxes",
                    "failure_reason": "源物体仍被持有"}

        # 每个水平轴上的中心间距须严格小于两个半宽之和，边缘相切没有重叠面积。
        xy_delta = src_obj.pose.position[:2] - tgt_obj.pose.position[:2]
        half_width_sum = src_obj.dimensions[:2] / 2 + tgt_obj.dimensions[:2] / 2
        footprints_overlap = np.all(np.abs(xy_delta) < half_width_sum)
        horizontal = float(np.linalg.norm(xy_delta))
        src_bottom = src_obj.pose.position[2] - src_obj.dimensions[2] / 2
        tgt_top = tgt_obj.pose.position[2] + tgt_obj.dimensions[2] / 2
        vertical_gap = src_bottom - tgt_top
        penetration = max(0.0, -vertical_gap)
        success = bool(footprints_overlap and horizontal <= horizontal_tol
                       and src_obj.pose.position[2] > tgt_obj.pose.position[2]
                       and -penetration_tol <= vertical_gap <= contact_tol)
        return {
            "success": success, "horizontal_offset_m": horizontal,
            "vertical_gap_m": float(vertical_gap), "penetration_m": penetration,
            "center_height_error_m": float(abs(vertical_gap)), "source": adapter.source,
            "execution_mode": getattr(simulator, "execution_mode", "kinematics") if simulator else "kinematics",
            "scope": "axis_aligned_boxes",
        }

    def verify(self, result, context=None):
        return VerificationInfo(isinstance(result.get("success"), bool), {"has_success": "success" in result})

# endregion


# region 32  验证持续持有和实际抬升高度  |  feedback.verify_lift
# 原实现  skills/feedback/skills.py  第 249–281 行
class VerifyLiftSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="feedback.verify_lift", name="Verify Lift",
            description="验证物体是否真实抬升到指定高度（仍被持有 + 高度变化达标）",
            category=SkillCategory.FEEDBACK, level=SkillLevel.L2,
            inputs={"object_id": "str", "initial_height_m": "float", "required_lift_m": "float"},
            outputs={"success": "bool", "held": "bool", "initial_height_m": "float",
                     "current_height_m": "float", "height_change_m": "float", "source": "str"},
            implementation_type=ImplementationType.RULE, tags=["verification", "lift"],
        )

    def execute(self, inputs, context):
        adapter = context.require_adapter()
        oid = inputs["object_id"]
        initial = float(inputs["initial_height_m"])
        required = float(inputs["required_lift_m"])
        if required <= 0 or not np.isfinite(required):
            raise ValidationError("required_lift_m 必须为正且有限")

        state = adapter.get_robot_state()
        held = bool(state.gripper.is_gripping and state.gripper.object_id == oid)
        pose = adapter.get_object_pose(oid)
        current = float(pose.position[2]) if pose is not None else float("nan")
        change = current - initial
        success = bool(held and pose is not None and np.isfinite(change) and change >= required - 1e-6)
        return {"success": success, "held": held, "initial_height_m": initial,
                "current_height_m": current, "height_change_m": change,
                "source": adapter.source}

    def verify(self, result, context=None):
        return VerificationInfo(isinstance(result.get("success"), bool), {"has_success": "success" in result})

# endregion


# region 33  诊断失败原因并给出建议  |  feedback.diagnose_failure
# 原实现  skills/feedback/skills.py  第 215–246 行
class DiagnoseFailureSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="feedback.diagnose_failure", name="Diagnose Failure",
            description="根据失败结果诊断原因",
            category=SkillCategory.FEEDBACK, level=SkillLevel.L2,
            inputs={"failed_skill_id": "str", "error": "str"},
            outputs={"cause": "str", "suggestion": "str"},
            implementation_type=ImplementationType.RULE, tags=["diagnosis"],
        )

    def execute(self, inputs, context):
        error = inputs.get("error", "")
        skill_id = inputs["failed_skill_id"]
        if "限位" in error or "limit" in error.lower():
            cause, suggestion = "joint_limit_violation", "检查目标关节是否在限位内"
        elif "不可达" in error or "unreachable" in error.lower():
            cause, suggestion = "target_unreachable", "调整目标位姿或更换机器人模型"
        elif "附近" in error or "distance" in error.lower():
            cause, suggestion = "grasp_distance_violation", "先移动末端到物体附近再抓取"
        elif "验证" in error:
            cause, suggestion = "verification_failed", "检查执行后状态与后置条件"
        else:
            cause, suggestion = "unknown_error", f"检查 {skill_id} 的输入与执行日志"
        if context is not None:
            context.set("last_diagnosis", cause)
        return {"cause": cause, "suggestion": suggestion}

    def verify(self, result, context=None):
        ok = bool(result.get("cause"))
        return VerificationInfo(ok, {"has_cause": ok})

# endregion


# region 34  比较物体增减与移动  |  feedback.compare_scene_changes
# 原实现  skills/feedback/skills.py  第 284–350 行
class CompareSceneChangesSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="feedback.compare_scene_changes", name="Compare Scene Changes",
            description="比较执行前后的世界状态，输出新增、移除、移动与未变化的物体",
            category=SkillCategory.FEEDBACK, level=SkillLevel.L2,
            inputs={"before": "WorldState", "after": "WorldState"},
            parameter_specs=(SkillParameter(
                "tolerance_m", "float", required=False, default=1e-6, unit="m",
                description="位置变化超过该值视为移动", value_range=(0.0, 1.0),
            ),),
            outputs={"added": "list", "removed": "list", "moved": "list",
                     "added_count": "int", "removed_count": "int", "moved_count": "int",
                     "unchanged_count": "int"},
            output_semantics={"added": "after 中存在而 before 中不存在的物体",
                              "removed": "before 中存在而 after 中不存在的物体",
                              "moved": "双方都存在但位置或姿态变化超过容差的物体"},
            units={"tolerance_m": "m"},
            unsupported_conditions=("输入不是 WorldState", "同一物体在两帧中坐标系不一致"),
            success_criteria=("计数与列表一致，且每个移动物体记录位移与姿态变化",),
            scope="轴对齐/刚体状态差分；不做像素级视觉差分",
            implementation_type=ImplementationType.RULE, tags=["verification", "diff"],
        )

    def execute(self, inputs, context):
        before, after = inputs["before"], inputs["after"]
        for name, world in (("before", before), ("after", after)):
            if not isinstance(world, WorldState) or not world.valid:
                raise ValidationError(f"{name} 必须为有效 WorldState", name=name)
        tolerance = float(inputs.get("tolerance_m", 1e-6))
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValidationError("tolerance_m 必须为非负有限值", value=tolerance)

        added, removed, moved = [], [], []
        for oid in sorted(set(after.objects) - set(before.objects)):
            added.append({"object_id": oid,
                          "position": after.objects[oid].pose.position.copy()})
        for oid in sorted(set(before.objects) - set(after.objects)):
            removed.append({"object_id": oid,
                            "position": before.objects[oid].pose.position.copy()})
        for oid in sorted(set(before.objects) & set(after.objects)):
            b_obj, a_obj = before.objects[oid], after.objects[oid]
            if b_obj.pose.frame_id != a_obj.pose.frame_id:
                raise ConfigurationError("同一物体在两帧中的坐标系不一致",
                                         object_id=oid, before_frame=b_obj.pose.frame_id,
                                         after_frame=a_obj.pose.frame_id)
            displacement = float(np.linalg.norm(a_obj.pose.position - b_obj.pose.position))
            orientation_change = _quat_angle(b_obj.pose.orientation, a_obj.pose.orientation)
            if displacement > tolerance or orientation_change > tolerance:
                moved.append({
                    "object_id": oid, "displacement_m": displacement,
                    "orientation_change_rad": orientation_change,
                    "before_position": b_obj.pose.position.copy(),
                    "after_position": a_obj.pose.position.copy(),
                })
        unchanged = len(before.objects) - len(removed) - len(moved)
        return {
            "added": added, "removed": removed, "moved": moved,
            "added_count": len(added), "removed_count": len(removed),
            "moved_count": len(moved), "unchanged_count": int(unchanged),
        }

    def verify(self, result, context=None):
        ok = (isinstance(result.get("added"), list) and isinstance(result.get("removed"), list)
              and isinstance(result.get("moved"), list))
        return VerificationInfo(ok, {"change_lists_valid": ok})

# endregion


# region 35  验证位置与姿态误差  |  feedback.verify_target_pose
# 原实现  skills/feedback/skills.py  第 353–414 行
class VerifyTargetPoseSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="feedback.verify_target_pose", name="Verify Target Pose",
            description="比较目标位姿与实际位姿的位置/姿态误差并给出达成判定",
            category=SkillCategory.FEEDBACK, level=SkillLevel.L2,
            inputs={"target_pose": "Pose", "actual_pose": "Pose"},
            parameter_specs=(
                SkillParameter("tolerance_m", "float", required=False, default=0.01,
                               unit="m", description="位置容差", value_range=(1e-9, 1.0)),
                SkillParameter("orientation_tolerance_rad", "float", required=False,
                               default=0.05, unit="rad", description="姿态角容差",
                               value_range=(1e-9, 3.15)),
                SkillParameter("check_orientation", "bool", required=False, default=True,
                               description="是否检查姿态"),
            ),
            outputs={"success": "bool", "position_error_m": "float",
                     "orientation_error_rad": "float", "within_position": "bool",
                     "within_orientation": "bool", "frame_id": "str"},
            output_semantics={"success": "位置与姿态均满足容差（或姿态未检查）",
                              "orientation_error_rad": "最短弧旋转角误差，单位 rad"},
            units={"position_error_m": "m", "orientation_error_rad": "rad"},
            unsupported_conditions=("目标与实际坐标系不一致", "位姿无效"),
            success_criteria=("误差为有限值且 success 与容差判定一致",),
            scope="位置欧氏距离 + 四元数短弧角；不做轨迹跟踪误差统计",
            implementation_type=ImplementationType.RULE, tags=["verification", "pose"],
        )

    def execute(self, inputs, context):
        target, actual = inputs["target_pose"], inputs["actual_pose"]
        for name, pose in (("target_pose", target), ("actual_pose", actual)):
            if not isinstance(pose, Pose) or not pose.valid:
                raise ValidationError(f"{name} 必须为有效 Pose", name=name)
        if target.frame_id != actual.frame_id:
            raise ConfigurationError("目标与实际位姿坐标系不一致",
                                     target_frame=target.frame_id,
                                     actual_frame=actual.frame_id)
        pos_tol = float(inputs.get("tolerance_m", 0.01))
        ori_tol = float(inputs.get("orientation_tolerance_rad", 0.05))
        check_orientation = bool(inputs.get("check_orientation", True))
        if not np.isfinite(pos_tol) or pos_tol <= 0:
            raise ValidationError("tolerance_m 必须为正且有限", value=pos_tol)
        if not np.isfinite(ori_tol) or ori_tol <= 0:
            raise ValidationError("orientation_tolerance_rad 必须为正且有限", value=ori_tol)
        position_error = float(np.linalg.norm(actual.position - target.position))
        orientation_error = _quat_angle(target.orientation, actual.orientation)
        within_position = position_error <= pos_tol
        within_orientation = (orientation_error <= ori_tol) if check_orientation else True
        return {
            "success": bool(within_position and within_orientation),
            "position_error_m": position_error,
            "orientation_error_rad": orientation_error,
            "within_position": bool(within_position),
            "within_orientation": bool(within_orientation),
            "frame_id": target.frame_id,
        }

    def verify(self, result, context=None):
        ok = isinstance(result.get("success"), bool) and np.isfinite(
            float(result.get("position_error_m", float("nan"))))
        return VerificationInfo(ok, {"has_success": ok})

# endregion


# region 36  汇总必需检查项并判定任务结果  |  feedback.evaluate_task_success
# 原实现  skills/feedback/skills.py  第 417–477 行
class EvaluateTaskSuccessSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="feedback.evaluate_task_success", name="Evaluate Task Success",
            description="汇总多项检查结果，按必需项判定任务整体是否成功",
            category=SkillCategory.FEEDBACK, level=SkillLevel.L2,
            inputs={"checks": "list"},
            parameter_specs=(SkillParameter(
                "required_checks", "list", required=False, allows_none=True,
                description="必须通过的检查名列表；缺省时所有检查均为必需",
            ),),
            outputs={"success": "bool", "total": "int", "passed": "int", "failed": "int",
                     "failed_checks": "list", "required_checks": "list"},
            output_semantics={"success": "所有必需检查均为 True",
                              "failed_checks": "必需检查中 success=False 的名称列表"},
            unsupported_conditions=("checks 不是非空列表", "检查项缺少 name/success",
                                    "required_checks 引用了不存在的检查", "检查名重复"),
            success_criteria=("计数一致且 success 等于必需项全通过",),
            scope="纯结果聚合；不重新执行或验证物理任务",
            implementation_type=ImplementationType.RULE, tags=["verification", "aggregation"],
        )

    def execute(self, inputs, context):
        checks = inputs["checks"]
        if not isinstance(checks, list) or not checks:
            raise ValidationError("checks 必须为非空列表")
        names, normalized = [], {}
        for item in checks:
            if not isinstance(item, dict):
                raise ValidationError("每个检查项必须为字典")
            name, success = item.get("name"), item.get("success")
            if not isinstance(name, str) or not name.strip():
                raise ValidationError("检查项缺少非空 name")
            if not isinstance(success, bool):
                raise ValidationError("检查项 success 必须为 bool", name=name)
            if name in normalized:
                raise ValidationError("检查名重复", name=name)
            names.append(name)
            normalized[name] = success
        required = inputs.get("required_checks") or names
        if not isinstance(required, list) or any(not isinstance(n, str) for n in required):
            raise ValidationError("required_checks 必须为字符串列表")
        missing = [n for n in required if n not in normalized]
        if missing:
            raise ValidationError("required_checks 引用了不存在的检查", missing=missing)
        failed = [n for n in required if not normalized[n]]
        passed = sum(1 for n in names if normalized[n])
        success = not failed
        if context is not None:
            context.set("task_success", success)
        return {
            "success": bool(success), "total": len(names), "passed": int(passed),
            "failed": len(names) - int(passed), "failed_checks": failed,
            "required_checks": list(required),
        }

    def verify(self, result, context=None):
        ok = (isinstance(result.get("success"), bool)
              and result.get("total") == result.get("passed", -1) + result.get("failed", -1))
        return VerificationInfo(ok, {"counts_consistent": ok})

# endregion


# region 37  检查物体脱离或滑移  |  feedback.detect_object_slippage
# 原实现  skills/feedback/skills.py  第 480–542 行
class DetectObjectSlippageSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="feedback.detect_object_slippage", name="Detect Object Slippage",
            description="比较夹爪所持物体当前位姿与抓取时记录的期望位姿，判定是否滑落",
            category=SkillCategory.FEEDBACK, level=SkillLevel.L2,
            inputs={"object_id": "str", "expected_pose": "Pose"},
            parameter_specs=(SkillParameter(
                "tolerance_m", "float", required=False, default=0.005, unit="m",
                description="允许的位移上限", value_range=(1e-9, 1.0),
            ),),
            outputs={"slipped": "bool", "held": "bool", "assessable": "bool",
                     "displacement_m": "float", "tolerance_m": "float",
                     "object_position": "np.ndarray", "source": "str"},
            output_semantics={"slipped": "位移超过容差或夹爪声称持有但物体位姿缺失",
                              "assessable": "False 表示物体未被持有，无法评估滑动"},
            units={"displacement_m": "m", "tolerance_m": "m"},
            unsupported_conditions=("物体未被夹爪持有（返回 assessable=False）",
                                    "期望位姿与物体坐标系不一致"),
            success_criteria=("slipped 为 bool；可评估时 displacement 有限",),
            scope="基于 Mock/适配器状态的位置差分；不包含真实力觉或视觉滑移检测",
            implementation_type=ImplementationType.RULE, tags=["monitoring", "slippage"],
        )

    def execute(self, inputs, context):
        adapter = context.require_adapter()
        oid = inputs["object_id"]
        expected = inputs["expected_pose"]
        if not isinstance(expected, Pose) or not expected.valid:
            raise ValidationError("expected_pose 必须为有效 Pose")
        tolerance = float(inputs.get("tolerance_m", 0.005))
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValidationError("tolerance_m 必须为正且有限", value=tolerance)

        state = adapter.get_robot_state()
        held = bool(state.gripper.is_gripping and state.gripper.object_id == oid)
        if not held:
            return {"slipped": False, "held": False, "assessable": False,
                    "displacement_m": None, "tolerance_m": tolerance,
                    "object_position": None, "source": adapter.source,
                    "failure_reason": "object_not_held"}
        pose = adapter.get_object_pose(oid)
        if pose is None:
            return {"slipped": True, "held": True, "assessable": True,
                    "displacement_m": None, "tolerance_m": tolerance,
                    "object_position": None, "source": adapter.source,
                    "failure_reason": "object_pose_missing"}
        if pose.frame_id != expected.frame_id:
            raise ConfigurationError("期望位姿与物体坐标系不一致",
                                     expected_frame=expected.frame_id,
                                     object_frame=pose.frame_id)
        displacement = float(np.linalg.norm(pose.position - expected.position))
        return {
            "slipped": bool(displacement > tolerance), "held": True, "assessable": True,
            "displacement_m": displacement, "tolerance_m": tolerance,
            "object_position": pose.position.copy(), "source": adapter.source,
        }

    def verify(self, result, context=None):
        ok = (isinstance(result.get("slipped"), bool)
              and isinstance(result.get("assessable"), bool))
        return VerificationInfo(ok, {"slippage_decision_valid": ok})

# endregion


# region 38  识别新增、解除和持续的碰撞  |  feedback.detect_collision_event
# 原实现  skills/feedback/skills.py  第 545–653 行
class DetectCollisionEventSkill(BaseSkill):
    """比较执行前后物体集合，检测新出现/解除的包围盒碰撞对。"""

    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="feedback.detect_collision_event", name="Detect Collision Event",
            description="比较执行前后的物体集合，报告新出现、解除与持续的包围盒碰撞对",
            category=SkillCategory.FEEDBACK, level=SkillLevel.L2,
            inputs={"before_objects": "dict", "after_objects": "dict"},
            parameter_specs=(
                SkillParameter("padding_m", "float", required=False, default=0.0,
                               unit="m", value_range=(0.0, 1.0),
                               description="每个包围盒向外扩张的余量"),
                SkillParameter("frame_id", "str", required=False, default=None,
                               allows_none=True,
                               description="可选坐标系；提供时必须与物体坐标系一致"),
            ),
            outputs={"collision_event": "bool", "new_pairs": "list",
                     "resolved_pairs": "list", "persisting_pairs": "list",
                     "before_pair_count": "int", "after_pair_count": "int",
                     "frame_id": "str"},
            output_semantics={
                "collision_event": "执行后出现 before 中不存在的碰撞对时为 true",
                "new_pairs": "after - before 的碰撞对",
                "resolved_pairs": "before - after 的碰撞对",
                "persisting_pairs": "before 与 after 的交集",
                "before_pair_count": "执行前碰撞对数量",
                "after_pair_count": "执行后碰撞对数量",
                "frame_id": "比较所用坐标系",
            },
            units={"padding_m": "m"},
            frame_requirement="before_objects 与 after_objects 的所有位姿必须处于同一坐标系。",
            unsupported_conditions=("物体集合坐标系不一致", "物体不是有效 ObjectState"),
            success_criteria=("new/resolved/persisting 三组与前后碰撞对集合一致",),
            scope="基于 ObjectState 有向包围盒的状态差分；不接入碰撞引擎或事件流。",
            math_formula="P(t)={pairs colliding}; new=P(after)-P(before); resolved=P(before)-P(after)",
            algorithm="分别对前后物体集合做 OBB SAT，比较碰撞对集合。",
            exceptions=("VALIDATION_ERROR: 物体集合或坐标系统不一致",),
            examples=({"inputs": {
                "before_objects": {"a": {"$type": "ObjectState", "object_id": "a",
                                         "pose": {"$type": "Pose", "position": [0, 0, 0],
                                                  "frame_id": "base"},
                                         "dimensions": [0.1, 0.1, 0.1]},
                                   "b": {"$type": "ObjectState", "object_id": "b",
                                         "pose": {"$type": "Pose", "position": [0.5, 0, 0],
                                                  "frame_id": "base"},
                                         "dimensions": [0.1, 0.1, 0.1]}},
                "after_objects": {"a": {"$type": "ObjectState", "object_id": "a",
                                        "pose": {"$type": "Pose", "position": [0, 0, 0],
                                                 "frame_id": "base"},
                                        "dimensions": [0.1, 0.1, 0.1]},
                                  "b": {"$type": "ObjectState", "object_id": "b",
                                        "pose": {"$type": "Pose", "position": [0.05, 0, 0],
                                                 "frame_id": "base"},
                                        "dimensions": [0.1, 0.1, 0.1]}}},
                "outputs": {"collision_event": True}},
                      ),
            implementation_type=ImplementationType.RULE,
            tags=["collision", "event", "monitoring"],
        )

    def execute(self, inputs, context):
        before = inputs["before_objects"]
        after = inputs["after_objects"]
        for label, objects in (("before_objects", before), ("after_objects", after)):
            if not isinstance(objects, dict):
                raise ValidationError(f"{label} 必须为 object_id → ObjectState 字典")
            for name, obj in objects.items():
                if not isinstance(obj, ObjectState) or not obj.valid:
                    raise ValidationError(f"{label} 的值必须为有效 ObjectState", object_id=name)
        padding = float(inputs.get("padding_m", 0.0))
        if not np.isfinite(padding) or padding < 0:
            raise ValidationError("padding_m 必须为非负有限值")
        all_objects = list(before.values()) + list(after.values())
        frames = {obj.pose.frame_id for obj in all_objects}
        if len(frames) > 1:
            raise ValidationError("碰撞事件检测要求前后物体处于同一坐标系",
                                  frames=sorted(frames))
        object_frame = next(iter(frames), "unknown")
        requested_frame = inputs.get("frame_id")
        if requested_frame is not None:
            if not isinstance(requested_frame, str) or not requested_frame.strip():
                raise ValidationError("frame_id 必须为非空字符串或 None")
            if all_objects and requested_frame != object_frame:
                raise ValidationError("frame_id 与物体坐标系不一致",
                                      expected=object_frame, actual=requested_frame)
            object_frame = requested_frame
        before_pairs = set(collision_pairs(before, padding))
        after_pairs = set(collision_pairs(after, padding))
        new_pairs = sorted(after_pairs - before_pairs)
        resolved = sorted(before_pairs - after_pairs)
        persisting = sorted(before_pairs & after_pairs)
        return {
            "collision_event": bool(new_pairs),
            "new_pairs": [[a, b] for a, b in new_pairs],
            "resolved_pairs": [[a, b] for a, b in resolved],
            "persisting_pairs": [[a, b] for a, b in persisting],
            "before_pair_count": len(before_pairs),
            "after_pair_count": len(after_pairs),
            "frame_id": object_frame,
        }

    def verify(self, result, context=None):
        groups = ("new_pairs", "resolved_pairs", "persisting_pairs")
        ok = (isinstance(result.get("collision_event"), (bool, np.bool_))
              and all(isinstance(result.get(name), list) for name in groups)
              and result.get("collision_event") == bool(result.get("new_pairs")))
        return VerificationInfo(bool(ok), {"collision_event_consistent": bool(ok)})

# endregion


# region 39  验证插入同轴度、偏移和深度  |  feedback.verify_insertion
# 原实现  skills/feedback/skills.py  第 656–812 行
class VerifyInsertionSkill(BaseSkill):
    """按插入方向、同轴度、横向偏移与插入深度验证装配插入结果。"""

    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="feedback.verify_insertion", name="Verify Insertion",
            description="按同轴度、横向偏移与插入深度验证物体是否已插入目标",
            category=SkillCategory.FEEDBACK, level=SkillLevel.L2,
            inputs={"inserted_object": "ObjectState", "receptacle": "ObjectState",
                    "approach_direction": "np.ndarray"},
            parameter_specs=(
                SkillParameter("insertion_axis", "np.ndarray", required=False,
                               default=np.array([0.0, 0.0, 1.0]),
                               description="两个物体局部坐标中的插入轴方向"),
                SkillParameter("axis_tolerance_rad", "float", required=False, default=0.05,
                               unit="rad", value_range=(1e-9, 3.141592653589793),
                               description="同轴度允许的最大夹角"),
                SkillParameter("position_tolerance_m", "float", required=False, default=0.005,
                               unit="m", value_range=(1e-9, 1.0),
                               description="垂直于插入方向的最大横向偏移"),
                SkillParameter("min_insertion_depth_m", "float", required=False, default=0.005,
                               unit="m", value_range=(0.0, 10.0),
                               description="判定插入成功的最小深度"),
            ),
            outputs={"inserted": "bool", "aligned": "bool", "position_ok": "bool",
                     "depth_ok": "bool", "axis_error_rad": "float",
                     "lateral_offset_m": "float", "insertion_depth_m": "float",
                     "reason": "str", "frame_id": "str",
                     "axis_tolerance_rad": "float", "position_tolerance_m": "float",
                     "min_insertion_depth_m": "float"},
            output_semantics={
                "inserted": "aligned 且 position_ok 且 depth_ok",
                "aligned": "两物体局部插入轴夹角 <= axis_tolerance_rad",
                "position_ok": "垂直于插入方向的横向偏移 <= position_tolerance_m",
                "depth_ok": "insertion_depth_m >= min_insertion_depth_m",
                "axis_error_rad": "两物体局部插入轴的最小夹角（rad）",
                "lateral_offset_m": "两物体中心差在垂直于插入方向平面上的投影长度",
                "insertion_depth_m": "插入物体中心沿接近方向越过目标近端面的有符号距离",
                "reason": "ok 或首个失败项 axis_misaligned / lateral_offset / insufficient_depth",
                "frame_id": "两个物体共同的坐标系",
                "axis_tolerance_rad": "本次使用的同轴度容差",
                "position_tolerance_m": "本次使用的横向偏移容差",
                "min_insertion_depth_m": "本次使用的最小插入深度",
            },
            units={"axis_tolerance_rad": "rad", "position_tolerance_m": "m",
                   "min_insertion_depth_m": "m", "axis_error_rad": "rad",
                   "lateral_offset_m": "m", "insertion_depth_m": "m"},
            frame_requirement="inserted_object 与 receptacle 的 pose.frame_id 必须相同；"
                              "approach_direction 在该坐标系中表达。",
            unsupported_conditions=("物体坐标系不一致", "approach_direction/insertion_axis 为零向量",
                                    "无插入几何模型或传感器时不代表真实装配成功"),
            success_criteria=("三项布尔均按几何量计算，inserted 等于三者逻辑与",),
            scope=("仅验证几何关系（OBB 中心、尺寸、方向）；不执行插入动作、不做接触力或"
                   "真实装配质量评估。"),
            math_formula=("axis_err=acos(|a_ins·a_rec|); lateral=||Δ-(Δ·u)u||; "
                          "depth=Δ·u+h_rec(u)"),
            algorithm="把局部插入轴变换到共同坐标系，计算夹角、横向偏移与沿接近方向的深度。",
            exceptions=("VALIDATION_ERROR: 物体/方向/容差非法",),
            examples=({"inputs": {
                "inserted_object": {"$type": "ObjectState", "object_id": "peg",
                                    "pose": {"$type": "Pose", "position": [0, 0, 0.05],
                                             "frame_id": "base"},
                                    "dimensions": [0.02, 0.02, 0.10]},
                "receptacle": {"$type": "ObjectState", "object_id": "hole",
                               "pose": {"$type": "Pose", "position": [0, 0, 0],
                                        "frame_id": "base"},
                               "dimensions": [0.08, 0.08, 0.04]},
                "approach_direction": [0, 0, -1]},
                "outputs": {"inserted": True}},
                      ),
            implementation_type=ImplementationType.SOLVER,
            tags=["assembly", "insertion", "verification"],
        )

    def execute(self, inputs, context):
        inserted = inputs["inserted_object"]
        receptacle = inputs["receptacle"]
        for label, obj in (("inserted_object", inserted), ("receptacle", receptacle)):
            if not isinstance(obj, ObjectState) or not obj.valid:
                raise ValidationError(f"{label} 必须为有效 ObjectState")
        if inserted.pose.frame_id != receptacle.pose.frame_id:
            raise ValidationError("插入物体与目标坐标系不一致",
                                  inserted_frame=inserted.pose.frame_id,
                                  receptacle_frame=receptacle.pose.frame_id)
        approach = self._unit_vector(inputs["approach_direction"], "approach_direction")
        axis = self._unit_vector(inputs.get("insertion_axis", [0.0, 0.0, 1.0]),
                                 "insertion_axis")
        axis_tolerance = float(inputs.get("axis_tolerance_rad", 0.05))
        position_tolerance = float(inputs.get("position_tolerance_m", 0.005))
        min_depth = float(inputs.get("min_insertion_depth_m", 0.005))
        for name, value, lower, upper in (
                ("axis_tolerance_rad", axis_tolerance, 0.0, np.pi),
                ("position_tolerance_m", position_tolerance, 0.0, 1.0),
                ("min_insertion_depth_m", min_depth, -1e-12, 10.0)):
            if not np.isfinite(value) or value <= lower or value > upper:
                raise ValidationError(f"{name} 超出允许范围", value=value)

        R_ins = quat_to_rotmat(np.asarray(inserted.pose.orientation, dtype=float))
        R_rec = quat_to_rotmat(np.asarray(receptacle.pose.orientation, dtype=float))
        axis_ins = R_ins @ axis
        axis_rec = R_rec @ axis
        dot = float(np.clip(abs(np.dot(axis_ins, axis_rec)), -1.0, 1.0))
        axis_error = float(np.arccos(dot))

        delta = np.asarray(inserted.pose.position, dtype=float) - np.asarray(
            receptacle.pose.position, dtype=float)
        lateral_vec = delta - float(np.dot(delta, approach)) * approach
        lateral = float(np.linalg.norm(lateral_vec))

        half_rec = np.asarray(receptacle.dimensions, dtype=float) / 2.0
        local_approach = R_rec.T @ approach
        receptacle_radius = float(np.sum(np.abs(local_approach) * half_rec))
        depth = float(np.dot(delta, approach) + receptacle_radius)

        aligned = bool(axis_error <= axis_tolerance)
        position_ok = bool(lateral <= position_tolerance)
        depth_ok = bool(depth >= min_depth)
        inserted_ok = bool(aligned and position_ok and depth_ok)
        if not aligned:
            reason = "axis_misaligned"
        elif not position_ok:
            reason = "lateral_offset"
        elif not depth_ok:
            reason = "insufficient_depth"
        else:
            reason = "ok"
        return {
            "inserted": inserted_ok, "aligned": aligned, "position_ok": position_ok,
            "depth_ok": depth_ok, "axis_error_rad": axis_error,
            "lateral_offset_m": lateral, "insertion_depth_m": depth,
            "reason": reason, "frame_id": inserted.pose.frame_id,
            "axis_tolerance_rad": axis_tolerance,
            "position_tolerance_m": position_tolerance,
            "min_insertion_depth_m": min_depth,
        }

    @staticmethod
    def _unit_vector(value, name: str) -> np.ndarray:
        vector = np.asarray(value, dtype=float)
        if vector.shape != (3,) or not np.all(np.isfinite(vector)):
            raise ValidationError(f"{name} 必须为有限三维向量")
        norm = float(np.linalg.norm(vector))
        if norm <= 1e-12:
            raise ValidationError(f"{name} 不得为零向量")
        return vector / norm

    def verify(self, result, context=None):
        flags = ("inserted", "aligned", "position_ok", "depth_ok")
        ok = (all(isinstance(result.get(name), (bool, np.bool_)) for name in flags)
              and result.get("inserted") == (
                  result.get("aligned") and result.get("position_ok")
                  and result.get("depth_ok"))
              and np.isfinite(result.get("axis_error_rad", np.nan))
              and np.isfinite(result.get("lateral_offset_m", np.nan))
              and np.isfinite(result.get("insertion_depth_m", np.nan)))
        return VerificationInfo(bool(ok), {"insertion_assessment_consistent": bool(ok)})

# endregion

# endregion


# region L2 技能注册清单
ALL_SKILL_CLASSES = [
    # 感知 · 9 项
    DetectObjectSkill,
    EstimateObjectPoseSkill,
    GetSceneStateSkill,
    EstimateObjectDimensionsSkill,
    EstimateRobotStateSkill,
    PixelToWorldPointSkill,
    DepthToPointCloudSkill,
    SegmentObjectSkill,
    DetectContactSkill,
    # 决策 · 4 项
    SelectTargetObjectSkill,
    SelectGraspStrategySkill,
    SelectSkillSkill,
    DecideRecoveryActionSkill,
    # 规划 · 8 项
    ComputeGraspPoseSkill,
    SolveConstrainedIKSkill,
    PlanTrajectorySkill,
    ComputeLiftPoseSkill,
    ComputeTargetPoseSkill,
    ComputePlacementPoseSkill,
    PlanCartesianTrajectorySkill,
    CheckCollisionSkill,
    # 执行 · 7 项
    MoveToPoseSkill,
    ExecuteTrajectorySkill,
    GraspSkill,
    PlaceSkill,
    MoveToJointsSkill,
    OpenGripperSkill,
    CloseGripperSkill,
    # 反馈 · 11 项
    VerifyGraspSkill,
    VerifyPlacementSkill,
    VerifyStackSkill,
    VerifyLiftSkill,
    DiagnoseFailureSkill,
    CompareSceneChangesSkill,
    VerifyTargetPoseSkill,
    EvaluateTaskSuccessSkill,
    DetectObjectSlippageSkill,
    DetectCollisionEventSkill,
    VerifyInsertionSkill,
]
# endregion


if __name__ == "__main__":
    print(__doc__)
