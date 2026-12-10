"""skills.execution.skills — 执行技能（通过 RobotAdapter 接口，不绑定具体 SDK）。

职责：接收 Planning 输出（关节解 / 轨迹），调用 RobotAdapter 执行。
不在此重复求解 IK（P1-A）。
"""
from __future__ import annotations

import numpy as np

from core import (
    BaseSkill, SkillMetadata, SkillCategory, SkillLevel, ImplementationType,
    JointVector, Pose, RobotState, Trajectory, VerificationInfo, ValidationError,
    ConfigurationError, SkillParameter, quat_conjugate, quat_multiply,
)
from common.kinematics import forward_kinematics, forward_kinematics_3d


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
