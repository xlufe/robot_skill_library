# RobotSkillLibrary → RLL-Agent 离线 MCP 接口与整改说明

本文档面向 `RLL-agent` 联调方，基于 `tube_rack_to_centrifuge`（`exp_lib_1`，`skills.mode=offline`）历史轨迹的只读核验与离线整改结果，明确 MCP 接口契约、五层状态判定规则、离线能力边界、未评估风险及待联调项。

---

## 1. 历史事实核验与结论（未发现库内 IK 算法因果缺陷）

### 1.1 `exp_lib_1` 历史 MCP 调用统计（共 72 次）
- `execute_skill`：**25 次**（100% 为 `common.kinematics.inverse_kinematics_3d`，全部返回 `result.status="success"` 且 `outputs.status="CONVERGED"`；其中 **13 次唯一请求**、**12 次同 `context_id` 下完全重复请求**，重复调用耗时 **150.1 s / 303.8 s = 49.4%**）。
- `search_skills`：**28 次**（含 27 次安全停机/保护复位类检索与 1 次 `move joints execution`；修改前存在 **25 例误匹配**，包括 24 例保护复位查询误命中 `check_joint_limits` / `decide_recovery_action` 等弱相关技能，以及 `move joints execution` 因 `"move" in "remove"` 子串匹配误命中 `perception.remove_outliers`）。
- `list_skills`：**13 次**（8 唯一，5 重复）。
- `get_skill_metadata`：**5 次**（`inverse_kinematics_3d` compact/full、`execution.move_to_joints` full/compact、`decision.decide_recovery_action` full；后两者仅查元数据，0 次执行）。
- `create_context`：**1 次**（`execution_mode="offline"`，`robot_connected=false`，`available_execution_backends=["computation"]`）。

### 1.2 IK 端到端核验证据
- **受控模型覆盖范围**：25 次调用全部使用同一 9 自由度串联链 `g1_right_arm_with_body`（`kinematics_type="serial_chain"`），依次为：
  `idx01_body_joint1`（prismatic, m）、`idx02_body_joint2`（revolute, rad）、`idx61_arm_r_joint1` ~ `idx67_arm_r_joint7`（revolute, rad），末端偏移 `+0.073 m`（局部 +z）。
- **左臂未建模**：触发 `seq 72/73` 安全停机的 `idx26_arm_l_joint6`（达到 `1.7553 rad > 1.7400 rad`）**不在** 9 维 IK 模型中；模型内无任何 `arm_l` 关节。
- **独立 FK 回代与限位核对**：对 25 个历史解逐例做独立正运动学回代：
  - 位置误差 `3.81e-5 m ~ 3.34e-4 m`（均 `<= 0.002 m` 请求容差），与历史输出差 `<= 5.6e-17`；
  - 姿态误差 `2.96e-5 rad ~ 6.88e-4 rad`（均 `<= 0.01 rad` 请求容差），与历史输出差 `<= 5.6e-17`；
  - 全部 9 个受控关节均严格处于硬限位内，最小静态裕量 `0.0581 rad`（`idx66_arm_r_joint6`）~ `0.1184 rad`；
  - 13 组唯一请求离线确定性重跑全部 `CONVERGED`，关节解最大差异 `max_q_diff <= 8.18e-14`（无不可复现样本）。
- **历史输入缺失字段（夹具原样保留，未用默认值冒充）**：
  - `robot_model.base_frame`（原请求缺失，`codec.py` 默认为 `"base"`）
  - `robot_model.end_effector_frame`（原请求缺失，`codec.py` 默认为 `"ee"`）
  - `robot_model.capabilities`、`robot_model.max_velocity`（原请求缺失）
  - `target_pose.$type`、`target_pose.timestamp`（原请求缺失）
  - 首例（seq 26）省略 `seed_q`
- **结论与仍需运行时验证的假设**：
  - **结论**：未发现 `RobotSkillLibrary` 内部 IK 算法或编解码的因果缺陷；`seq 72/73` 的左臂超限与 `seq 109` 的 `PermissionDenied (safety_stop_active)` 属于单臂静态运动学模型之外的**整机耦合/动力学与运行时保护事件**，同时暴露了库内信息表达、能力边界提示与离线检索误匹配缺口。
  - **仍需运行时验证的假设**：(1) 躯干关节（`idx01`/`idx02`）加速与持续时间（`duration_s`）如何通过重力/惯性/关节耦合导致未受控左臂漂移超限；(2) 增加左臂主动保持或整机轨迹规划/限速约束后，仿真中是否不再触发 `idx26_arm_l_joint6` 看门狗；(3) 实际 Agent 轮次、token 消耗与任务成功率需通过双组实验验证。

---

## 2. 五层状态判定规则与失败分类

调用 `execute_skill` 后，**禁止仅凭 `result.status == "success"` 判定收敛、安全或任务完成**。请按以下五层语义读取 `diagnostics.status_layers`：

| 层级字段 | 取值 | 含义 |
|---|---|---|
| `mcp_call_succeeded` | `true / false` | MCP 调用与技能函数是否完成（不含异常） |
| `numerical_converged` | `true / false / null` | 数值求解器是否满足容差收敛（IK 须 `outputs.status == "CONVERGED"`） |
| `controlled_joints_static_limits` | `"satisfied" / "violated" / "not_evaluated"` | 仅针对 `robot_model.joint_names` 已建模关节的静态硬限位 |
| `whole_body_dynamic_safety` | 离线恒 `"not_evaluated"` | 未提供整机状态与动力学模型时一律标记为未评估，**严禁当作可安全执行** |
| `task_completed` | 离线恒 `"not_evaluated"` | 离线计算/检查不能证明物理或仿真任务完成 |
| `execution_authorized` | 离线恒 `false` | 离线技能结果不授权直接执行物理动作 |

### 六类非成功 / 失败分类（`diagnostics.outcome_category` 与 `error.failure_category`）

| 分类 (`outcome_category` / `failure_category`) | `result.status` | `error.error_code`（兼容 7 类） | `error.code`（兼容旧字段） | 典型触发场景 |
|---|---|---|---|---|
| `unknown_skill` | `failed` | `VALIDATION_ERROR` | `skill_not_found` | 未知 `skill_id` |
| `input_error` | `failed` | `VALIDATION_ERROR` / `OUT_OF_RANGE` | `validation_error` | 维度/顺序错、缺失 `target_pose.frame_id`、NaN/Inf、参数越界 |
| `unreachable` | `success`（IK 正常评估）或 `failed` | `null` 或 `UNREACHABLE` | `null` 或 `execution_failed` | `outputs.status == "GEOMETRICALLY_UNREACHABLE"` |
| `not_converged` | `success`（IK 正常评估）或 `failed` | `null` 或 `NUMERICAL_FAILURE` | `null` 或 `execution_failed` | `TIMEOUT` / `MAX_ITERATIONS` / `SINGULAR_STALL`（严禁把 `best_attempt_joint_positions` 当有效解） |
| `offline_unsupported` | `failed` | `UNSUPPORTED_OPERATION` | `backend_unavailable` | `offline` 模式下调用 `execution.*` 或 mock 观测技能 |
| `backend_error` | `failed` | `INTERNAL_ERROR` | `backend_error` / `execution_failed` | 注入的 `RobotAdapter` 抛异常或运行时后端故障 |

---

## 3. 最小请求与响应样例

### 3.1 `search_skills`：保护复位查询（能力边界 + 零误匹配）
请求：
```json
{"query": "safety_stop clear reset recover", "top_k": 10}
```
响应（关键字段）：
```json
{
  "skills": [],
  "query": "safety_stop clear reset recover",
  "total": 0,
  "match_mode": "no_match",
  "execution_mode": "offline",
  "message": "No safety_stop reset/clear/unlock skill exists in RobotSkillLibrary; static limit checks and rule-based recovery advice cannot clear RLL Runtime protection.",
  "capability_boundary": {
    "requested_capability": "runtime_safety_stop_reset",
    "supported": false,
    "can_clear_rll_runtime_protection": false,
    "execution_mode": "offline",
    "capability_distinction": {
      "static_check": "...",
      "recovery_advisor": "...",
      "offline_simulation": "...",
      "runtime_control": "..."
    },
    "next_step_diagnostics": [
      "Inspect the external RLL Runtime / robot backend safety_triggered event reason and joint violation details.",
      "Check whether unmodeled joints (e.g., opposite arm joints omitted from a single-arm IK model) or torso coupling triggered runtime protection.",
      "Do not loop calling MCP search_skills/list_skills for a safety_stop reset tool: no reset or unlock skill exists in RobotSkillLibrary."
    ]
  }
}
```

### 3.2 `search_skills`：正常关节限位查询（保留正常检索）
请求：
```json
{"query": "check joint limits", "top_k": 5}
```
响应首条：
```json
{
  "skill_id": "common.kinematics.check_joint_limits",
  "capability_kind": "static_check",
  "offline_supported": true,
  "available_in_current_mode": true
}
```

### 3.3 `get_skill_metadata(mode="compact")`：离线可用性与参数说明
请求：
```json
{"skill_id": "execution.move_to_joints", "mode": "compact"}
```
响应（关键字段）：
```json
{
  "metadata_mode": "compact",
  "skill_id": "execution.move_to_joints",
  "implementation_type": "controller",
  "capability_kind": "runtime_control",
  "offline_supported": false,
  "available_in_current_mode": false,
  "coordinate_conventions": {"length_unit": "m", "angle_unit": "rad", "quaternion_order": "xyzw"},
  "safety_and_scope_note": "Requires connected RobotAdapter (--mode mock or --mode simulation); returns UNSUPPORTED_OPERATION in offline mode and cannot clear external RLL Runtime safety_stop."
}
```

### 3.4 `execute_skill`：三维 IK 收敛与诊断摘要
请求（最小字段，推荐显式提供 `robot_model.base_frame` 与 `end_effector_frame`）：
```json
{
  "skill_id": "common.kinematics.inverse_kinematics_3d",
  "context_id": "<context_id>",
  "inputs": {
    "target_pose": {"position": [0.7385, -0.5999, 0.665], "orientation": [1.0, 0.0, 0.0, 0.0], "frame_id": "base"},
    "robot_model": {"name": "g1_right_arm_with_body", "dof": 9, "kinematics_type": "serial_chain", "base_frame": "base", "end_effector_frame": "right_tcp", "joint_names": ["..."], "joints": ["..."], "end_effector_offset": [["..."]]},
    "mode": "full_pose",
    "position_tolerance": 0.002,
    "orientation_tolerance": 0.01,
    "random_starts": 30,
    "timeout_s": 20,
    "large_rotation_correction": true,
    "seed_q": [0.17, 0.54, 1.07, -0.26, -0.28, 1.28, -0.73, -1.49, 0.19]
  }
}
```
响应（关键诊断字段）：
```json
{
  "run_id": "<uuid>",
  "context_id": "<context_id>",
  "result": {
    "status": "success",
    "outputs": {"status": "CONVERGED", "converged": true, "joint_positions": ["..."], "position_error_m": 6.62e-05, "orientation_error_rad": 1.26e-04}
  },
  "error": null,
  "diagnostics": {
    "execution_mode": "offline",
    "outcome_category": "converged",
    "cache_hit": false,
    "status_layers": {
      "mcp_call_succeeded": true,
      "numerical_converged": true,
      "controlled_joints_static_limits": "satisfied",
      "whole_body_dynamic_safety": "not_evaluated",
      "task_completed": "not_evaluated",
      "execution_authorized": false
    },
    "model_coverage": {
      "model_name": "g1_right_arm_with_body",
      "dof": 9,
      "modeled_joint_names": ["idx01_body_joint1", "idx02_body_joint2", "idx61_arm_r_joint1", "..."],
      "whole_body_state_provided": false,
      "dynamics_model_provided": false
    },
    "joint_limit_margins": {
      "evaluated_on": "solution",
      "within_limits": true,
      "min_margin": 0.0778,
      "min_margin_joint": "idx02_body_joint2",
      "min_margin_unit": "rad",
      "min_margin_by_unit": {"m": {"value": 0.1699, "joint": "idx01_body_joint1"}, "rad": {"value": 0.0778, "joint": "idx02_body_joint2"}}
    },
    "unchecked_items": [
      "unmodeled_joints",
      "whole_body_kinematic_coupling",
      "whole_body_dynamic_safety",
      "self_collision_and_environment_collision",
      "trajectory_continuity_and_execution_duration",
      "physical_task_completion"
    ]
  }
}
```

### 3.5 `execute_skill`：离线调用控制技能被拒绝
请求：`{"skill_id": "execution.move_to_joints", "context_id": "<context_id>", "inputs": {"joint_positions": [0, 0, 0]}}`
响应：`result.status="failed"`, `error.error_code="UNSUPPORTED_OPERATION"`, `error.failure_category="offline_unsupported"`, `error.code="backend_unavailable"`, `error.recoverable=false`。

---

## 4. 离线能力表（共 78 个注册技能）

| 能力类别 (`capability_kind`) | 技能数量 | `offline` 可执行 | 代表技能 | 能力边界 |
|---|---:|---|---|---|
| `offline_computation` | 40 | **是** | `common.kinematics.inverse_kinematics_3d`, `forward_kinematics_3d`, `compute_jacobian_6d`, `common.geometry.*`, `common.math.*`, `planning.plan_trajectory`, `perception.*`（几何/点云纯计算）, `decision.select_*` | 纯计算/规则；仅支持同 Context 确定性 `common.*` 纯计算缓存；不评估整机动态安全 |
| `static_check` | 22 | **是** | `common.kinematics.check_joint_limits`, `check_reachability_3d`, `common.verification.*`, `planning.check_collision`, `feedback.*`, `perception.detect_contact` | 仅静态数值/包围盒/状态快照检查；不读写实时机器人、不清除安全锁 |
| `recovery_advisor` | 1 | **是** | `decision.decide_recovery_action` | 仅基于错误文本给出 `retry/replan/abort` 建议（急停类返回 `abort`），**不能清除或复位 `safety_stop`** |
| `offline_simulation` | 4 | **否**（需 `--mode mock/simulation`） | `perception.detect_object`, `estimate_object_pose`, `estimate_object_dimensions`, `get_scene_state` | 依赖有效 `world_state` 快照；`offline` 模式返回 `UNSUPPORTED_OPERATION` |
| `runtime_control` | 11 | **否**（需 `--mode mock/simulation`） | 7 个 `execution.*`、`perception.estimate_robot_state`、3 个 `workflow.*` | 依赖连接 `RobotAdapter`；`offline` 模式返回 `UNSUPPORTED_OPERATION`；**全库不存在解除 RLL Runtime 安全锁的接口** |

---

## 5. 未评估的风险与明确限制

1. **未建模关节与整机耦合**：单链 `serial_chain` IK 仅覆盖 `robot_model.joints`，无法评估对侧臂（如 `idx26_arm_l_joint6`）、夹爪或躯干运动引起的未受控肢体位移。
2. **动力学与看门狗**：离线 IK 不包含质量/惯量、重力矩、关节速度/加速度上限与执行时长，无法预测运行时看门狗或力矩/限位保护触发。
3. **碰撞与接触**：IK 不检查自碰撞、连杆-环境碰撞或夹持接触摩擦。
4. **裸向量关节顺序限制**：当调用方以裸数组（无关节名列表）传入 `seed_q` 或 `joint_positions` 时，服务层**无法识别调用方是否调换了关节顺序**，只能严格按 `robot_model.joint_names` 顺序解释（仅在维度错误或 `robot_model.joint_names` 与 `joints[i].name` 名称顺序不一致时拒绝）。
5. **固定回放边界**：独立 MCP 回放统计只能验证接口、检索与纯计算耗时/缓存表现，不能直接推导真实双组实验中的轮次、token 消耗或物理任务成功率。

---

## 6. 待 RLL-Agent 联调项

1. **显式补齐坐标系元数据**：构造 `robot_model` 时显式填写 `base_frame` 与 `end_effector_frame`，并在 `target_pose` 中始终显式传入 `frame_id`（三维运动学已强制拒绝缺失 `target_pose.frame_id` 的请求）。
2. **按五层状态决策**：消费 `diagnostics.status_layers`、`diagnostics.outcome_category` 与 `diagnostics.joint_limit_margins`；仅当 `numerical_converged == true` 时采纳 `joint_positions`，并在送入 RLL Runtime 执行前结合整机状态/时长/未建模关节约束做运行时安全校验。
3. **遵循能力边界，避免无效检索循环**：当 `search_skills` 返回 `capability_boundary.supported == false`（如 `safety_stop` 复位查询或 `offline` 模式下的 `execution.*` 控制查询）时，停止重复检索并转入 RLL Runtime 侧事件诊断；智能体重试上限由 `RLL-agent` 负责。
4. **减少重复 IK 计算**：同 `context_id` 下完全相同的确定性 `common.*` 请求现由服务端按 Context 局部缓存（不跨 Context/场景，不缓存超时或有副作用操作），同时建议 `RLL-agent` 侧在 `solve_all` 与执行阶段复用已求解结果，避免二次调用。
5. **双组实验验证**：使用带/不带技能库的双组在线仿真实验验证最终轮次、token 与任务成功率。
