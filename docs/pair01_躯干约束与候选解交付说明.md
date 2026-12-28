# RobotSkillLibrary `pair01_s42` 躯干约束与候选解整改交付说明

> 基线任务：`tube_rack_to_centrifuge`（seed 42，任务指纹 `bab1d7cc2a88650e`），只读对照 `RLL-agent/runs/pair01_with_lib_s42`、`pair01_no_lib_s42` 及 `RLL-agent/_runs/retest_igLh3A/`。不与历史 `exp_lib_1` 混淆。

---

## 1. 真实基线与故障根因核验（P0-1）

1. **首次成功预抓取 IK 与首个 `move_joints` 精确匹配**：
   - `pair01_with_lib_s42/trace.jsonl` 中，**`seq 56`** 为首次成功预抓取 IK，其 9 维输出与 **`act_1798189405397_3`**（首个 `move_joints`，`sim_time=116.241667`）逐位一致（`idx01_body_joint1=0.179323 m`，`idx02_body_joint2=1.373301 rad`，相对初始状态 `start_q=[0.169961, 0.542735, ...]` 俯仰角变化 `+0.8306 rad`）。
   - `robot_model` 为 `g1_right_arm_with_body`（9 DOF：躯干 2 关节 + 右臂 7 关节），**不含左臂（`arm_l`/`gripper_l`）与 `static_lab_centrifuge`**。该组在回放约 `1.1417 s` 时出现 `static_lab_centrifuge/gripper_l_inner_link4` 接触；原日志躯干最终误差 `+0.19593 m` / `-0.11805 rad`。
   - 无库组 `pair01_no_lib_s42` 仅作风险参照（`act_1798190095665_2`，回放约 `1.4083 s` 同处接触，躯干误差 `+0.15354 m` / `-0.10713 rad`），无真实 MCP 请求。
2. **`seq 32/33` Pose 字段校验错误根因**：
   - `seq 32` 调用方在 `target_pose` 中传入了 `"quaternion": [1.0, 0.0, 0.0, 0.0]` 而非协议字段 `"orientation"`，导致 `codec.py` 严格校验拒绝（`seq 33` 报错）。
   - **整改**：保留严格校验（**禁止静默忽略或自动吞掉未知姿态字段**），并在 [codec.py](file:///D:/桌面/mind_workroom/lib/robot_skill_library/robot_skill_mcp/codec.py) 中返回精确字段路径（`target_pose.quaternion`）、允许字段列表（`allowed_fields`）、针对性提示（`hint`）与最小可用示例（`minimal_example`）；同时在 `get_skill_metadata(mode="compact")` 中增加 `wire_schemas.Pose`。
3. **已有求解器参数真实作用核实（P0-2）**：
   - `seed_q`：仅作为 `seed_index=1` 附加起点，不影响步长目标或候选排序。
   - `joint_weights`（`W_q`）：仅在 DLS 步长正规化 `||W_q S⁻¹ Δq||²` 中抑制每步增量；随机起点仍均匀采样全限位区间，且旧排序仅看位姿残差 `cost`。
   - `joint_scales`（`S`）：用于 Jacobian 列归一化与候选去重尺度，不约束躯干位移。
4. **历史 `exp_lib_1` 11 组碰撞参照**：
   - 脱敏保存于 [tests/fixtures/pair01_s42/known_collision_11.json](file:///D:/桌面/mind_workroom/lib/robot_skill_library/tests/fixtures/pair01_s42/known_collision_11.json)（1 主解 + 10 备选，来自 24 个去重候选，躯干范围 `idx01 ∈ [0.1413, 0.3757] m`、`idx02 ∈ [1.2383, 1.5708] rad`）。不能据此推断其余 13 个去重候选均碰撞或任务不可达。

---

## 2. 新旧接口差异（向后兼容）

| 项目 | 旧接口（V9.2 基线，完全保留） | 新扩展（可选，通过元数据发现） |
|---|---|---|
| 核心技能 ID | `common.kinematics.inverse_kinematics_3d` | 不变 |
| 核心参数 / 输出数 | 17 个核心参数 / 31 个固定输出键（`joint_positions`、`alternatives`、`candidate_count` 等） | 保持 **17 / 31** 不变；旧客户端零改动、默认行为零变化 |
| 可选硬约束输入 | 无 | `fixed_joints`（`{name: val}`，真自由子空间 DLS，保留完整串联链与 TCP，零漂移）、`joint_bounds`（`[min,max]` 或 `{min,max,max_delta,delta_min,delta_max}`，只收窄不放宽模型限位）、`constraint_stages`（调用方显式授权的分级放宽阶段，共享总 `timeout_s`，严禁放宽顶层硬约束） |
| 可选参考与排序输入 | 仅按位姿残差 `cost` 排序 | `reference_q`（向量或完整 `{name: val}` 映射）、`candidate_ranking`（`priority_joints`、`diversity_joints`、`displacement_scales`、`weights`、`diversity_weight`；按量程/正尺度无量纲化，**严禁直接把米和弧度相加**，仅在满足位姿容差与硬约束的有效候选中做确定性 MMR 多样性排序） |
| 元数据发现与降级 | `get_skill_metadata(mode='compact'/'full')` | 新增 `extensions.optional_inputs`、`extensions.fallback` 及 `wire_schemas.Pose`；旧库无 `extensions` 时客户端可自动降级到 `seed_q + include_alternatives=true + max_solutions<=10` |
| 诊断与长度保护 | `diagnostics.status_layers` | 新增 `diagnostics.ik_constraints`（`stage_used`、`stages_attempted`、`failure_reason`、`fixed_joints_verified`、`max_fixed_joint_drift`、`displacement_summary`（分 m/rad）、`returned_alternatives_count`、`collision_checked="not_evaluated"`）；响应超 11,500 字符时仅压缩冗余文本诊断，**永不截断候选关节向量** |
| 纯计算缓存 | 按 Context 隔离 | 缓存键自动包含 `fixed_joints`、`joint_bounds`、`constraint_stages`、`reference_q`、`candidate_ranking`、`seed_q`、`robot_model`；永不跨 Context 复用 |

---

## 3. 同一真实请求 9 组策略实测对比（P1-1）

固定输入：`pair01_with_lib_pre`（目标 `[0.7385, -0.5999, 0.665]`，四元数 `[1, 0, 0, 0]`，`frame_id="base"`，位置容差 `0.002 m`，姿态容差 `0.02 rad`，总预算 `timeout_s=20.0`，`start_q` 躯干为 `idx01=0.1700 m, idx02=0.5427 rad`）。全部收敛解均经独立 FK 回代验证。完整 JSON 见 [docs/pair01_torso_benchmark.json](file:///D:/桌面/mind_workroom/lib/robot_skill_library/docs/pair01_torso_benchmark.json)。

| 策略 | 状态 | 命中阶段 | 去重候选 (备选) | 主解 `Δidx01` (m) | 主解 `Δidx02` (rad) | 返回 `idx02` 范围 (rad) | 最小限位余量 (m / rad) | 独立 FK | 耗时 (s) | 响应长度 (chars, ≤12000) |
|---|---|---|---:|---:|---:|---|---:|---|---:|---:|
| `1_original_legacy` | `CONVERGED` | `default` | 22 (0) | +0.0094 | +0.8306 | `[1.3733, 1.3733]` | 0.1793 / 0.0363 | True | 13.48 | 5,832 |
| `2_current_seed_alts_legacy` | `CONVERGED` | `default` | 22 (10) | +0.0094 | +0.8306 | `[1.2383, 1.5708]` | 0.1793 / 0.0363 | True | 13.95 | 9,086 |
| `3_fixed_torso_7dof` | `TIMEOUT` | `constrained` | 0 (0) | - | - | - (`best_pos=0.0224m, best_ori=0.410rad`) | - | - | 20.00 | 5,212 |
| `4_lift_only_b2_fixed` | `TIMEOUT` | `constrained` | 0 (0) | - | - | - (`best_pos=0.0130m, best_ori=0.313rad`) | - | - | 20.01 | 5,229 |
| `5_pitch_only_b1_fixed` | `CONVERGED` | `constrained` | 25 (10) | **0.0000** | +0.7466 | `[1.2421, 1.4859]` | **0.1700 / 0.2357** | True | **8.83** | 8,649 |
| `6_bounded_9dof_tight_infeasible` (`Δb2≤+0.50`) | `TIMEOUT` | `constrained` | 0 (0) | - | - | - (`best_pos=0.0022m, best_ori=0.058rad`) | - | - | 20.00 | 5,392 |
| `7_bounded_9dof_feasible` (`Δb1±0.12, Δb2≤+0.75`) | `CONVERGED` | `constrained` | 5 (4) | -0.0097 | **+0.6782** | **`[1.2209, 1.2927]`** | **0.1602 / 0.1654** | True | 20.00 | 6,753 |
| `8_staged_escalation_shared_20s` | `CONVERGED` | `bounded_9dof` | 4 (3) | -0.0097 | **+0.6782** | **`[1.2209, 1.2927]`** | **0.1602 / 0.1654** | True | **13.01** | 7,144 |
| `9_unconstrained_9dof_ranked_diverse` | `CONVERGED` | `default` | 22 (10) | +0.1182 | +0.8307 | `[1.2383, 1.5463]` | 0.2618 / 0.1328 | True | 12.87 | 8,724 |

### 是否扩大了可选构型范围（客观结论）
- **是，有明确数值证据**：
  1. 在已知 11 个碰撞参照解（`idx02 ∈ [1.2383, 1.5708] rad`）的基础上，受限九维策略（`7_bounded_9dof_feasible` 与 `8_staged_escalation_shared_20s`）产出了 **`idx02 = 1.2209 rad`（`Δidx02 = +0.6782 rad`）** 的更小俯仰角有效解，且最小旋转限位余量由 `0.0363 rad` 提升至 `0.1654 rad`（4.5×）。
  2. 仅开放转动策略（`5_pitch_only_b1_fixed`）在 **0.0000 m 升降零漂移** 的约束下产出 25 个有效候选（8.83 s），最小旋转限位余量提升至 `0.2357 rad`（6.5×）。
  3. 同时诚实保留了失败证据：对于该预抓取目标，**完全固定双躯干（7-DOF）与仅开放升降（固定 `idx02=0.5427`）均不可行**（最优尝试仍留 `0.013~0.022 m` 位置误差与 `0.31~0.41 rad` 姿态误差），求解器绝不静默放宽约束或把 `best_attempt` 伪装成有效解。
- **重要边界**：上述全部候选仅通过了 9-DOF 串联链正运动学与静态硬限位验证，**`collision_checked = "not_evaluated"`**；**必须经 RLL-agent 在同一完整 MuJoCo 场景（含左臂与离心机）回放后，方可标记是否无碰撞**。

---

## 4. Agent 可直接读取的主解与备选解样例 & 最小调用命令

### 4.1 最小调用命令（离线 MCP 分级约束示例）
```json
{
  "tool": "execute_skill",
  "arguments": {
    "skill_id": "common.kinematics.inverse_kinematics_3d",
    "context_id": "<context_id>",
    "inputs": {
      "target_pose": {"position": [0.7385, -0.5999, 0.665], "orientation": [1.0, 0.0, 0.0, 0.0], "frame_id": "base"},
      "robot_model": "<g1_right_arm_with_body>",
      "mode": "full_pose",
      "position_tolerance": 0.002,
      "orientation_tolerance": 0.02,
      "timeout_s": 20.0,
      "large_rotation_correction": true,
      "include_alternatives": true,
      "max_solutions": 10,
      "reference_q": [0.169961, 0.542735, 1.073546, -0.261073, -0.279974, 1.284011, -0.729981, -1.494995, 0.188001],
      "seed_q": [0.169961, 0.542735, 1.073546, -0.261073, -0.279974, 1.284011, -0.729981, -1.494995, 0.188001],
      "candidate_ranking": {
        "priority_joints": ["idx01_body_joint1", "idx02_body_joint2"],
        "diversity_joints": ["idx01_body_joint1", "idx02_body_joint2"],
        "diversity_weight": 0.35
      },
      "constraint_stages": [
        {"name": "fixed_torso", "fixed_joints": {"idx01_body_joint1": 0.169961, "idx02_body_joint2": 0.542735}, "random_starts": 12, "timeout_s": 3.0},
        {"name": "lift_only", "fixed_joints": {"idx02_body_joint2": 0.542735}, "random_starts": 12, "timeout_s": 3.0},
        {"name": "bounded_9dof", "joint_bounds": {"idx01_body_joint1": {"max_delta": 0.12}, "idx02_body_joint2": {"delta_min": -0.20, "delta_max": 0.75}}, "random_starts": 30, "timeout_s": 7.0},
        {"name": "pitch_only", "fixed_joints": {"idx01_body_joint1": 0.169961}, "random_starts": 30, "timeout_s": 7.0}
      ]
    }
  }
}
```

### 4.2 Agent 可读主解与备选解样例（来自 `7_bounded_9dof_feasible` / `5_pitch_only_b1_fixed`，顺序与 `joint_names` 一一对应）
- **低俯仰受限九维主解**（`idx01=0.1602 m`, `idx02=1.2209 rad`, `pos_err=4.04e-4 m`, `ori_err=1.26e-4 rad`, `collision_checked="not_evaluated"`）：
  `[0.16024213484215946, 1.2209154806899623, 2.814012510312703, -0.6930792485119556, -0.2625424148118164, -0.010751744647511602, 0.2453856360060785, 1.5746243268783877, 2.2612644953398826]`
- **受限九维备选解 #1**（`idx01=0.2634 m`, `idx02=1.2927 rad`）：
  `[0.2633588720119072, 1.292735, 2.58726297933715, -0.7390638155122292, 1.070198113834925, 0.12825567424945716, -0.8455229877254429, 1.4594653898379173, 2.1919759335007414]`
- **升降零漂移主解**（`5_pitch_only_b1_fixed`，`idx01=0.169961 m` 零漂移，`idx02=1.2893 rad`）：
  `[0.169961, 1.2893387270739072, -0.11848920811634778, 0.612219299671957, 0.7524109504072306, 0.2516174718523235, -0.8832949918936577, -1.5043432865379887, -0.7702924132547752]`
- **升降零漂移备选解（最小俯仰）**（`idx01=0.169961 m` 零漂移，`idx02=1.2421 rad`）：
  `[0.169961, 1.2420972235511685, -0.32961031596460455, 0.6168715579066503, 1.6305710381734657, 0.18108821966787472, -1.628330485584507, -1.5823802795340758, -0.7719702032299933]`

---

## 5. 待 RLL-Agent 联调项

1. **完整场景碰撞预演**：将 `7_bounded_9dof_feasible`（`idx02=1.2209 rad`）与 `5_pitch_only_b1_fixed`（零升降漂移 11 组候选）送入 RLL-agent 完整 MuJoCo 场景回放（含左臂停放策略与离心机几何），验证是否消除 `gripper_l_inner_link4` 干涉。
2. **启用备选解与扩展探测**：先读 `get_skill_metadata(mode="compact")` 确认 `extensions.optional_inputs` 与 `wire_schemas.Pose`（用 `orientation` 而非 `quaternion`），开启 `include_alternatives=true`、`max_solutions<=10`。
3. **依据阶段失败原因决策**：当 `fixed_torso` / `lift_only` 返回 `failure_reason="no_solution_under_constraints"` 或 `"budget_exhausted"` 时，结合左臂停放或任务位姿微调决策，不把 `best_attempt` 当作有效解执行。
4. **性能结论口径**：离线单组收敛率或单组 Token 变化不构成任务性能提升结论，最终效果交由配对双组在线实验验证。
