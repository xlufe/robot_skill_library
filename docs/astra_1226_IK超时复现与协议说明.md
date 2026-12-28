# `astra_1226_170609_with` 三维 IK 超时复现、诊断与 RLL 协调者协议说明

> 只读证据：`/home/xlufe/rll_full/RLL-agent/runs/astra_1226_170609_with/trace.jsonl`（共 326 行、50 次 `mcp_call`，其中 28 次 `common.kinematics.inverse_kinematics_3d`）。  
> 任务指纹：`a84a8123bff02946` | 任务 `seed`：`42` | 求解器固定随机种子 `RANDOM_SEED`：`7`（二者职责完全独立，以下分开报告）。  
> 本轮严格仅修改 `robot_skill_library`，不混入 `pair01_s42`，不修改任何 `RLL-agent` 归档。

---

## 1. 结论摘要（P0 / P1）

1. **历史超时 100% 稳定复现，非求解器算法缺陷**：
   - 原运行 28 次 IK 调用中 **26 次 `CONVERGED`、2 次 `TIMEOUT`（`seq 64`、`seq 77`）**。
   - 使用相同脱敏离线样本（[tests/fixtures/astra_1226_170609/ik_28_calls.json](file:///D:/桌面/mind_workroom/lib/robot_skill_library/tests/fixtures/astra_1226_170609/ik_28_calls.json)）在同环境 Ubuntu-26.04 离线 MCP 重放后：**`26/28` `CONVERGED`、`2/28` `TIMEOUT`（`seq 64`、`seq 77`），历史超时复现 `True`，未复现项 `0`，原收敛样本退化 `0`，全部有效候选通过独立 FK + 限位 + 固定关节零漂移校验（100%）**。
2. **根因定位**：
   - `seq 64`（历史 `8005.98 ms`，复现 `8002.48 ms`）与 `seq 77`（历史 `8006.39 ms`，复现 `8002.18 ms`）均在 `timeout_s=8.0`、`random_starts=20`（共 22 个起点：`home` + `seed_q` + 20 个随机起点）、`position_tolerance=0.002 m`、`orientation_tolerance=0.02 rad` 下施加了硬约束 **`fixed_joints={"idx02_body_joint2": 0.542735}`**。
   - **单因素消融证明并非 8s 预算过小导致的误杀**：将 `seq 64` 仅去掉超时限制（`timeout_s=None`）跑完全部 22 个起点（耗时 `22247.46 ms`）仍无一收敛，返回 **`MAX_ITERATIONS`**（`seed_status_counts={"SEED_MAX_ITERATIONS": 22}`、`candidate_count=0`、`best_attempt_position_error_m=0.01302 m > 0.002 m`、`best_attempt_orientation_error_rad=0.31247 rad > 0.02 rad`）。仅做诊断对照移除 `fixed_joints` 后，求解器在 `idx02_body_joint2=1.373433 rad` 处仅需 6 步即收敛（说明固定 `0.542735 rad` 时该目标构型在给定容差内无可行解）。
   - **超时发生阶段与 `300` 语义**：MCP 协议编解码开销仅约 `1–5 ms`；起点生成 `< 1 ms`；无任何已收敛候选被丢弃（`converged_candidates_preserved=0`；而同轨迹中有 6 条本来收敛的调用 `seq 59/60/72/73/175/212` 在后续随机起点阶段触发 `budget_exhausted=True` 时，全部保留了 11–14 个有效候选并返回 `CONVERGED`）。`seq 64`/`seq 77` 每个起点在约束边界高阻尼（`final_damping=1000.0`）下做微小步长下降，耗尽单起点上限 `300` 次迭代（约 `0.9–1.0 s/seed`），前 8 个起点以 `SEED_MAX_ITERATIONS` 结束，第 9 个起点在 `8.0007 s` 触发全局截止（`SEED_DEADLINE_INTERRUPTED`）。`outputs.iterations=300`（或 `seq 77` 某次选中第 156 步最佳尝试 `iterations=156`）语义为**所选位形（`best_attempt` 或主解）在其对应 seed 内的迭代序号**，而非全部起点累计迭代次数。
   - **`position_error_m` / `orientation_error_rad` 为 `null` 的原因**：按 V9.2 契约，解残差仅在 `converged=True` 时填充；未收敛或超时时**严禁伪造可执行解或填 0**，`best_attempt_*` 明确作为只读诊断近似值。
3. **本轮代码整改（最小可加性诊断，保留原求解算法与契约）**：
   - **保留原求解器核心与 V9.2 契约**：不改动 `_solve_ik_internal` 数值迭代、不放宽容差、不移除 `fixed_joints`、不默认调高 `timeout_s`，`17` 个核心输入参数与 `31` 个固定输出键保持 100% 不变。
   - 在 [common/kinematics/core_3d.py](file:///D:/桌面/mind_workroom/lib/robot_skill_library/common/kinematics/core_3d.py) 的诊断报告与 [robot_skill_mcp/diagnostics.py](file:///D:/桌面/mind_workroom/lib/robot_skill_library/robot_skill_mcp/diagnostics.py) 的可选 `diagnostics.ik_diagnostics` 中显式补充：`executable_solution_available`、`missing_residual_reason`、`best_attempt_diagnostic_only`、`iterations_meaning`、`seeds_planned`、`seeds_started`、`converged_candidates_preserved`、`budget_exhausted`、`solver_random_seed=7`，复用同单调时钟读数并清除重复字典键。响应全量受控在 `<= 9,661` 字符（低于 RLL `12,000` 上限）。

---

## 2. 复现环境、随机源与夹具审计（P0-1 / P0-2）

| 项目 | 实测值 |
|---|---|
| 操作系统 / 内核 | `Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.43`（Ubuntu 26.04） |
| CPU | `13th Gen Intel(R) Core(TM) i7-13700H`（20 逻辑核） |
| 运行时 | `Python 3.12.16` / `NumPy 2.5.5` / `execution_mode="offline"` |
| 任务指纹 / 任务种子 | `task_fingerprint="a84a8123bff02946"` / `task_seed=42` |
| 求解器内部种子来源 | `common.kinematics.core_3d.RANDOM_SEED = 7`（`np.random.default_rng(7)` 生成各随机起点） |
| 夹具与完备性审计 | [ik_28_calls.json](file:///D:/桌面/mind_workroom/lib/robot_skill_library/tests/fixtures/astra_1226_170609/ik_28_calls.json)：`28` 条 IK 调用（来自 `50` 次 `mcp_call`）、`5` 组去重 9-DOF `robot_model`（均 `joints` 顺序 `idx01(m), idx02..idx67(rad)`、`frame_id="base"`、`xyzw` 单位四元数）、`truncated_count=0`、`redacted_count=0`、`unreplayable_count=0` |

---

## 3. 28 条样本逐项前后对照（P0-2 / 交付门槛）

- **汇总指标**（详见 JSON 报告 [docs/astra_1226_ik_replay_report.json](file:///D:/桌面/mind_workroom/lib/robot_skill_library/docs/astra_1226_ik_replay_report.json)）：
  - **历史（Before）**：`26/28 CONVERGED`，`2/28 TIMEOUT`，端到端耗时**中位数 `5368.65 ms`**，**P95 `8009.64 ms`**（含 3 次纯缓存命中）。
  - **重放（After，WSL 离线 MCP）**：`26/28 CONVERGED`，`2/28 TIMEOUT`，端到端耗时**中位数 `5311.68 ms`**（非缓存中位数 `5423.29 ms`），**P95 `8004.05 ms`**（非缓存 P95 `8004.24 ms`），**未复现项 `0`**，**原收敛退化 `0`**，**独立 FK 全检通过 `True`（`100%`）**，**最大序列化字符数 `9661 <= 11500`**。

| `seq` | 约束/特征 | Before 状态 | Before 耗时 (ms) | Before iter / cands | Before pos/ori 误差 | After 状态 | After 耗时 (ms) | Solver (s) | After iter / seeds | After cands | After pos/ori 误差 | 缓存命中 / 预算耗尽 | 缺失残差原因 | 独立 FK 校验 | 响应字符 |
|---:|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|---|---|---:|---:|
| 59 | 无固定关节 | `CONVERGED` | 8009.33 | 10 / 11 | 0.000067 / 0.000059 | `CONVERGED` | 8004.50 | 8.0011 | 10 / `22/22` | 13 | 0.000067 / 0.000059 | `False` / `True` | `-` | `True` (11解) | 9659 |
| 60 | 无固定关节 | `CONVERGED` | 8009.31 | 10 / 13 | 0.000067 / 0.000059 | `CONVERGED` | 8003.07 | 8.0008 | 10 / `22/22` | 13 | 0.000067 / 0.000059 | `False` / `True` | `-` | `True` (11解) | 9660 |
| 62 | `fixed={b1:0.1700}` | `CONVERGED` | 5149.16 | 11 / 17 | 0.000455 / 0.000494 | `CONVERGED` | 4809.35 | 4.8039 | 11 / `22/22` | 17 | 0.000455 / 0.000494 | `False` / `False` | `-` | `True` (11解) | 9278 |
| **64** | **`fixed={b2:0.5427}`** | **`TIMEOUT`** | **8005.98** | **300 / 0** | **`- / -`** | **`TIMEOUT`** | **8002.48** | **8.0007** | **300 / `9/22`** | **0** | **`- / -` (`bpe=0.01304`)** | **`False` / `True`** | `timeout_no_converged_solution` | n/a | 5935 |
| 72 | 无固定关节 | `CONVERGED` | 8008.21 | 10 / 11 | 0.000067 / 0.000059 | `CONVERGED` | 8003.19 | 8.0013 | 10 / `22/22` | 13 | 0.000067 / 0.000059 | `False` / `True` | `-` | `True` (11解) | 9658 |
| 73 | 无固定关节 | `CONVERGED` | 8006.48 | 10 / 11 | 0.000067 / 0.000059 | `CONVERGED` | 8003.22 | 8.0014 | 10 / `22/22` | 13 | 0.000067 / 0.000059 | `False` / `True` | `-` | `True` (11解) | 9661 |
| 75 | `fixed={b1:0.1700}` | `CONVERGED` | 5282.97 | 11 / 16 | 0.000457 / 0.000497 | `CONVERGED` | 4783.67 | 4.7784 | 11 / `22/22` | 16 | 0.000457 / 0.000497 | `False` / `False` | `-` | `True` (11解) | 9267 |
| **77** | **`fixed={b2:0.5427}`** | **`TIMEOUT`** | **8006.39** | **300 / 0** | **`- / -`** | **`TIMEOUT`** | **8002.18** | **8.0007** | **156 / `9/22`** | **0** | **`- / -` (`bpe=0.01304`)** | **`False` / `True`** | `timeout_no_converged_solution` | n/a | 5930 |
| 97 | 无固定关节 | `CONVERGED` | 5795.89 | 3 / 15 | 0.000035 / 0.000079 | `CONVERGED` | 5357.19 | 5.3554 | 3 / `22/22` | 15 | 0.000035 / 0.000079 | `False` / `False` | `-` | `True` (11解) | 9521 |
| 98 | 重复 `seq 97` | `CONVERGED` | 5.36 | 3 / 15 | 0.000035 / 0.000079 | `CONVERGED` | 1.48 | 5.3554 | 3 / `22/22` | 15 | 0.000035 / 0.000079 | **`True`** / `False` | `-` | `True` (11解) | 9520 |
| 100 | `fixed={b1:0.2882}` | `CONVERGED` | 2234.12 | 3 / 18 | 0.000034 / 0.000098 | `CONVERGED` | 2124.27 | 2.1185 | 3 / `22/22` | 18 | 0.000034 / 0.000098 | `False` / `False` | `-` | `True` (11解) | 9192 |
| 102 | `fixed={b2:1.3734}` | `CONVERGED` | 4113.41 | 3 / 15 | 0.000068 / 0.000239 | `CONVERGED` | 3872.74 | 3.8680 | 3 / `22/22` | 15 | 0.000068 / 0.000239 | `False` / `False` | `-` | `True` (11解) | 9259 |
| 116 | 无固定关节 | `CONVERGED` | 6472.21 | 6 / 14 | 0.000081 / 0.000034 | `CONVERGED` | 6331.70 | 6.3299 | 6 / `22/22` | 14 | 0.000081 / 0.000034 | `False` / `False` | `-` | `True` (11解) | 9559 |
| 117 | 重复 `seq 116` | `CONVERGED` | 5.77 | 6 / 14 | 0.000081 / 0.000034 | `CONVERGED` | 2.04 | 6.3299 | 6 / `22/22` | 14 | 0.000081 / 0.000034 | **`True`** / `False` | `-` | `True` (11解) | 9557 |
| 119 | `fixed={b1:0.2882}` | `CONVERGED` | 4946.10 | 2 / 16 | 0.000693 / 0.000963 | `CONVERGED` | 4828.80 | 4.8238 | 2 / `22/22` | 16 | 0.000693 / 0.000963 | `False` / `False` | `-` | `True` (11解) | 9212 |
| 121 | `fixed={b2:1.3734}` | `CONVERGED` | 5753.12 | 1 / 14 | 0.000008 / 0.000007 | `CONVERGED` | 5921.19 | 5.9169 | 1 / `22/22` | 14 | 0.000008 / 0.000007 | `False` / `False` | `-` | `True` (11解) | 9238 |
| 140 | 无固定关节 | `CONVERGED` | 6799.96 | 3 / 14 | 0.000083 / 0.000150 | `CONVERGED` | 6109.63 | 6.1079 | 3 / `22/22` | 14 | 0.000083 / 0.000150 | `False` / `False` | `-` | `True` (11解) | 9512 |
| 141 | 重复 `seq 140` | `CONVERGED` | 6.37 | 3 / 14 | 0.000083 / 0.000150 | `CONVERGED` | 1.55 | 6.1079 | 3 / `22/22` | 14 | 0.000083 / 0.000150 | **`True`** / `False` | `-` | `True` (11解) | 9512 |
| 143 | `fixed={b1:0.2882}` | `CONVERGED` | 5536.99 | 3 / 15 | 0.000037 / 0.000151 | `CONVERGED` | 5266.18 | 5.2612 | 3 / `22/22` | 15 | 0.000037 / 0.000151 | `False` / `False` | `-` | `True` (11解) | 9146 |
| 145 | `fixed={b2:1.2370}` | `CONVERGED` | 4128.04 | 3 / 15 | 0.000138 / 0.000382 | `CONVERGED` | 3846.88 | 3.8419 | 3 / `22/22` | 15 | 0.000138 / 0.000382 | `False` / `False` | `-` | `True` (11解) | 9240 |
| 172 | 8关节固定(只动b1) | `CONVERGED` | 48.05 | 1 / 1 | 0.000036 / 0.000152 | `CONVERGED` | 45.41 | 0.0425 | 1 / `22/22` | 1 | 0.000036 / 0.000152 | `False` / `False` | `-` | `True` (1解) | 6508 |
| 173 | 无固定关节 | `CONVERGED` | 5454.32 | 1 / 14 | 0.000091 / 0.000087 | `CONVERGED` | 5423.29 | 5.4214 | 1 / `22/22` | 14 | 0.000091 / 0.000087 | `False` / `False` | `-` | `True` (11解) | 9460 |
| 175 | `fixed={b2:0.8615}` | `CONVERGED` | 8010.61 | 1 / 13 | 0.000006 / 0.000002 | `CONVERGED` | 7941.53 | 7.9362 | 1 / `22/22` | 13 | 0.000006 / 0.000002 | `False` / `False` | `-` | `True` (11解) | 9210 |
| 177 | `fixed={b1:0.2882}` | `CONVERGED` | 2189.10 | 2 / 18 | 0.000025 / 0.000022 | `CONVERGED` | 2041.97 | 2.0353 | 2 / `22/22` | 18 | 0.000025 / 0.000022 | `False` / `False` | `-` | `True` (11解) | 9212 |
| 209 | 8关节固定(只动b1) | `CONVERGED` | 49.07 | 1 / 2 | 0.000036 / 0.000152 | `CONVERGED` | 47.81 | 0.0451 | 1 / `22/22` | 2 | 0.000036 / 0.000152 | `False` / `False` | `-` | `True` (2解) | 6746 |
| 210 | 无固定关节 | `CONVERGED` | 5140.66 | 1 / 14 | 0.000078 / 0.000074 | `CONVERGED` | 5802.35 | 5.8004 | 1 / `22/22` | 14 | 0.000078 / 0.000074 | `False` / `False` | `-` | `True` (11解) | 9470 |
| 212 | `fixed={b2:0.8615}` | `CONVERGED` | 8009.81 | 1 / 13 | 0.000005 / 0.000002 | `CONVERGED` | 8006.42 | 8.0017 | 1 / `21/22` | 13 | 0.000005 / 0.000002 | `False` / `True` | `-` | `True` (11解) | 9234 |
| 214 | `fixed={b1:0.2882}` | `CONVERGED` | 4126.20 | 2 / 16 | 0.000019 / 0.000017 | `CONVERGED` | 3853.25 | 3.8477 | 2 / `22/22` | 16 | 0.000019 / 0.000017 | `False` / `False` | `-` | `True` (11解) | 9176 |

*(注：`b1` 简写 `idx01_body_joint1`，单位 `m`；`b2` 简写 `idx02_body_joint2`，单位 `rad`。)*

---

## 4. 重复验证（>=3 次冷启动 + 热重复）与单因素诊断（P0-2 / P0-3）

### 4.1 关键样本三次冷启动与同 Context 热重复

| `seq` | 历史状态 | 3 次冷启动耗时 (min / median / max, ms) | 3 次冷启动状态 / 迭代 / 启动数 / 候选数 | 同 Context 热重复 |
|---:|---|---|---|---:|
| **64** | `TIMEOUT` | `8002.22 / 8002.32 / 8002.81` | `TIMEOUT` (it=300, ss=9/9/8, cands=0) ×3 | `8002.32 ms` (`cache_hit=False`，因未收敛/预算耗尽不缓存) |
| **77** | `TIMEOUT` | `8002.13 / 8003.20 / 8003.47` | `TIMEOUT` (it=300, ss=8/8/8, cands=0) ×3 | `8003.09 ms` (`cache_hit=False`) |
| **62** | `CONVERGED` | `5291.93 / 5504.84 / 5686.05` | `CONVERGED` (it=11, ss=22, cands=17) ×3 | `2.19 ms` (`cache_hit=True`) |
| **75** | `CONVERGED` | `4916.58 / 5112.84 / 5386.01` | `CONVERGED` (it=11, ss=22, cands=16) ×3 | `1.61 ms` (`cache_hit=True`) |
| **59** | `CONVERGED` | `8002.50 / 8002.82 / 8003.02` | `CONVERGED` (it=10/6/10, ss=22/17/19, cands=13/9/10) | `8002.73 ms` (`cache_hit=False`，`budget_exhausted=True` 不缓存) |
| **72** | `CONVERGED` | `8003.17 / 8003.55 / 8003.87` | `CONVERGED` (it=10/6/6, ss=20/16/13, cands=11/9/7) | `8004.56 ms` (`cache_hit=False`，`budget_exhausted=True` 不缓存) |

### 4.2 `seq 64` 单因素诊断对照（保持原参数基线不变）

| 对照组 | 改变的单因素 | 状态 | 耗时 (ms) | seeds_started | seed 终态 | 候选数 | 解/最佳尝试误差 (`bpe` m / `boe` rad) | 说明 |
|---|---|---|---:|---:|---|---:|---|---|
| `baseline_original` | 无（原参数） | `TIMEOUT` | 8005.84 | 4 / 22 | `{MAX_IT:3, DL_INT:1}` | 0 | `0.01302 / 0.31249` | 原参数基线 100% 复现超时 |
| `ablation_max_iterations_100` | `max_iterations=100` | `TIMEOUT` | 8005.53 | 14 / 22 | `{MAX_IT:13, DL_INT:1}` | 0 | `0.01313 / 0.31205` | 缩短单 seed 步数仍无法收敛 |
| `ablation_random_starts_5` | `random_starts=5` | `TIMEOUT` | 8006.83 | 5 / 7 | `{MAX_IT:4, DL_INT:1}` | 0 | `0.01302 / 0.31249` | 减少多起点仍耗尽 8s |
| `ablation_no_timeout_22_seeds` | `timeout_s=None` | **`MAX_ITERATIONS`** | 22247.46 | 22 / 22 | `{MAX_IT:22}` | 0 | `0.01302 / 0.31247` | **跑完所有 22 个起点均失败，`failure_reason=no_solution_under_constraints`** |
| `ablation_remove_fixed_joints_diag_only` | 仅移除 `fixed_joints`（诊断用） | `CONVERGED` | 8005.62 | 22 / 22 | `{CONVERGED:13, MAX_IT:8, DL_INT:1}` | 13 | 主解 `pe=0.000237 / oe=0.000559` | 求解器解出 `idx02_body_joint2=1.373433 rad`，证明原约束 `0.542735` 下位姿不可行 |

---

## 5. RLL 协调者最小 MCP 协议判断示例与推荐调用策略

### 5.1 推荐调用策略（不放宽容差、不移除 `fixed_joints`、不默认调高超时、不写死坐标）
1. **将硬固定约束拆入显式 `constraint_stages` 并按阶段收紧 `random_starts` / `timeout_s`**：例如先试 `lift_only`（固定 `idx02_body_joint2`，`random_starts=4, timeout_s=1.5`）或 `bounded_9dof`，未命中时迅速由 `stage_1` 进入下一授权阶段，避免单个不可行硬固定阶段空转吃满 `8 s`。
2. **禁止原参数重试相同不可行调用**：`RANDOM_SEED=7` 固定时，对同一 `fixed_joints` + `target_pose` 重发 `seq 64`/`seq 77` 参数只会确定性耗时再跑 8 s；收到 `TIMEOUT` 或 `MAX_ITERATIONS` 应根据 `diagnostics.ik_diagnostics` 切换授权约束层级或回退重规划。
3. **安全边界声明**：IK 返回 `CONVERGED` 仅保证 `robot_model` 已建模串联链在静态限位内与 FK 容差达标（`whole_body_dynamic_safety="not_evaluated"`、`ik_constraints.collision_checked="not_evaluated"`），**禁止据此推断整机无碰撞或夹持任务成功**。

### 5.2 RLL 协调者最小协议判断逻辑（区分 `CONVERGED` / `TIMEOUT` / 无解与旧客户端兼容）

```python
def handle_mcp_ik_response(resp: dict) -> dict:
    # 1. 先检查 MCP 协议与参数校验层是否成功（不等价于 IK 收敛）
    result_block = resp.get("result") or {}
    if result_block.get("status") != "success" or resp.get("error") is not None:
        return {"action": "handle_mcp_error", "error": resp.get("error")}

    outputs = result_block.get("outputs") or {}
    diag = resp.get("diagnostics") or {}
    ik_diag = diag.get("ik_diagnostics") or {}  # 新增可选诊断；旧服务端可能无此键

    # 2. 兼容新旧两代客户端的可执行解判定规则：
    #    仅当 status == "CONVERGED" 且 converged == True 且 joint_positions 非空，才授权后续规划与碰撞预演；
    #    注意：budget_exhausted=True 时仍可能是 CONVERGED（如 seq 59/60/72/73/212 保留了 13 个有效候选）！
    if outputs.get("status") == "CONVERGED" and outputs.get("converged") is True and outputs.get("joint_positions") is not None:
        return {
            "action": "use_solution_then_collision_check",
            "joint_positions": outputs["joint_positions"],
            "alternatives": outputs.get("alternatives") or [],
            "position_error_m": outputs["position_error_m"],
            "orientation_error_rad": outputs["orientation_error_rad"],
            "budget_exhausted": outputs.get("budget_exhausted"),
        }

    # 3. 非收敛分流：严禁把 best_attempt_joint_positions 当作可执行解！
    #    best_attempt_* 与 diagnostics.* 仅供日志诊断与阶梯放宽决策。
    status = outputs.get("status")
    reason = ik_diag.get("missing_residual_reason") or diag.get("ik_constraints", {}).get("failure_reason")
    if status == "TIMEOUT":
        return {
            "action": "escalate_constraint_stage_or_replan",
            "diagnostic_reason": reason or "timeout_no_converged_solution",
            "diagnostic_best_attempt_pos_err_m": outputs.get("best_attempt_position_error_m"),
            "diagnostic_best_attempt_ori_err_rad": outputs.get("best_attempt_orientation_error_rad"),
        }
    # GEOMETRICALLY_UNREACHABLE / MAX_ITERATIONS / SINGULAR_STALL
    return {
        "action": "infeasible_under_current_model_or_constraints",
        "status": status,
        "diagnostic_reason": reason or status,
        "diagnostic_best_attempt_pos_err_m": outputs.get("best_attempt_position_error_m"),
    }
```

#### 三类响应最小 JSON 对照

- **（a）成功收敛（含后续随机起点耗尽预算的合法 `CONVERGED`，如 `seq 59`）：**
```json
{
  "result": {
    "status": "success",
    "outputs": {
      "status": "CONVERGED", "converged": true,
      "joint_positions": [0.2882, 1.3734, "..."],
      "position_error_m": 6.685e-05, "orientation_error_rad": 5.901e-05,
      "iterations": 10, "candidate_count": 13, "budget_exhausted": true
    }
  },
  "error": null,
  "diagnostics": {
    "status_layers": {"mcp_call_succeeded": true, "numerical_converged": true, "execution_authorized": false},
    "ik_diagnostics": {
      "executable_solution_available": true,
      "missing_residual_reason": null,
      "best_attempt_diagnostic_only": false,
      "iterations_meaning": "selected_solution_seed_iteration",
      "seeds_planned": 22, "seeds_started": 22, "converged_candidates_preserved": 13
    }
  }
}
```

- **（b）预算耗尽超时（如 `seq 64` / `seq 77`）：**
```json
{
  "result": {
    "status": "success",
    "outputs": {
      "status": "TIMEOUT", "converged": false,
      "joint_positions": null, "position_error_m": null, "orientation_error_rad": null,
      "best_attempt_joint_positions": ["<DIAGNOSTIC_ONLY_DO_NOT_EXECUTE>"],
      "best_attempt_position_error_m": 0.01304, "best_attempt_orientation_error_rad": 0.31237,
      "iterations": 300, "candidate_count": 0, "budget_exhausted": true
    }
  },
  "error": null,
  "diagnostics": {
    "status_layers": {"mcp_call_succeeded": true, "numerical_converged": false, "execution_authorized": false},
    "ik_diagnostics": {
      "executable_solution_available": false,
      "missing_residual_reason": "timeout_no_converged_solution",
      "best_attempt_diagnostic_only": true,
      "iterations_meaning": "selected_best_attempt_seed_iteration",
      "seeds_planned": 22, "seeds_started": 9, "converged_candidates_preserved": 0
    }
  }
}
```

- **（c）约束/几何无解（如 `MAX_ITERATIONS` / `GEOMETRICALLY_UNREACHABLE` / `SINGULAR_STALL`）：**
```json
{
  "result": {
    "status": "success",
    "outputs": {
      "status": "MAX_ITERATIONS", "converged": false,
      "joint_positions": null, "position_error_m": null, "orientation_error_rad": null,
      "best_attempt_position_error_m": 0.01302, "best_attempt_orientation_error_rad": 0.31247,
      "candidate_count": 0, "budget_exhausted": false
    }
  },
  "error": null,
  "diagnostics": {
    "outcome_category": "not_converged",
    "ik_constraints": {"failure_reason": "no_solution_under_constraints"},
    "ik_diagnostics": {
      "executable_solution_available": false,
      "missing_residual_reason": "no_converged_solution_under_constraints",
      "best_attempt_diagnostic_only": true
    }
  }
}
```

| 字段分类 | 字段路径 | 含义与旧客户端处理建议 |
|---|---|---|
| 核心契约可执行解 | `outputs.status`, `outputs.converged`, `outputs.joint_positions`, `outputs.alternatives`, `outputs.position_error_m`, `outputs.orientation_error_rad` | 唯一可执行判据（V9.2 31 键完全不变）。`converged=False` 时 `joint_positions` 与解残差恒为 `null`；旧客户端无需升级即可安全拒收。 |
| 仅供诊断字段（禁止执行） | `outputs.best_attempt_*`, `outputs.iterations`, `outputs.seed_status_counts`, `diagnostics.ik_diagnostics.*`, `diagnostics.ik_constraints.*`, `diagnostics.status_layers.*` | **严禁将 `best_attempt_joint_positions` 发往控制器**；`iterations` 为选定位形在其 seed 中的步数；`ik_diagnostics` 缺失时，旧客户端可退化依据 `outputs.status` + `outputs.converged` + `outputs.joint_positions is not None` 判断。 |
