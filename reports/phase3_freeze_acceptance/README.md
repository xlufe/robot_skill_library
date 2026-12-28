# RobotSkillLibrary 第三阶段：冻结版本与独立联调验收报告

> **只读审查范围**：本阶段零修改技能库源码、默认配置、MCP 协议、RLL-agent 项目及历史轨迹数据，所有验证报告与清单独立保存于 `reports/phase3_freeze_acceptance/`。  
> **双端基线同步校验**：`python scripts/sync_wsl.py --check` -> `[OK] In sync (428 files checked)`，以下全部 16 项冻结基线文件在 Windows 与 WSL Ubuntu-26.04 之间 SHA-256 `16/16` 完全一致。

---

## 1. 固定可复现基线（环境、随机源与 SHA-256 清单）

### 1.1 运行时环境与随机种子分离说明

| 项目 | 实测值 | 说明 |
|---|---|---|
| WSL 平台 | `Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.43` | 与历史 `astra_1226` 运行同一 Ubuntu-26.04 环境 |
| Python | `3.12.16` | `/home/xlufe/rll_full/.venv/bin/python` |
| NumPy | `2.5.5` | - |
| MCP | `1.30.0` | 官方 Python SDK |
| 任务指纹 / 任务种子 | `a84a8123bff02946` / `seed = 42` | 仅作只读基线任务标识 |
| 求解器内部随机种子 | `RANDOM_SEED = 7` | 来源 [core_3d.py](file:///D:/桌面/mind_workroom/lib/robot_skill_library/common/kinematics/core_3d.py#L40)（`np.random.default_rng(7)`），与任务 `seed=42` 完全独立 |

### 1.2 求解器、MCP、诊断、技能目录与夹具 SHA-256 清单

*(机器可读完整版见 [baseline_manifest.json](file:///D:/桌面/mind_workroom/lib/robot_skill_library/reports/phase3_freeze_acceptance/baseline_manifest.json)；注：当前 MCP 包入口为 `robot_skill_mcp/__main__.py` + `robot_skill_mcp/service.py`，不存在单独 `robot_skill_mcp/server.py`。)*

| 分类 | 相对路径 | 字节数 | SHA-256 | 双端一致 |
|---|---|---:|---|---|
| 求解核心 | `common/kinematics/core_3d.py` | 69,211 | `012c391b4a3210470ca95c334a20934c579512611bb573e25a72ab397ad3cf30` | True |
| 约束排名 | `common/kinematics/constraints_3d.py` | 26,904 | `cc64744836dc43dbc4db5e46626e6eff0200fbe309a1548afe369ba07a59c083` | True |
| 技能包装 | `common/kinematics/skills_3d.py` | 31,805 | `41d6903f52cee60b0f3966631fe3e633ab719cd8f2f21f418c143ec6c5365d01` | True |
| MCP 入口 | `robot_skill_mcp/__main__.py` | 5,967 | `ef28519cc2192fcebfed2975ff8b80c8ed4591a354e510ab98012a07346816f0` | True |
| MCP 服务 | `robot_skill_mcp/service.py` | 23,510 | `88ef1fd1a2a11361c5fd32f8e47935f92f45498ec01118afd195528bb931089f` | True |
| 技能目录 | `robot_skill_mcp/catalog.py` | 31,547 | `8e1f6de9f34c0bac17949c9f9812cfab56e5a5107ee31138629f4fd65627aeb5` | True |
| 协议编解码 | `robot_skill_mcp/codec.py` | 11,288 | `330c21b2b1512534f8794400a8555b754a04173a3a8ae6a7a9827abfe02003d2` | True |
| 执行诊断 | `robot_skill_mcp/diagnostics.py` | 19,918 | `6e3abbaed166ef2a1b8ecdea41a21b4e3da51b32df37ec2581d1ab7c680bc6ef` | True |
| 离线重放 | `robot_skill_mcp/replay.py` | 15,400 | `a7b6a46fcf0cac6be5654425af1e3c7ab3a04cee45ee2c8d996f5a67edbb474a` | True |
| 后端管理 | `robot_skill_mcp/backends.py` | 1,456 | `4c79be769a12927f0d66e6c8d92f7e3ef7502b3027a005cc7827fa68d0a228bb` | True |
| 脱敏夹具 | `tests/fixtures/astra_1226_170609/ik_28_calls.json` | 105,897 | `1a07e3e61fe679f50dd9741bed52eb450105a502c4a5586c7548c08a2fe390cb` | True |
| 诊断测试 | `tests/integration/test_astra_1226_ik_timeout_diagnostics.py` | 17,941 | `316d3df97cf1c879d3a6b72f35ac08db02df9afa8ca0ac458452eea0e79f8785` | True |
| 夹具脚本 | `scripts/build_astra_1226_ik_fixture.py` | 8,239 | `fb0f1feb81f9a06cbc562deab2efb534a23c5dc481aa9fddcf219f35f6fc6d9f` | True |
| 重放脚本 | `scripts/astra_1226_ik_replay.py` | 18,185 | `6e96ad7e37d0ebbae32182902aa540916be6f76c72aab6f48f216f979f1e59be` | True |
| 阶段2文档 | `docs/astra_1226_IK超时复现与协议说明.md` | 22,552 | `3e8e51abf7ddb8d57abbc94a05786231c8de14f591f3aae24eb5b936d4f82de4` | True |
| 阶段2报告 | `docs/astra_1226_ik_replay_report.json` | 113,686 | `28521916e3a42f2df2d063b76677643de2d378059bf85203bc2f08056ec368a5` | True |

### 1.3 下次运行前只读核对命令

- **Windows 侧双端同步核对**：
  ```powershell
  python scripts/sync_wsl.py --check
  ```
- **WSL Ubuntu-26.04 版本、随机种子与 SHA-256 冻结核对**：
  ```bash
  cd /home/xlufe/rll_full/lib/robot_skill_library && /home/xlufe/rll_full/.venv/bin/python -c "import hashlib, importlib.metadata, json, platform, numpy as np; from pathlib import Path; from common.kinematics.core_3d import RANDOM_SEED; m=json.loads(Path('reports/phase3_freeze_acceptance/baseline_manifest.json').read_text()); bad=[k for k,v in m['files'].items() if hashlib.sha256(Path(k).read_bytes()).hexdigest()!=v['sha256']]; print({'py':platform.python_version(),'np':np.__version__,'mcp':importlib.metadata.version('mcp'),'seed':RANDOM_SEED,'hash_mismatches':bad})"
  ```
- **WSL 阶段 2 诊断测试独立核验**：
  ```bash
  cd /home/xlufe/rll_full/lib/robot_skill_library && /home/xlufe/rll_full/.venv/bin/python -m unittest -v tests.integration.test_astra_1226_ik_timeout_diagnostics
  ```

---

## 2. 真实协议核对结果（库内独立验证）

### 2.1 现有 9 项诊断测试独立复跑
- **命令**：`/home/xlufe/rll_full/.venv/bin/python -m unittest -v tests.integration.test_astra_1226_ik_timeout_diagnostics`
- **结果**：**`Ran 9 tests in 28.127s — OK`**（9/9 全部通过，`test_01` ~ `test_09` 无跳过、无失败）。

### 2.2 三类代表性样本真实离线 MCP 逐项核对

从脱敏夹具抽取 6 条代表性原样输入（每类 2 条），通过真实离线 `SkillService(execution_mode="offline")` 独立冷上下文执行（结构化详情见 [protocol_and_rll_audit_results.json](file:///D:/桌面/mind_workroom/lib/robot_skill_library/reports/phase3_freeze_acceptance/protocol_and_rll_audit_results.json)）：

| 类别 | `seq` | 原约束 (`fixed_joints`) | 端到端 / 求解器耗时 | MCP `result.status` | `outputs.status` / `converged` / `budget_exhausted` | 候选解(返回备选) | 解残差 (`pos` m / `ori` rad) 或缺失原因 | `best_attempt_diagnostic_only` | 独立 FK / 限位 / 固定零漂移 | 响应长度 (≤11500) | 可执行判定 |
|---|---:|---|---:|---|---|---|---|---|---|---:|---|
| 正常收敛 | **62** | `idx01:0.16996` | 4728.76 ms / 4.7225 s | `success` | `CONVERGED` / `True` / `False` | `17 (10)` | `4.55e-4 / 4.94e-4` (`reason=null`) | `False` | `True` (`11`解, 漂移`0.0`) | 9,278 | **可执行** |
| 正常收敛（8固定） | **172** | `b2..j7` 共8关节 | 40.69 ms / 0.0381 s | `success` | `CONVERGED` / `True` / `False` | `1 (0)` | `3.58e-5 / 1.52e-4` (`reason=null`) | `False` | `True` (`1`解, 漂移`0.0`) | 6,507 | **可执行** |
| 超时（固定俯仰） | **64** | `idx02:0.542735` | 8002.32 ms / 8.0007 s | `success` | `TIMEOUT` / `False` / `True` | `0 (0)` | `null / null` (`timeout_no_converged_solution`) | **`True`** (`bpe=0.01307, boe=0.31227`) | n/a（`joint_positions=null`） | 5,937 | **不可执行（仅诊断）** |
| 超时（固定俯仰） | **77** | `idx02:0.542735` | 8002.58 ms / 8.0011 s | `success` | `TIMEOUT` / `False` / `True` | `0 (0)` | `null / null` (`timeout_no_converged_solution`) | **`True`** (`bpe=0.01307, boe=0.31225`) | n/a（`joint_positions=null`） | 5,930 | **不可执行（仅诊断）** |
| 收敛+后续耗尽 | **59** | 无固定关节 | 8002.47 ms / 8.0008 s | `success` | `CONVERGED` / `True` / `True` | `13 (10)` | `6.69e-5 / 5.90e-5` (`reason=null`) | `False` | `True` (`11`解, 漂移`0.0`) | 9,661 | **可执行（不得因`budget_exhausted`否定）** |
| 收敛+后续耗尽（约束） | **212** | `idx02:0.861526` | 8005.49 ms / 8.0009 s | `success` | `CONVERGED` / `True` / `True` | `13 (10)` | `5.06e-6 / 1.61e-6` (`reason=null`) | `False` | `True` (`11`解, 漂移`0.0`) | 9,233 | **可执行（不得因`budget_exhausted`否定）** |

> **关键协议约束确认**：
> - `status_layers.execution_authorized` 对所有离线计算结果恒为 `False`、`whole_body_dynamic_safety="not_evaluated"`。
> - `seq 64`/`seq 77` 返回 `TIMEOUT` 仅代表在本次 8.0 s 预算与约束下未找到满足容差的解，**不能仅据此断言数学上绝对无解**（尽管此前阶段 2 已通过 `timeout_s=None` 跑完全部 22 起点补充证实 `MAX_ITERATIONS` 均不收敛）。
> - `seq 59`/`seq 212` 在满足位姿收敛后再于后续随机起点触发预算上限，返回有效主解与 10 个备选解且全部通过独立 FK 复算，单独的 `budget_exhausted=True` 不否定已收敛候选。

---

## 3. RLL `skills.plan_ik` 只读核对与交接给 Gemini A 的材料

### 3.1 消费安全核心判定（无阻塞缺陷）

对 `RLL-agent/rll_agent/execution/worker.py`（[worker.py:266-441](file:///wsl$/Ubuntu-26.04/home/xlufe/rll_full/RLL-agent/rll_agent/execution/worker.py#L266-L441)）和 `skills_gateway.py`（[skills_gateway.py:133-174](file:///wsl$/Ubuntu-26.04/home/xlufe/rll_full/RLL-agent/rll_agent/tools/skills_gateway.py#L133-L174)）进行只读源码核查及上述 6 条真实响应（含**移除全部 `diagnostics` 键的旧版响应对照**）＋ 5 组边界模拟测试后确认：
1. **不会把 MCP 传输成功当成 IK 收敛**：即使 `result.status == "success"`，若 `outputs.converged` 不为 `True` 或 `outputs.status == "TIMEOUT"`，立即返回 `{"ok": False, "converged": False, "targets": None}`。
2. **不会执行 `best_attempt`**：仅从 `outputs.joint_positions` 与 `outputs.alternatives` 读取候选；`seq 64`/`seq 77`/高残差 `MAX_ITERATIONS` 时 `preview_move_calls = 0`。
3. **不会跳过整机预演**：每个收敛候选在返回前均强经 `ROBOT.preview_move(targets, duration_s, tolerance)` 核验碰撞与可达性，且对缺少 `diagnostics` 的旧响应返回与完整响应 **6/6 完全一致**（`rll_full_equals_legacy = True`）。
4. **正确接纳“收敛+后续预算耗尽”**：对 `seq 59`/`seq 212`，先检查 `out.get("status") == "TIMEOUT"`（均为 `CONVERGED`），再进入 `primary_converged` 分支保留候选解并保留 `budget_exhausted=True` 标志。

### 3.2 发现的非阻塞边缘增强建议（供 Gemini A 选择性在 RLL 侧加固）

*(注：下列 4 项均非崩溃或安全越权问题，不影响核心阻断，但若需严格对齐协议建议由 Gemini A 在 RLL 侧修改：)*

| # | 文件与位置 | 最小脱敏输入 | 当前 RLL 行为与预期差异 | 建议预期结果 |
|---|---|---|---|---|
| 1 | `rll_agent/execution/worker.py:319-321,341-355` | `{"result": {"status": "success", "outputs": {"status": "MAX_ITERATIONS", "converged": True, "joint_positions": [0.1, 0.2], "position_error_m": 5e-4, "orientation_error_rad": 1e-3}}}` | `plan_ik` 仅判 `out.get("converged") is True`，未核对 `out_status`；冲突响应下居然返回 `ok=True, status="MAX_ITERATIONS"` 并调用 `preview_move`。此外旧响应缺 `outputs.status` 时 `out_status` 会落为 `"success"`（而非 `"CONVERGED"`）。 | 仅在 `out.get("status") in (None, "", "CONVERGED")` 且 `converged is True` 时放行候选；若显式非 `CONVERGED`（除已被提前拦截的 `TIMEOUT`），判定 `ok=False`。 |
| 2 | `rll_agent/execution/worker.py:358,365` | `{"result": {"status": "success", "outputs": {"status": "CONVERGED", "converged": True, "joint_positions": [0.1, 0.2], "position_error_m": 0.0028, "orientation_error_rad": 0.028}}}` | 消费者侧二次残差上限按 `pos_tol * 1.5`（`0.003`）和 `ori_tol * 1.5`（`0.03`）放行，略宽于请求容差 `0.002 m / 0.02 rad`。 | 如需做消费者侧残差保护，改用 `pos_tol + 1e-9` / `ori_tol + 1e-9`（对缺少 `residuals` 的极旧服务端保持 `residuals_missing=True`）。 |
| 3 | `rll_agent/execution/worker.py:299-307` vs `322-334` | `seq 64` / `seq 77` 真实离线响应 | `TIMEOUT` 提前返回分支缺少 `residuals_missing` 字段，也未透传可选诊断参考（如 `diagnostics.ik_diagnostics.missing_residual_reason`、`best_attempt_position_error_m`）。 | 建议在 `TIMEOUT` 返回字典中统一补充 `residuals_missing` 及只读诊断字段（如 `missing_residual_reason`、`best_attempt_diagnostic_only=True`），但保持 `targets=None` 不变。 |
| 4 | `rll_agent/tools/skills_gateway.py:139-174` + `worker.py:295-317` | 触发 `VALIDATION_ERROR` 的调用（如 `target_pose` 缺 `frame_id`） | `SkillGateway._raise_for_skill_failure` 遇到 `result.status == "failed"` 会直接抛出 `MCPSkillError` 并清空 `self._context_id = None`，使 `worker.py:309-317` 的 `failed` 字典返回逻辑实际不可达，且连带丢弃同上下文纯计算缓存。 | 对输入校验失败等非连接断开错误保留 `context_id`，或明确由上层决定是否捕 `MCPSkillError` 转 `{ok: False}`。 |

---

## 4. 验证边界区分与 Pair 03 冻结结论

| 验证层级 | 当前完成情况 | 结论 |
|---|---|---|
| **1. 库内独立验证**（`RobotSkillLibrary`） | ✅ 完成（WSL `9/9` 诊断测试 `OK`；6 条代表性样本离线 MCP 全检；Phase 2 `28/28` 重放与 `151/151` 全量回归均已通过且双端 SHA-256 一致） | 协议行为与输出完全稳定，未发现求解器或 MCP 协议缺陷 |
| **2. RLL 端消费测试**（`skills.plan_ik` 只读与 Mock 预演联调） | ✅ 完成（源码核查 + 真实 6 条响应正/旧格式对照 + 5 项边界条件测试） | 消费安全底线 100% 满足；有 4 项非阻塞加固建议交由 Gemini A 评估 |
| **3. 真实自主实验**（Pair 03 在线/完整端到端） | ⏳ 未在本只读验收阶段运行（按规范不启动大模型与真实任务实验） | 待冻结后开展 |

**最终冻结判定**：**可以立即冻结当前 `RobotSkillLibrary` 版本（`baseline_manifest.json` 所示 16 项关键文件 SHA-256）进入 Pair 03。** 后续运行 Pair 03 前，只需执行第 1.3 节只读命令确认双端同步与文件哈希零变更即可。
