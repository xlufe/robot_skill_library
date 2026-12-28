# RobotSkillLibrary · Pair 09 新版冻结与交付验收报告

> **新清单路径**：`reports/pair09_freeze_acceptance/baseline_manifest.json`  
> **清单版本**：`pair09_freeze_baseline_v1` | **冻结时间**：`2026-12-28T10:05:20+08:00`  
> **核查范围声明**：本报告仅代表 **RobotSkillLibrary（Library 侧）** 的离线冻结、契约回归与回放验收结论，**不包含 RLL 侧改造验证或 Pair 09 整体预检**；Pair 09 整体预检与 RLL 端分页改造由 RLL 团队独立负责。

---

## 1. 新旧清单及历史源代码职责区分

| 工件 / 概念 | 路径与状态 | 用途与边界说明 |
|---|---|---|
| **旧清单（Phase 3 快照）** | `reports/phase3_freeze_acceptance/baseline_manifest.json`（`phase3_freeze_baseline_v1`，原样保留未改动） | 记录 Phase 3 时点 16 项文件的 SHA-256 指纹与字节数（Windows/WSL 实测哈希均仍为 `ae002ff9f394e05af5cb699c586339ef29fb7a7b82e524d3f987f4e53006d6b0`）；**仅凭旧清单哈希文件无法恢复旧版源代码内容** |
| **新清单（Pair 09 基线）** | `reports/pair09_freeze_acceptance/baseline_manifest.json`（`pair09_freeze_baseline_v1`） | 保持与旧清单兼容的字段结构、`files` 仅收录约定的 16 项核心文件；供 RLL 在 Pair 09 运行前与运行时核对 Library 冻结状态 |
| **历史源代码本身** | Git 历史提交与库仓库工作区快照 | 真正保存完整代码字节的来源；本轮冻结仅修改过 4 个文件的文案/元数据/测试，求解器与协议算法未变更 |

---

## 2. 环境基线、双端路径与随机种子隔离

| 项目 | 实测值 |
|---|---|
| Windows 仓库路径 | `D:\桌面\mind_workroom\lib\robot_skill_library` |
| WSL Ubuntu-26.04 仓库路径 | `/home/xlufe/rll_full/lib/robot_skill_library` |
| WSL 平台 | `Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.43` |
| 运行时 | `Python 3.12.16` / `NumPy 2.5.5` / `mcp 1.30.0` / `execution_mode="offline"` |
| Pair 09 任务参照（只读） | `task_id="tube_rack_to_centrifuge_autonomous_v3"`、`task_fingerprint="af16931ae6c27424"`、`task_seed_reference=42` |
| 求解器内部随机种子 | `RANDOM_SEED = 7`（`common/kinematics/core_3d.py::RANDOM_SEED`，控制多起点 `np.random.default_rng(7)`，与仿真种子 `42` 完全独立） |

---

## 3. 16 项核心基线文件双端对照与变更统计

- **旧清单完好核验**：`reports/phase3_freeze_acceptance/baseline_manifest.json` Windows SHA-256 = `ae002ff9f394e05af5cb699c586339ef29fb7a7b82e524d3f987f4e53006d6b0`、WSL SHA-256 = `ae002ff9f394e05af5cb699c586339ef29fb7a7b82e524d3f987f4e53006d6b0`（完全一致）。
- **统计汇总**：总计 `16` 项，**新增 `0`**、**缺失 `0`**、**双端不一致 `0`**、**变更 `4`**、**未变更 `12`**。
- **核心求解文件确认未变更**：
  - `common/kinematics/core_3d.py`: `012c391b4a3210470ca95c334a20934c579512611bb573e25a72ab397ad3cf30`（`69,211` bytes）
  - `common/kinematics/constraints_3d.py`: `cc64744836dc43dbc4db5e46626e6eff0200fbe309a1548afe369ba07a59c083`（`26,904` bytes）

### 4 项变更明细（仅元数据文案、未知四元数字段提示与对应回归测试）

| 相对路径 | 旧 SHA-256 (bytes) | 新 SHA-256 (bytes) | 双端一致 |
|---|---|---|---|
| `common/kinematics/skills_3d.py` | `41d6903f...365d01` (31,805) | `7a8266d55d0f9e8a334a6900b1087fd729843224f32cc2e7fd8a31604c210a67` (32,147) | True |
| `robot_skill_mcp/catalog.py` | `8e1f6de9...27aeb5` (31,547) | `727d8e3aa9ab8dd079fd8692a42d1ad22d43725ab60084ce41b632b059672ca9` (32,421) | True |
| `robot_skill_mcp/codec.py` | `330c21b2...02003d2` (11,288) | `2d5e4fc19d9662a721bc5837d39d2f2897b53da64a80ca05c5f6d8e891e2cbf2` (11,314) | True |
| `tests/integration/test_astra_1226_ik_timeout_diagnostics.py` | `316d3df9...79f8785` (17,941) | `cefc01a5da31a4cde56457f8b192812c671be92fb8a8378815aedce097682d98` (19,952) | True |

---

## 4. 离线集成测试结果（Ubuntu-26.04 `.venv` `-B` 模式）

- **执行命令**：
  ```bash
  /home/xlufe/rll_full/.venv/bin/python -B -m unittest \
    tests.integration.test_astra_1226_ik_timeout_diagnostics \
    tests.integration.test_ik_audit_and_mcp_rectification \
    tests.integration.test_pair01_torso_constraints_and_candidates
  ```
- **实测结果**：**`Ran 37 tests in 44.026s — OK`**（`passed=37, failed=0, errors=0, skipped=0`，未写入任何旧报告或夹具）。

---

## 5. 离线 MCP 元数据契约核对（不对 RLL 分页效果下结论）

通过 `SkillService(execution_mode="offline").get_skill_metadata(skill_id, mode=...)` 与 `json.dumps(...)` 实测（详见 [diff_and_verification_report.json](file:///D:/桌面/mind_workroom/lib/robot_skill_library/reports/pair09_freeze_acceptance/diff_and_verification_report.json)）：

| 技能 ID | `mode` | `json.dumps(..., ensure_ascii=False)` 字符数 | `json.dumps(..., ensure_ascii=True)` 字符数 | `wire_schemas.Pose` (`[x, y, z, w]`) | `wire_schemas.JointModel` (`[x, y, z, w]`, `base`) | `quaternion_order="xyzw"` & `origin_quaternion` 语义 | IK `mode` 默认与权重 4 子键 |
|---|---|---:|---:|---|---|---|---|
| `forward_kinematics_3d` | `compact` | 2,906 | 4,116 | True | True | True | n/a |
| `forward_kinematics_3d` | `full` | 7,329 | 9,954 | True | True | True | n/a |
| `inverse_kinematics_3d` | `compact` | 10,309 | 15,624 | True | True | True | `default="position"`（注明 `full_pose`）、权重 4 子键完整 |
| `inverse_kinematics_3d` | `full` | 25,475 | 36,100 | True | True | True | `default="position"`（注明 `full_pose`）、权重 4 子键完整 |

---

## 6. Pair 08 原 `inverse_kinematics_3d` 8 次请求离线回放（仅提输入、不执行轨迹）

- **只读来源**：`/home/xlufe/rll_full/RLL-agent/runs/deepseek_08_20261228_093000_b2f7ec/results/pair08_deepseek_s42_with_lib/trace.jsonl`
- **汇总结果**：**8 次调用全部与原记录状态/错误一致（`3` 次成功、`5` 次 `VALIDATION_ERROR` 参数校验失败），3 组收敛关节解相对历史记录最大绝对差 `0.0`**。

| `seq` | 请求 `mode` | 原状态 / 错误 | 新回放状态 / 错误 | 收敛作用域 | 误差 (`pos` m / `ori` rad) | 关节解最大绝对差 | 备注 |
|---:|---|---|---|---|---|---:|---|
| 36 | `position` (默认) | `failed` / `VALIDATION_ERROR` | `failed` / `VALIDATION_ERROR` | - | - | - | 拒绝 `duration_s, model` |
| 41 | `position` (默认) | `failed` / `VALIDATION_ERROR` | `failed` / `VALIDATION_ERROR` | - | - | - | 缺少 `target_pose.frame_id` |
| 46 | `position` (默认) | `failed` / `VALIDATION_ERROR` | `failed` / `VALIDATION_ERROR` | - | - | - | 拒绝 `quaternion_xyzw`；新增泛化 `hint` 提示 `[x, y, z, w]` |
| 51 | `position` (默认) | `failed` / `VALIDATION_ERROR` | `failed` / `VALIDATION_ERROR` | - | - | - | `base_link != base` |
| 56 | `position` (默认) | `CONVERGED` | `CONVERGED` | **仅位置收敛** (`pose_reachable=None`) | `1.02e-6 / 2.9079` | `0.0` | `mode="position"` 不约束姿态 |
| 61 | `position` (默认) | `CONVERGED` | `CONVERGED` | **仅位置收敛** (`pose_reachable=None`) | `1.02e-6 / 2.5221` | `0.0` | `mode="position"` 不约束姿态 |
| 71 | `full_pose` | `CONVERGED` | `CONVERGED` | **完整位姿收敛** (`pose_reachable=True`) | `1.30e-5 / 2.73e-5` | `0.0` | 位置与姿态同时满足容差 |
| 76 | `full_pose` | `failed` / `VALIDATION_ERROR` | `failed` / `VALIDATION_ERROR` | - | - | - | 权重键传关节名被拒并列 4 合法键 |
