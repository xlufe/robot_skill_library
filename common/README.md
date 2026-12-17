# common — 公共计算基础

状态：**已实现**。第一批数学/几何基础算法（7 个）+ 第二批平面运动学算法（5 个）+
SE(3)/批量/数值验证扩展（12 个）+ 三维串联链运动学（4 个），共 **28 个已注册 L1 技能**：
数学 3、几何 10、平面运动学 5、3D 串联链运动学 4、数值验证 6。实现遵循 NumPy 原生
数值计算，不重复实现成熟求解器；算法输入契约集中在 `common/_validation.py`，全部技能的
元数据通过 `robot_skill_mcp.catalog` 暴露为 MCP `agent_contract`（full）与 compact 精简视图。

## 28 个技能的组成

| 子模块 | 数量 | skill_id 前缀 | 说明 |
|---|---:|---|---|
| 数学 | 3 | `common.math.*` | 归一化、SE(3) 点变换、线段插值；归一化/点变换支持批量 |
| 几何 | 10 | `common.geometry.*` | 旋转矩阵↔四元数、变换分解、坐标变换、Pose/Transform 组合与求逆、Pose↔Transform |
| 平面运动学 | 5 | `common.kinematics.*` | `planar_revolute` 的 FK、position-only IK、Jacobian、限位、可达性 |
| 3D 串联链运动学 | 4 | `common.kinematics.*` | `serial_chain` 的 FK、加权 DLS IK、6×N Jacobian、可达性 |
| 数值验证 | 6 | `common.verification.*` | SO(3)/四元数/SE(3) 逆一致性、位姿误差、FK-IK 残差、Jacobian 数值对照 |

> 几何模块还提供未单独注册的包围盒碰撞工具（`common/geometry/collision.py`），
> 供 `planning.check_collision` 与 `feedback.detect_collision_event` 复用。

## 3D `RobotModel` 支持范围与限制

- 仅支持单条 `serial_chain`（串联转动关节）与 `planar_revolute` 两种 `kinematics_type`；
  关节由 `JointModel` 描述（轴、原点、类型、限位）。
- 只覆盖单臂运动学。串联链支持转动与移动关节组合，文件导入见 [runtime/robot_models](../runtime/robot_models/README.md)。
- 3D 算法只覆盖运动学：不做动力学、接触、碰撞约束或轨迹优化。
- 坐标系以模型声明的 base frame 为准；不提供 TF 动态查询或坐标树管理。

## 统一约定（与 ROS 2 tf2 / Eigen / SciPy 对齐）

| 项 | 约定 | 参考 |
|---|---|---|
| 坐标系 | 右手系，世界系 Z 向上 | `core.types.COORDINATE_CONVENTIONS` |
| 长度 / 角度 | m / rad | 同上 |
| 四元数 | `(x, y, z, w)` scalar-last，单位范数；`q` 与 `-q` 等价 | Eigen `Quaterniond.coeffs()`、SciPy `Rotation.as_quat()`、ROS 2 tf2 |
| 齐次变换 | `T = [[R, t], [0, 0, 0, 1]] ∈ SE(3)`，`R ∈ SO(3)`，`t ∈ R³ (m)` | ROS 2 `geometry_msgs/TransformStamped` |
| 变换方向 | `T_target_source`（parent ← child）：`p_target = R·p_source + t` | ROS 2 tf2（`header.frame_id`=target、`child_frame_id`=source） |
| 数组 | `numpy.ndarray`，float，拒绝 NaN/Inf；形状在元数据中声明 | — |
| 空输入 | 数学上无意义的空数组一律拒绝（如空点集、空向量、空变换链） | — |

## 技能清单（28）

### 数学（`common.math.*`，3）

| skill_id | 数学 | 输入 | 输出 |
|---|---|---|---|
| `common.math.normalize_vector` | `v̂ = v/‖v‖₂` | `(D,)` 或 `(N,D)` 非零有限向量 | 同形单位向量 + 标量/`(N,)` 范数 |
| `common.math.transform_points` | `p_t = R·p_s + t` | `(4,4)` SE(3) + `(3,)` 或 `(N,3)` 点 | 同秩变换后点 |
| `common.math.interpolate_segment` | `p(t)=(1−t)a+t·b`，`t=i/(steps−1)` | 两个 `(D,)` 端点 + `steps≥2` | `(steps,D)` 含首尾 |

### 几何（`common.geometry.*`，10）

| skill_id | 数学 | 输入 → 输出 |
|---|---|---|
| `rotmat_to_quat` | Shepperd 四分支法 | `(3,3)` SO(3) → `(4,)` 单位四元数 |
| `quat_to_rotmat` | `R(q)=I+2w[q]×+2[q]×²` | `(4,)` 非零四元数 → `(3,3)` SO(3) |
| `decompose_transform` | `T → (t, q)` | `(4,4)` SE(3) → `(3,)` + `(4,)` |
| `coordinate_transform` | `p_target=R·p_source+t` | `(3,)` 点 + `Pose` → `(3,)` |
| `pose_compose` | `T_A_C = T_A_B·T_B_C` | 两个 `Pose` → `Pose` |
| `pose_inverse` | `T⁻¹=[[Rᵀ,−Rᵀt],[0,1]]` | `Pose` → `Pose`（可选 `source_frame` 标签） |
| `transform_compose` | `result=T_n@…@T_1`（链式） | `(4,4)` 或 `(N,4,4)`，`1≤N≤256` → `(4,4)` |
| `transform_inverse` | `T⁻¹=[[Rᵀ,−Rᵀt],[0,1]]` | `(4,4)` → `(4,4)` |
| `pose_to_transform` | `T=[[R(q),p],[0,1]]` | `Pose` → `(4,4)` |
| `transform_to_pose` | `p=T[:3,3]`，`q=rotmat_to_quat(R)` | `(4,4)` → `Pose`（可选 `frame_id` 标签） |

### 平面运动学（`common.kinematics.*`，5，`planar_revolute`）

| skill_id | 数学 | 输入 → 输出 |
|---|---|---|
| `forward_kinematics` | 平面累计角 FK | `(dof,)` → `Pose`（base） |
| `inverse_kinematics` | DLS `Δq=(JᵀJ+λI)⁻¹Jᵀe` + 多起点 | `Pose` → `(dof,)` + status |
| `compute_jacobian` | `J_i=ẑ×(p_end−p_i)` | `(dof,)` → `(3,dof)` |
| `check_joint_limits` | `within=all(|clip(q)−q|≤tol)` | `(dof,)` → `bool` + 裁剪值 |
| `check_reachability` | position-only IK 是否收敛 | `Pose` → `bool` + 关节角 + status |

### 3D 串联链运动学（`common.kinematics.*`，4，`serial_chain`）

| skill_id | 算法 | 输入 → 输出 |
|---|---|---|
| `forward_kinematics_3d` | 逐关节 `T_parent_child` 连乘，输出末端位姿与各关节原点/轴 | `(N,)` 关节值 → `Pose` + `joint_origins` + `joint_axes` |
| `inverse_kinematics_3d` | 加权 DLS，支持 position / full_pose、多起点、多解与诊断 | `Pose` + 模式/容差/权重 → `(N,)` + status + `alternatives` |
| `compute_jacobian_6d` | 6×N 几何 Jacobian（线速度 + 角速度）与归一化奇异性诊断 | `(N,)` → `(6,N)` + 奇异值/条件数 |
| `check_reachability_3d` | 两次独立 IK + 共享几何上界，区分可达性与数值失败 | `Pose` → `bool` + 关节角 + status + reason |

3D 技能的可选参数（阻尼、迭代上限、截止时间、任务/关节权重、关节尺度、附加起点、
额外解上限、右雅可比开关）均通过 `SkillParameter` 声明；不支持的输入明确拒绝，
不静默投影到平面模型。详细公式与测试映射见
[`docs/三维运动学_V9.2_最终验收报告.md`](../docs/三维运动学_V9.2_最终验收报告.md)。

### 数值验证（`common.verification.*`，6）

| skill_id | 验证内容 | 输入 → 输出 |
|---|---|---|
| `rotation_matrix_validity` | SO(3)：形状/有限/正交/det=+1 | `(3,3)` → `valid` 等 7 字段 |
| `quaternion_validity` | 四元数：形状/有限/非零/单位范数 | `(4,)` → `valid` 等 7 字段 |
| `transform_inverse_consistency` | SE(3) 逆一致性 `T·T⁻¹` | `(4,4)` → `consistent`/误差/`inverse` |
| `pose_error` | 位置误差 + 相对旋转角 | 两个 `Pose` → 误差/判定/`relative_pose` |
| `fk_ik_residual` | FK(q) 相对目标位姿残差 | `(dof,)` + `Pose` → 残差/判定/`fk_pose` |
| `jacobian_numerical_verification` | 解析 J vs FK 中心差分 | `(dof,)` → `matches`/误差/两个 J |

## 批量与单条兼容（Shape 契约）

- `normalize_vector`：`(D,)` → 标量范数；`(N,D)` → `(N,)` 范数。批量中任一行
  范数 ≤ `eps` 时整批拒绝，`error_details.invalid_rows` 给出索引。
- `transform_points`：`(3,)` → `(3,)`；`(N,3)` → `(N,3)`，输出保持输入秩。
- 批量调用把 N 次 MCP 往返降为 1 次（见 `docs/benchmark_common_skills.json`）。

## 错误与否定判定

- 统一错误码（MCP `error.error_code`）：`VALIDATION_ERROR` / `UNSUPPORTED_OPERATION` /
  `OUT_OF_RANGE` / `UNREACHABLE` / `NUMERICAL_FAILURE` / `DEPENDENCY_ERROR` /
  `INTERNAL_ERROR`；错误对象含 `error_code/message/details/skill_id/recoverable`。
- 限定型技能（关节限位、可达性）与验证技能的否定结果**不**是执行失败：
  `status=success`，判定结果在 outputs（如 `within_limits`、`valid=false`）。
- 验证技能 `strict=True` 时数值不一致升级为 `NUMERICAL_FAILURE`。

## 测试

- `tests/unit/test_common_math.py`、`test_common_vectors.py`、`test_common_batch.py`
  — 数学/向量/批量 Shape 契约与边界
- `tests/unit/test_common_geometry.py`、`test_common_se3.py` — 旋转/SE(3) 组合、求逆、转换
- `tests/unit/test_common_kinematics.py`、`test_ik_position_only.py` — 运动学
- `tests/unit/test_common_verification.py` — 6 个数值验证技能
- `tests/unit/test_error_codes.py` — 7 类错误码与错误对象结构
- `tests/integration/test_common_contract.py` — 24 个基础技能的 MCP `agent_contract`/
  full Metadata 完整性；3D 运动学另有 `test_kinematics_3d_contract.py`

相机投影与[点云运算](pointcloud/README.md)作为无状态内核供感知技能使用，不单独重复注册 L1。
