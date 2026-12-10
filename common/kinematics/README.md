# common/kinematics — 运动学

状态：**已实现**。9 个已注册 L1 技能，分两组：

| 组 | 数量 | 模型 | 技能 |
|---|---:|---|---|
| 平面运动学 | 5 | `planar_revolute` | FK、position-only IK、Jacobian、关节限位、可达性 |
| 三维串联链运动学 | 4 | `serial_chain` | `forward_kinematics_3d`、`inverse_kinematics_3d`、`compute_jacobian_6d`、`check_reachability_3d` |

3D 算法实现于 `common/kinematics/core_3d.py`，技能封装在 `skills_3d.py`；
平面算法仍由 `core.py` / `skills.py` 提供，两者互不替代。统一约定：base 系、
右手系、长度 m、角度 rad、四元数 `(x,y,z,w)`。

## 平面运动学（`planar_revolute`）

`RobotModel(kinematics_type="planar_revolute")`：dof 个转动关节，关节 i 转轴为基座
z 轴，连杆 i 沿当前累计角方向延伸 `link_lengths[i]` 米。

```
θ_k   = Σ_{j=0..k} q_j                              （累计角，rad）
p_k   = Σ_{j=0..k-1} l_j · [cos θ_j, sin θ_j, 0]    （关节 k 原点，m）
p_end = Σ_{j=0..dof-1} l_j · [cos θ_j, sin θ_j, 0]  （末端位置，m）
R_end = Rz(θ_{dof-1})                               （末端姿态）
```

### FK — `common.kinematics.forward_kinematics`

```
FK(q) = (p_end, quat_z(θ_{dof-1})),  frame_id = "base"
```

- 输入 `(dof,)`，rad，有限；输出 `Pose`，姿态为绕 base z 轴的累计角。
- 校验模型类型/连杆长度/限位、dof 一致、NaN/Inf 拒绝。

### IK — `common.kinematics.inverse_kinematics`

position-only（仅 XY 位置，z=0、末端姿态恒等）。阻尼最小二乘：

```
e(q) = p_target_xy − FK(q)_xy            ∈ R²
J    = ∂FK_xy/∂q                         ∈ R^{2×dof}
Δq   = (JᵀJ + λI)⁻¹ Jᵀ e                 （DLS / Levenberg–Marquardt 形式）
q   ← clip(q + α·Δq, q_lower, q_upper)
```

- λ 自适应：误差不下降或奇异时 `λ←10λ`；成功下降时 `λ←max(0.3λ, 1e-6)`。
- α 回溯：最多 10 次折半；多起点：home、可选 `seed_q`、12 个固定种子（`default_rng(7)`）。
- 返回 `status ∈ {ok, unreachable, timeout}`；不可达时 `joint_positions` 只是尝试解。
- 明确拒绝：非零 Z、非恒等末端姿态、`frame_id ∉ {base, world}`（不静默投影）。
- 可选参数：`position_tolerance`（默认 1e-3 m）、`max_iterations`（默认 300）、
  `timeout_s`（默认不限）、`robot_model`。

### Jacobian — `common.kinematics.compute_jacobian`

```
J_i = ẑ × (p_end − p_i) = [−(p_end−p_i)_y, (p_end−p_i)_x, 0]ᵀ
J   = [J_0, ..., J_{dof−1}] ∈ R^{3×dof},   J[2,:] ≡ 0
```

位置雅可比（m/rad），不含角速度/姿态行，不是 6D 几何雅可比；与 FK 有限差分对照验证
（`atol=1e-5`）。

### 关节限位 — `common.kinematics.check_joint_limits`

```
clipped = clip(q, q_lower, q_upper)
within  = all(|clipped − q| ≤ tolerance)
```

输入形状必须是 `(dof,)`，**不做 numpy 广播**；超限是合法否定评估
（`status=success`，`within_limits=False`）。`tolerance` 默认 1e-9 rad。

### 可达性 — `common.kinematics.check_reachability`

等价于 `inverse_kinematics(target, model, seed_q=home, position_tolerance=tolerance)`：

```
reachable ⇔ status == "ok" ⇔ ‖p_target_xy − FK(q)_xy‖₂ ≤ tolerance
```

不可达是合法否定评估；输出 `reachable / joint_positions / error_m / status / reason`。
可选参数：`tolerance`（默认 1e-3 m）、`robot_model`。

## 三维串联链运动学（`serial_chain`）

`RobotModel.create_serial_chain(joints)` 构造：每个 `JointModel` 声明 `name`、`joint_type`
（revolute/prismatic）、`axis`（在关节零位系表达）、`origin_quaternion`、
`origin_position`、`lower/upper`、`max_velocity`。`joints` 是唯一权威来源，
其余关节数组为只读派生视图。FK 的变换链：

```
T_base_ee(q) = T_0 · M(q_1) · T_1 · M(q_2) · … · T_{n-1} · M(q_n)
M(q) = Rot(axis, q)   （revolute）
M(q) = Trans(axis·q)  （prismatic）
```

### `common.kinematics.forward_kinematics_3d`

- 输入 `(N,)` 关节值；输出末端 `Pose`（base）、`joint_origins`（各关节原点，base）、
  `joint_axes`（各关节轴，base）。
- 关节值先做 `(N,)`、有限性与模型限位校验；非 `serial_chain` 模型明确拒绝。

### `common.kinematics.compute_jacobian_6d`

```
J = [J_v; J_ω] ∈ R^{6×N}
J_v,i = z_i × (p_ee − p_i)         （revolute）
J_ω,i = z_i
```

prismatic 关节只有线速度列。输出还包含归一化奇异值、秩、条件数与
`characteristic_length`；可选 `joint_scales`、`characteristic_length`、秩容差。
这是几何 Jacobian，不是解析动力学 Jacobian。

### `common.kinematics.inverse_kinematics_3d`

加权 DLS，支持 `mode ∈ {position, full_pose}`：

```
Δq = (JᵀW_xJ + λ·W_q)⁻¹ JᵀW_x e
```

- `task_weights`（`(m,)` 或 `(m,m)` SPD）、`joint_weights`（`(N,)`/`(N,N)`）、
  `joint_scales` 可选；`mode=full_pose` 时姿态误差用四元数短弧并可选右雅可比逆。
- 阻尼生命周期：λ 初始裁剪到 `[1e-6, 1e3]`；失败试步 `λ←10λ`，成功下降
  `λ←max(λ/3, 1e-6)`；`final_damping` 报告生成当前试步的 λ，不是衰减后的下一轮值。
- 回溯最多 10 次折半；多起点含 home、显式 `seed_q`、固定 RNG（seed=7）的 12 个样本。
- 五个终态：`CONVERGED`、`GEOMETRICALLY_UNREACHABLE`、`TIMEOUT`、`MAX_ITERATIONS`、
  `SINGULAR_STALL`；种子级状态另有 `SEED_CONVERGED` / `SEED_MAX_ITERATIONS` /
  `SEED_STALL` / `SEED_DEADLINE_INTERRUPTED`。
- `include_alternatives=True` 时返回去重后的额外有效解（上限 `max_alternatives`），
  不把不可达的尝试解混入。
- 可选 `timeout_s`、`max_iterations`、`damping`、`random_starts`、
  `max_damping_attempts`、`max_backtrack_attempts`。

### `common.kinematics.check_reachability_3d`

- 先做共享几何上界判定（`geometric_bound_m` + 容差），再执行两次独立 IK，
  区分“几何不可达”与“数值未收敛”。
- 输出 `reachable / joint_positions / status / reason / error_m /
  reachability_evidence`；不可达是合法否定评估。

## 支持范围与限制

- 只支持**单条** `planar_revolute` 或 `serial_chain` 串联臂；不支持双臂、移动底盘、
  人形机器人、闭链或关节类型混用的通用模型，也不提供 URDF 导入。
- 3D 只覆盖运动学：无动力学、接触力、碰撞约束或轨迹优化。
- 平面 IK 仅 position-only；3D IK 的 `full_pose` 也只在模型能表达姿态时有效。
- 关节限位只检查硬限位，不检查速度/加速度/碰撞。
- 不提供 TF 动态坐标查询或坐标树管理；所有位姿以模型声明的 base frame 解释。

## 参考实现

- ROS 2 `geometry2` / tf2：坐标系方向与四元数约定。
- Eigen `Quaterniond` / `AngleAxisd`：四元数与旋转矩阵互转。
- SciPy `Rotation`：`as_quat()` scalar-last、`canonical` 符号约定。
- Drake `RotationMatrixToQuaternion`：四分支数值稳定 Shepperd 法。
- Buss & Kim, *Selectively Damped Least Squares for Inverse Kinematics*（DLS/阻尼思想）；
  Siciliano & Khatib, *Springer Handbook of Robotics*（几何 Jacobian 与奇异性）。
