# common/kinematics — 运动学

状态：**已实现**。5 个已注册 L1 技能：FK、position-only IK、Jacobian、关节限位、可达性。
支持任意 DOF 的 `planar_revolute`（平面转动关节串联臂）模型。

## 模型与记号

`RobotModel(kinematics_type="planar_revolute")`：dof 个转动关节，关节 i 转轴为基座
z 轴，连杆 i 沿当前累计角方向延伸 `link_lengths[i]` 米。

```
θ_k   = Σ_{j=0..k} q_j                              （累计角，rad）
p_k   = Σ_{j=0..k-1} l_j · [cos θ_j, sin θ_j, 0]    （关节 k 原点，m）
p_end = Σ_{j=0..dof-1} l_j · [cos θ_j, sin θ_j, 0]  （末端位置，m）
R_end = Rz(θ_{dof-1})                               （末端姿态）
```

## FK — `common.kinematics.forward_kinematics`

```
FK(q) = (p_end, quat_z(θ_{dof-1})),  frame_id = "base"
```

- 输入：`joint_positions (dof,)`，rad，有限。
- 输出：`Pose`，位置 m，姿态为绕 base z 轴累计角的四元数 `(x,y,z,w)`。
- 校验：模型类型/连杆长度/限位、dof 一致、NaN/Inf 拒绝。
- 参考：ROS 2 KDL 平面链、Eigen `AngleAxisd`。

## IK — `common.kinematics.inverse_kinematics`

position-only（仅 XY 位置，z=0、末端姿态恒等）。阻尼最小二乘：

```
e(q) = p_target_xy − FK(q)_xy            ∈ R²
J    = ∂FK_xy/∂q                         ∈ R^{2×dof}
Δq   = (JᵀJ + λI)⁻¹ Jᵀ e                 （DLS / Levenberg–Marquardt 形式）
q   ← clip(q + α·Δq, q_lower, q_upper)
```

- λ 自适应：误差不下降或奇异时 `λ←10λ`；成功下降时 `λ←max(0.3λ, 1e-6)`。
- α 回溯：最多 10 次折半。
- 多起点：home、可选 `seed_q`、12 个固定种子随机样本（`default_rng(7)`），
  同一输入结果可复现。
- 返回 `status ∈ {ok, unreachable, timeout}`；不可达时 `joint_positions` 只是
  最接近目标的尝试解，不能当作有效 IK 解。
- 明确拒绝：非零 Z、非恒等末端姿态、`frame_id ∉ {base, world}`（不静默投影）。
- 可选参数：`position_tolerance`（默认 1e-3 m）、`max_iterations`（默认 300）、
  `timeout_s`（默认不限）、`robot_model`。

## Jacobian — `common.kinematics.compute_jacobian`

```
J_i = ẑ × (p_end − p_i) = [−(p_end−p_i)_y, (p_end−p_i)_x, 0]ᵀ
J   = [J_0, ..., J_{dof−1}] ∈ R^{3×dof},   J[2,:] ≡ 0
```

- 位置雅可比（m/rad），不含角速度/姿态行，不是 6D 几何雅可比。
- 与 FK 有限差分对照验证（`atol=1e-5`）。

## 关节限位 — `common.kinematics.check_joint_limits`

```
clipped = clip(q, q_lower, q_upper)
within  = all(|clipped − q| ≤ tolerance)
```

- 输入形状必须是 `(dof,)`，**不做 numpy 广播**（避免错误维度得到虚假 `True`）。
- 超限是合法否定评估：`status=success`，`within_limits=False`，`clipped` 为裁剪值。
- `tolerance` 默认 1e-9 rad，可显式指定。

## 可达性 — `common.kinematics.check_reachability`

等价于 `inverse_kinematics(target, model, seed_q=home, position_tolerance=tolerance)`：

```
reachable ⇔ status == "ok" ⇔ ‖p_target_xy − FK(q)_xy‖₂ ≤ tolerance
```

- 不可达是合法否定评估：`status=success`，`reachable=False`。
- 输出 `reachable / joint_positions / error_m / status / reason`。
- 可选参数：`tolerance`（默认 1e-3 m）、`robot_model`。

## 支持范围与限制

- 仅 `planar_revolute` 平面模型：不提供 3D 姿态、Z 高度、冗余/非平面连杆。
- IK 仅位置约束；姿态可达性、碰撞、动力学约束不在本模块。
- 关节限位只检查硬限位，不检查速度/加速度/碰撞。

## 参考实现

- ROS 2 `geometry2` / tf2：坐标系方向与四元数约定。
- Eigen `Quaterniond` / `AngleAxisd`：四元数与旋转矩阵互转。
- SciPy `Rotation`：`as_quat()` scalar-last、`canonical` 符号约定。
- Drake `RotationMatrixToQuaternion`：四分支数值稳定 Shepperd 法。
