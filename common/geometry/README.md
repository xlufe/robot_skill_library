# common/geometry — 空间几何

状态：**已实现**。10 个已注册 L1 技能：旋转矩阵↔四元数、SE(3) 变换分解、
单点坐标系变换、Pose 组合/求逆、Transform 链式组合/求逆、Pose↔Transform 转换。
数值契约统一由 [`common/_validation.py`](../_validation.py) 校验；四元数与位姿数学本体在
`core/types.py`，本模块只做契约校验、链式组合语义与错误归一。

## 统一约定（ROS 2 tf2 / Eigen / SciPy）

| 项 | 约定 |
|---|---|
| 四元数 | `(x, y, z, w)` scalar-last，单位范数；`q` 与 `-q` 等价 |
| 齐次变换 | `T = [[R, t], [0,0,0,1]] ∈ SE(3)`，`R ∈ SO(3)`，`t` 单位 m |
| 变换方向 | `T_target_source`：`p_target = R·p_source + t`（parent ← child，ROS 2 `TransformStamped`） |
| 反向变换 | `T⁻¹ = [[Rᵀ, −Rᵀt], [0,1]]`；Pose 反向用 `Pose.inverse()` |
| Pose | `Pose` 表示 `T_target_source`：`position=t`、`orientation` 为 `(x,y,z,w)`；`frame_id` 记录 target frame 名 |

## `common.geometry.rotmat_to_quat`

Shepperd 四分支法（与 Drake `RotationMatrixToQuaternion` 同构）：

```
tr = tr(R)
tr > 0      : s = 2√(tr+1),           w = s/4, x = (R21−R12)/s, ...
R00 主导    : s = 2√(1+R00−R11−R22),  x = s/4, w = (R21−R12)/s, ...
R11 主导    : s = 2√(1+R11−R00−R22),  y = s/4, w = (R02−R20)/s, ...
R22 主导    : s = 2√(1+R22−R00−R11),  z = s/4, w = (R10−R01)/s, ...
```

- 输入 `matrix (3,3)` 必须属于 SO(3)（正交且 det=+1，容差 1e-6）；输出 `(4,)` 单位四元数。
- 可选参数 `canonical`：True 时返回 `w>=0` 的规范符号
  （对应 SciPy `Rotation.as_quat(canonical=True)`）。
- 非正交、det=-1、NaN/Inf、形状错误均拒绝，不做 SVD/极分解投影修正。

## `common.geometry.quat_to_rotmat`

```
R(q̂) = I + 2·ŵ·[q̂ᵥ]× + 2·[q̂ᵥ]×²
R = [[1−2(y²+z²), 2(xy−zw),   2(xz+yw)],
     [2(xy+zw),   1−2(x²+z²), 2(yz−xw)],
     [2(xz−yw),   2(yz+xw),   1−2(x²+y²)]]
```

- 输入 `(4,)` 非零有限四元数；**非单位输入会自动归一化**（显式契约）。
- 输出 `(3,3)` 属于 SO(3)；零范数/形状错误/NaN 拒绝。

## `common.geometry.decompose_transform`

```
t = T[0:3, 3]                       （m）
R = T[0:3, 0:3]
q = rotmat_to_quat(R)               （(x,y,z,w) 单位四元数）
重构 T' = [[quat_to_rotmat(q), t], [0,0,0,1]] ≈ T，误差 ≤ 1e-6
```

## `common.geometry.coordinate_transform`

```
p_target = R_target_source · p_source + t_target_source
R_target_source = quat_to_rotmat(pose.orientation)
t_target_source = pose.position
```

- 方向固定 source→target；反向请用 `pose.inverse()`。
- 可选参数 `target_frame`：提供时必须与 `pose.frame_id` 一致，否则拒绝
  （防止把变换方向传反）。`pose.frame_id` 为空也拒绝。

## SE(3) 组合 / 求逆 / 转换

| skill_id | 公式 | 输入 → 输出 |
|---|---|---|
| `pose_compose` | `T_A_C = T_A_B·T_B_C`，`q_A_C=q_a⊗q_b` | `pose_a`、`pose_b` → `Pose`（frame_id 继承 pose_a） |
| `pose_inverse` | `T⁻¹=[[Rᵀ,−Rᵀt],[0,1]]`，`q⁻¹=q*` | `Pose` → `Pose`（可选 `source_frame` 标签） |
| `transform_compose` | `result = T_n @ … @ T_2 @ T_1`（`transforms[0]` 先作用于点） | `(4,4)` 或 `(N,4,4)`，`1≤N≤256` → `(4,4)` |
| `transform_inverse` | `T⁻¹=[[Rᵀ,−Rᵀt],[0,1]]` | `(4,4)` → `(4,4)` |
| `pose_to_transform` | `T=[[R(q),p],[0,1]]` | `Pose` → `(4,4)` |
| `transform_to_pose` | `p=T[:3,3]`，`q=rotmat_to_quat(T[:3,:3])` | `(4,4)` → `Pose`（可选 `frame_id` 标签） |

> 链式组合只做纯数学矩阵乘法：**不**实现 ROS TF lookup、动态坐标树或外部状态管理；
> Pose 只携带 target frame 名称，中间 frame 名称需调用方自行保证一致。

## 包围盒碰撞（`common.geometry.collision`）

不作为独立注册技能，供 `planning.check_collision` 与 `feedback.detect_collision_event` 复用：

- `obb_from_object`：`ObjectState.dimensions`（全边长）与 `pose`（盒中心）→ OBB。
- `obb_intersects`：有向包围盒分离轴定理（3+3+9 轴），`padding_m` 向外扩张两个盒子。
- `sphere_intersects_obb`：末端球体与包围盒最近点距离判定。
- `collision_pairs` / `end_effector_collisions`：稳定排序的碰撞对/物体列表。
- `common_frame`：要求所有物体处于同一坐标系。

局限：只做包围盒近似，不处理机器人连杆网格、三角面片或真实碰撞引擎。

## 测试

- `tests/unit/test_common_math.py` — 基础回归
- `tests/unit/test_common_geometry.py` — 四分支覆盖、SE(3) 校验、方向语义、异常
- `tests/unit/test_common_se3.py` — 组合/求逆/链式顺序/往返/异常（非 SE(3)、空链、超长链）

## 标定相机

camera.py 使用光学系 +Z 朝前、+X 朝右、+Y 朝下。camera_pose 表示 T_target_camera。project_points 用逆变换将目标系点送回光学系，unproject_pixels 使用正变换。两个方向复用 Common 齐次变换和 Pose 运算。单像素、深度图以及批量反投影共用 pinhole_xyz。
