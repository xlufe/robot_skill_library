# common/verification — 数值验证技能

状态：**已实现**。6 个可独立复用的 L1 验证技能。它们只做“按定义检查 + 量化误差”，
不修正输入、不执行任务动作；`status=success` 表示“验证动作完成”，结论在 outputs
（如 `valid=false` / `consistent=false` / `within_tolerance=false` 都是合法否定判定）。

## 统一约定

- 输入/输出均为 `numpy.ndarray` / `Pose` / 标量，拒绝非有限值；
- 四元数顺序 `(x, y, z, w)`；长度 m、角度 rad；
- 验证逻辑按定义独立 numpy 实现，不复用被验证的转换算法“自证”；
- FK/Jacobian 数值本体复用 `common.kinematics.core`（不重复实现算法）；
- `strict=True` 的验证技能在不一致时抛 `NUMERICAL_FAILURE` 统一错误码。

## 技能清单

| skill_id | 验证内容 | 关键输出 |
|---|---|---|
| `rotation_matrix_validity` | `shape_ok ∧ finite ∧ RᵀR=I ∧ det(R)=+1` | `valid`、`orthogonal_error`、`det` |
| `quaternion_validity` | `shape_ok ∧ finite ∧ ‖q‖>eps ∧ \|‖q‖−1\|≤atol` | `valid`、`norm`、`normalized` |
| `transform_inverse_consistency` | `T·T⁻¹≈I`、`t+R·t_inv≈0` | `consistent`、`translation_error`、`rotation_error`、`inverse` |
| `pose_error` | 位置欧氏距离 + 相对旋转角 | `position_error`、`orientation_error_rad`、`within_tolerance`、`relative_pose` |
| `fk_ik_residual` | `FK(q)` 相对目标位姿残差（IK 回代） | `position_residual_m`、`orientation_residual_rad`、`fk_pose` |
| `jacobian_numerical_verification` | 解析 J vs FK 中心差分 | `matches`、`max_abs_error`、两个 Jacobian |

## 数学公式

```
rotation_matrix_validity:
    orthogonal_error = max |RᵀR − I| ;  det_positive = |det(R) − 1| <= atol
quaternion_validity:
    norm = ‖q‖₂ ;  unit_norm = |norm − 1| <= atol ;  normalized = q / norm
transform_inverse_consistency:
    T⁻¹ = [[Rᵀ, −Rᵀt], [0,1]] ;  translation_error = ‖t + R·t_inv‖₂
    rotation_error = max |R·R_inv − I|
pose_error:
    e_p = ‖p_a − p_b‖₂ ;  q_err = q_a* ⊗ q_b ;  e_R = 2·atan2(‖q_err.v‖, |q_err.w|)
fk_ik_residual:
    e_p = ‖FK(q).position − p_target‖₂ ;  e_R = 2·atan2(‖q_err.v‖, |q_err.w|)
jacobian_numerical_verification:
    J_num[:, i] = (FK(q+εeᵢ) − FK(q−εeᵢ)) / (2ε) ;  matches = max|J − J_num| <= atol
```

## 异常与错误码

| 场景 | error_code |
|---|---|
| 输入形状/类型/有限性非法 | `VALIDATION_ERROR` |
| `transform_inverse_consistency` 输入非 SE(3) | `VALIDATION_ERROR` |
| `strict=True` 且逆一致性校验失败 | `NUMERICAL_FAILURE`（recoverable=true） |

## 测试

- `tests/unit/test_common_verification.py` — 6 个技能的正常/否定/边界/异常与 strict 错误码。
