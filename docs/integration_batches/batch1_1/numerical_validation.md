# Batch 1.1 数值验证结果

原始数据来自真实执行：[logs/numerical_validation_with_optional.json](logs/numerical_validation_with_optional.json)（隔离环境安装 SciPy 1.18.1 / MuJoCo 4.1.0）、[logs/numerical_validation_plain.json](logs/numerical_validation_plain.json)（主环境，可选段标记未执行）与 [logs/before_after_pca_ransac.txt](logs/before_after_pca_ransac.txt)。以下数字均为脚本实际输出，未手填。

## 1. PCA / 退化判断

容差/依据：

- `numerical_rank` 容差：`max(max(N,3)·eps·s1, max(N,3)·eps·√N·max|P|)`；`eps=2.22e-16`。
- 双精度厚度底噪：`relative_thickness_floor = √(max(N,3)·eps)`；与平移/尺度无关。
- 有效秩上限：`min(3, 独立点数-1)`。
- 测量分辨率：仅当提供 `measurement_resolution_m` 时比较 `dimensions_m[2]` 与该分辨率。

| 用例（输入） | N | valid | rank / num / eff | 独立点 | 相对厚度 | 数值底噪 | degeneracy_type | failure_reason |
|---|---:|---|---|---:|---:|---:|---|---|
| 3 个非共线点 | 3 | false | 2/2/2 | 3 | 0 | 2.58e-8 | coplanar | rank_deficient |
| 精确共面 10×10 网格 | 100 | false | 2/2/2 | 100 | 0 | 1.49e-7 | coplanar | rank_deficient |
| 平面 + 1e-9 m 噪声（无分辨率） | 400 | false | 3/3/3 | 400 | 1.606e-9 | 2.98e-7 | coplanar | thickness_below_numerical_floor |
| 平面 + 1e-6 m 噪声（无分辨率） | 400 | true | 3/3/3 | 400 | 1.696e-6 | 2.98e-7 | none | — |
| 同一 1e-6 m 噪声平面，分辨率 1e-4 m | 400 | false | 3/3/3 | 400 | 1.861e-6 | 2.98e-7 | coplanar | thickness_below_measurement_resolution |
| 精确非轴共线点 | 20 | false | 1/1/1 | 20 | 3.15e-33 | 6.66e-8 | collinear | rank_deficient |
| 直线 + 1e-9 m 扰动 | 100 | false | 3/3/3 | 100 | 1.371e-9 | 1.49e-7 | collinear | thickness_below_numerical_floor |
| 全部点重合 `[1.5,-2,0.3]` | 10 | false | 0/0/0 | 1 | 0 | 4.71e-8 | coincident | rank_deficient |
| 正常盒 2×3×4 m | 8 | true | 3/3/3 | 8 | 0.5 | 4.22e-8 | none | — |
| 任意轴旋转盒 2×3×4 m | 8 | true | 3/3/3 | 8 | 0.5 | 4.22e-8 | none | — |
| 薄板 1×1×1e-3 m（无分辨率） | 242 | true | 3/3/3 | 242 | 1.581e-3 | 2.32e-7 | none | — |
| 薄板，分辨率 1e-4 m | 242 | true | 3/3/3 | 242 | 1.581e-3 | 2.32e-7 | none | —（above_measurement_resolution） |
| 薄板，分辨率 1e-2 m | 242 | false | 3/3/3 | 242 | 1.581e-3 | 2.32e-7 | coplanar | thickness_below_measurement_resolution |
| 球面 300 点 | 300 | true | 3/3/3 | 300 | 0.9999 | 2.58e-7 | none | —（continuous_ambiguity=true） |
| 圆柱侧面 256 点 | 256 | true | 3/3/3 | 256 | 0.7071 | 2.38e-7 | none | —（continuous_ambiguity=true） |
| 大偏移 1e6 m 小盒 0.1×0.05×0.02 m | 8 | true | 3/3/3 | 8 | 0.2 | 4.22e-8 | none | — |
| 同盒缩放 1e-3 / 1e3 | 8 | true | 3/3/3 | 8 | 0.5 / 0.5 | 4.22e-8 | none | — |

补充断言（单元测试中核对，全部通过）：

- 大偏移小盒与无偏移尺寸差 1.86e-10 m、质心差 1.16e-10 m（测试容差 1e-9 m）。
- 旋转盒尺寸误差 < 1e-10 m；旋转矩阵正交性/行列式/四元数一致性在 1e-12 内。
- 局部遮挡+非均匀采样：有效秩 3、valid=true、质心等于可见点均值、全部点包含于 OBB、ambiguity_reasons 含 `visible_samples_only`。
- 球/圆柱 `continuous_ambiguity=true` 且含相邻特征值 close 原因；旋转盒/正常盒 `continuous_ambiguity=false`。

## 2. RANSAC 平面分割（重复点）

输入均为同一平面 `z = 0.2x - 0.3y + 0.5`（规范法向 `[-0.2,0.3,1]/√1.13`），`distance_threshold_m=1e-5`（除特别说明）。表中误差为拟合平面相对解析平面的最大绝对分量误差。

| 用例 | 输入点数 | unique / duplicate | valid | 内点 / 外点 | degenerate_sample_count | 法向/平面最大误差 | failure_reason / detail |
|---|---:|---|---:|---|---:|---|---|
| 9999 唯一点 + 1 重复 | 10000 | 9999 / 1 | true | 10000 / 0 | 0 | 1.11e-16 / 1.44e-15 | — |
| 10% 重复率 | 100 | 90 / 10 | true | 100 / 0 | 0 | 1.11e-16 / 1.11e-16 | — |
| 50% 重复率 | 100 | 50 / 50 | true | 100 / 0 | 0 | 2.22e-16 / 2.22e-16 | — |
| 90% 重复率 | 200 | 20 / 180 | true | 200 / 0 | 0 | 2.22e-16 / 2.22e-16 | — |
| 全部点重合 | 10 | 1 / 9 | false | 0 / 10 | 0 | — | duplicate_points / all_points_coincident |
| 仅两个独立点 | 5 | 2 / 3 | false | 0 / 5 | 0 | — | duplicate_points / insufficient_unique_points |
| 三个独立非共线点 | 3 | 3 / 0 | true | 3 / 0 | 0 | 平面精确 `[0,0,1,-1]`（误差 0） | — |
| 80 平面点 + 15 z 轴共线 + 10 x 轴共线 | 105 | 105 / 0 | true | 80 / 25 | 2 | 平面 z=0 误差 0 | — |
| 30 平面点 + 500 份同一离群点 | 530 | 31 / 499 | true | 30 / 500 | 0 | 平面 z=0 误差 0 | — |

另经单元测试核对：同输入/同种子两次结果逐项相等；打乱输入顺序后平面参数一致且索引按原始行重映射；重复坐标的所有副本同属内点或同属外点；`inlier_indices ∪ outlier_indices` 精确等于 `0..N-1` 且不重叠；存在种子使退化三点采样实际被跳过（`degenerate_sample_count > 0`）但仍返回有效平面。

## 3. SciPy 可选后端对照

环境：隔离目录 SciPy 1.18.1（不是 Library 依赖）；数据为固定种子标准正态点云，`k=8, std_ratio=1`。容差依据：k≤8 个欧氏距离在 float64 求和/平均的舍入量级约 1e-16（坐标 O(1)），采用绝对/相对 1e-12 验证并有裕量；与独立暴力算法核对误差为 0。

| N | NumPy 耗时 s | SciPy 耗时 s | NumPy 峰值内存 | SciPy 峰值内存 | 平均距离最大绝对差 | 阈值绝对差 | 保留数 | 索引/掩码/点云一致 | 暴力对照误差 |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 100 | 0.00057 | 0.00046 | 0.37 MB | 0.04 MB | 4.44e-16 | 0 | 86 | 是 | 0 |
| 1000 | 0.0192 | 0.00195 | 7.31 MB | 0.38 MB | 2.22e-16 | 1.11e-16 | 886 | 是 | 0 |
| 10000 | 1.802 | 0.01797 | 14.77 MB | 2.62 MB | 1.11e-16 | 0 | 9002 | 是 | 0 |

时间/内存为本次 Windows 环境 tracemalloc/单次计时，不含 SciPy 导入时间，不做跨设备承诺。

边界数据对照：

| 用例 | 最大平均距离差 | 阈值差 | 索引/掩码/点云一致 |
|---|---:|---:|---|
| 150 点 + 前 30 点各重复 5 次 | 2.22e-16 | 0 | 是 |
| 5×5×4 等距网格 100 点，k=6 | 0 | 0 | 是 |
| 12 个全重合点，k=5 | 0 | 0 | 是（均保留且距离 0） |

阈值附近样本（8 点直线型数据，k=2，指定点 j=7，其均距作为阈值等式目标）：

| 条件 | std_ratio | NumPy 保留 j | SciPy 保留 j | 阈值差 | 依据 |
|---|---:|---|---|---:|---|
| 恰好 `d_j == threshold` | 2.135232803909305 | 是 | 是 | 0 | 两后端 `<=` 边界一致 |
| 阈值下方 1e-6 相对裕量 | 2.135231803909305 | 否 | 否 | 0 | 距离比阈值大约 4.35e-6 m |
| 阈值上方 1e-6 相对裕量 | 2.135233803909305 | 是 | 是 | 0 | 距离比阈值小约 4.35e-6 m |

SciPy 缺失路径：主环境与模拟 `sys.modules` 缺失测试均抛 `ValidationError("scipy 后端需单独安装可选依赖 scipy")`，不回退 NumPy、不返回成功。

## 4. URDF 独立数值验证

输入链包含连续固定关节 2 个、非零 RPY、非坐标轴 revolute 轴 `(1,2,2)`、prismatic 轴 `(0,-1,1)`、链尾固定工具偏移、侧支路、限位 (-1.2,1.4)/(-0.2,0.35) 与速度 (1.7,0.6)。独立参考由测试内基础旋转/齐次矩阵按解析公式直接相乘构造（不调用解析器旋转工具）。

| 指标 | 5 组构型结果 |
|---|---:|
| 最大位置误差 | 8.89e-17 m |
| 平均位置误差 | 5.70e-17 m |
| 最大旋转角误差 | 3.14e-16 rad |
| Jacobian 中心差分最大误差（步长 1e-6） | 2.01e-10 |

同时核对关节名称与顺序、类型、归一化轴、限位、速度、home 裁剪、基座/末端 frame、末端固定偏移矩阵；全部通过。

## 5. MJCF 独立数学验证（无 MuJoCo）

独立矩阵公式覆盖默认 degree、显式 degree、radian、`eulerseq="zyx"`、quat wxyz→xyzw、axisangle、非零 joint.pos 锚点、非零 body.pos、body 旋转、多层嵌套、hinge+slide 混合、固定末端偏移、非单位基座（`base` 相对与 `world` 绝对两种基座）。

| 参考 | 最大位置误差 | 平均位置误差 | 最大旋转误差 | Jacobian 中心差分误差 |
|---|---:|---:|---:|---:|
| base 相对（默认 degree 模型） | 1.67e-16 m | 1.42e-16 m | 3.31e-16 rad | 2.71e-10 |
| world 绝对（含非单位基座变换） | 2.48e-16 m | 1.69e-16 m | 4.06e-16 rad | 1.59e-10 |

## 6. MuJoCo 4.1.0 引擎对照（仅隔离测试环境）

统一约定：同一 XML 文件；按关节名将 Library 关节顺序映射到 MuJoCo `jnt_qposadr` 设置 qpos；调用 `mj_forward`；MuJoCo 读取 `data.xpos/xmat` 的 body 坐标系原点与旋转矩阵；Library FK 输出为 base 系末端位姿。基座相对情况比较 `T_world_base^-1 @ T_world_ee` 与 Library FK（同一 base 系），`base_link="world"` 时直接与 world 位姿比较；末端参考点均为 `end_effector_link` 指定 body 的坐标系。旋转误差同时用相对旋转矩阵和四元数夹角计算，四元数公式为 `2·arccos(|dot(q1,q2)|)`，因此 q 与 -q 等价。

| 模型 | 最大位置误差 | 平均位置误差 | 最大旋转误差 | Jacobian FD 误差 | Jacobian vs MuJoCo |
|---|---:|---:|---:|---:|---:|
| 默认 degree + 嵌套 + hinge/slide + 非单位基座 | 2.62e-16 m | 2.12e-16 m | 5.98e-16 rad | 2.63e-10 | 6.66e-16 |
| `base_link="world"`（基座变换计入） | 2.00e-16 m | 1.45e-16 m | 5.79e-16 rad | 未比较（world 基座不适用 base 系 Jacobian 对照） | — |
| radian + axisangle + quat | 2.79e-16 m | 2.22e-16 m | 4.88e-16 rad | 1.81e-10 | 1.22e-15 |
| 显式 degree + `eulerseq="zyx"` | 3.78e-16 m | 2.29e-16 m | 4.32e-16 rad | 2.01e-10 | 2.78e-16 |

每组模型使用 5 组关节配置（含 0、正负、限位附近）。同时核对 Library 解析后的关节限位与 MuJoCo 编译后的 `jnt_range`（弧度/米）一致到 1e-12。MuJoCo 未安装时该测试显式 skip 并在 `remaining_issues.md` 标记；主环境 `numerical_validation_plain.json` 的 `mujoco.executed=false`。