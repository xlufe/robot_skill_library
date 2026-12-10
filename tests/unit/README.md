# tests/unit — 单元测试

状态：**已实现**。面向 L1 基础计算与基础设施：数学正确性、数值精度、边界条件、
异常输入、与成熟实现对照。

覆盖范围：

- `test_core*.py` — 数据类型、校验、坐标/单位/四元数约定、RobotModel、SkillResult；
- `test_registry.py` / `test_executor.py` — 注册、检索、依赖、执行与异常归一；
- `test_mock_adapter.py` — Mock 关节/末端/夹爪/轨迹/急停；
- `test_common_math.py`、`test_common_vectors.py`、`test_common_batch.py` — 数学与批量 Shape；
- `test_common_geometry.py`、`test_common_se3.py` — 旋转/SE(3) 组合、求逆、转换；
- `test_common_kinematics.py`、`test_ik_position_only.py` — 平面运动学；
- `test_kinematics_3d_{fk,ik,jacobian,reachability,deadline}.py` — 3D 运动学；
- `test_common_verification.py`、`test_error_codes.py` — 数值验证与 7 类错误码；
- `test_collision_geometry.py` — OBB/SAT 与球-OBB；
- `test_velocity_limits.py` — 逐关节速度权威来源与掩码合并；
- `test_run_tests_report.py` — 报告生成器与 PyYAML/shim 导入选择。

全部为进程内数值测试，不涉及真实硬件或 MuJoCo。
