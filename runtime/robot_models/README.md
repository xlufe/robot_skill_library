# 从本地 XML 导入串联链

```python
from runtime.robot_models import load_urdf, load_mjcf
from common.kinematics.core_3d import forward_kinematics_3d

model = load_urdf("arm.urdf", base_link="base", end_effector_link="tool")
fk = forward_kinematics_3d(model.home_configuration, model)
# 对 MJCF 也可用 load_mjcf("arm.xml", base_link="world", end_effector_link="tool")
```

只读本地 UTF-8 文件。无 MuJoCo 依赖、文件上传、动态注册或控制能力授权。返回 core/types.py 的 RobotModel.create_serial_chain 结果。平面模型仍可用 RobotModel.create_planar_arm。

- 必须命名机器人、关节、连杆或 body。显式选择祖先和后代作为基座与末端。允许有分支，整棵树先查重、查环、查连接和支持范围。只保留所选链，至少需要一个活动关节。固定段按父到子顺序连乘，链尾固定变换写入 end_effector_offset。
- URDF 仅支持已展开的 fixed、revolute 和 prismatic，使用米、弧度、固定轴 XYZ 的 rpy。缺省转轴为 +X。缺少有限上下限、continuous、mimic、浮动与多自由度关节均拒绝。velocity 缺省为 None，单位 rad/s 或 m/s。传动、材质、碰撞外形、惯量和控制器信息不用于推导运动学。
- MJCF 采用局部坐标，world 为隐式根。支持无关节固定 body，或每个 body 一个零 ref 的 hinge/slide。pos、quat、euler、axisangle 按文件约定解析，wxyz 显式转 xyzw。角度默认 degree，可选 radian。hinge 范围同步转换，slide 始终以米计。角度顺序与默认值见 [MuJoCo XML 参考](https://mujoco.readthedocs.io/en/stable/XMLreference.html#compiler)。旋转轴默认 +Z，非零关节锚点 a 采用 T_body · Trans(a) · Motion(q) · Trans(−a)。range 须显式给出且启用，自动限位默认打开。没有关节速度信息时保留 None，不用电机参数推断。
- 不支持 include、default、class、childclass、site、frame、复合 body 关节、freejoint、ball、非零 ref、global 坐标、xyaxes、zaxis、等式约束或闭链。遇到这些结构会拒绝。导入器只读运动学子集，不验证完整仿真场景的材料或动力学语义。
- 每个关节的 home 为 0 投影到文件给定的限位区间，仅作数值初始化。速度信息不齐时保留逐关节值，模型级 max_velocity 为 None。未知硬件、力矩和控制信息不填入模型。导入模型不声明平移、抓取或垂直控制能力。
