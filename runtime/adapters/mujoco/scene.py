"""runtime.adapters.mujoco.scene — 按 RobotModel 生成平面机械臂 MuJoCo 场景。

场景与库内约定保持一致：
- 右手系、Z 向上、长度 m、角度 rad（MJCF 显式设置 ``angle="radian"``）；
- 三连杆平面臂位于 z=0 平面，末端 site ``ee`` 与 ``forward_kinematics`` 一致；
- 桌面平面位于 z=-0.02，默认 4cm 方块中心位于 z=0（落地时物理中心 z≈0）；
- 方块是带 free joint 的真实刚体，受重力与桌面接触约束；
- 机械臂连杆关闭碰撞（ctype/contype=0），抓取通过 MuJoCo weld 等式约束实现；
  这是简化仿真，不是接触力/摩擦抓取，也不支持垂直升降。
"""
from __future__ import annotations

from dataclasses import dataclass
from xml.sax.saxutils import escape, quoteattr

from core import RobotModel
from core.exceptions import ConfigurationError

TABLE_SURFACE_Z = -0.02
DEFAULT_TIMESTEP = 0.002
DEFAULT_OBJECT_RGBA = {
    "red_cube": (1.0, 0.15, 0.15, 1.0),
    "green_cube": (0.15, 0.8, 0.15, 1.0),
}


@dataclass(frozen=True)
class SceneObjectSpec:
    """场景中的自由刚体方块规格（position 为方块中心，dimensions 为全尺寸）。"""
    object_id: str
    position: tuple[float, float, float]
    dimensions: tuple[float, float, float]
    semantic_label: str
    rgba: tuple[float, float, float, float] = (0.8, 0.8, 0.8, 1.0)


DEFAULT_SCENE_OBJECTS: tuple[SceneObjectSpec, ...] = (
    SceneObjectSpec(
        object_id="red_cube", position=(0.35, 0.15, 0.0),
        dimensions=(0.04, 0.04, 0.04), semantic_label="red_cube",
        rgba=DEFAULT_OBJECT_RGBA["red_cube"],
    ),
    SceneObjectSpec(
        object_id="green_cube", position=(0.45, -0.10, 0.0),
        dimensions=(0.04, 0.04, 0.04), semantic_label="green_cube",
        rgba=DEFAULT_OBJECT_RGBA["green_cube"],
    ),
)


def _validate_object_id(object_id: str) -> str:
    if not isinstance(object_id, str) or not object_id.strip():
        raise ConfigurationError("MuJoCo 物体 ID 必须为非空字符串")
    if any(not (ch.isalnum() or ch == "_") for ch in object_id):
        raise ConfigurationError("MuJoCo 物体 ID 仅允许字母、数字和下划线",
                                 object_id=object_id)
    return object_id


def _link_bodies_xml(model: RobotModel) -> tuple[str, str]:
    """返回 (连杆嵌套 XML, 末连杆 body 名称)。"""
    lengths = [float(x) for x in model.link_lengths]
    dof = model.dof
    last_body = f"link{dof}"

    def build(index: int) -> str:
        name = f"link{index + 1}"
        pos = "0 0 0" if index == 0 else f"{lengths[index - 1]} 0 0"
        length = lengths[index]
        mass = max(0.05, 2.5 * length)
        inner = []
        if index == dof - 1:
            inner.append(
                f'<site name="ee" pos="{length} 0 0" size="0.01" rgba="0.1 0.4 1 1"/>'
            )
            # 腕部相机：随末连杆旋转，从末端上方俯视工作平面。
            inner.append(
                f'<camera name="wrist" pos="{length:.17g} 0 0.10" '
                f'xyaxes="1 0 0 0 1 0" fovy="60"/>'
            )
            # 视觉夹爪指示（不参与碰撞）；抓取由 weld 等式约束完成。
            inner.append(
                f'<geom type="box" pos="{length} 0.02 0" size="0.01 0.004 0.008" '
                f'mass="0.01" rgba="0.2 0.2 0.2 1" contype="0" conaffinity="0"/>'
            )
            inner.append(
                f'<geom type="box" pos="{length} -0.02 0" size="0.01 0.004 0.008" '
                f'mass="0.01" rgba="0.2 0.2 0.2 1" contype="0" conaffinity="0"/>'
            )
        if index + 1 < dof:
            inner.append(build(index + 1))
        child_xml = "\n".join(inner)
        return (
            f'<body name="{name}" pos="{pos}">\n'
            f'  <joint name={quoteattr(model.joint_names[index])} type="hinge" '
            f'axis="0 0 1" range="{float(model.joint_lower[index]):.17g} '
            f'{float(model.joint_upper[index]):.17g}" '
            f'limited="true" armature="0.02"/>\n'
            f'  <geom type="capsule" fromto="0 0 0 {length:.17g} 0 0" size="0.012" '
            f'mass="{mass:.17g}" contype="0" conaffinity="0" rgba="0.3 0.5 0.8 1"/>\n'
            f'  {child_xml}\n'
            f'</body>'
        )

    return build(0), last_body


def _object_body_xml(spec: SceneObjectSpec) -> str:
    oid = _validate_object_id(spec.object_id)
    dx, dy, dz = (float(v) for v in spec.dimensions)
    px, py, pz = (float(v) for v in spec.position)
    mass = max(0.02, dx * dy * dz * 800.0)
    rgba = " ".join(f"{float(v):g}" for v in spec.rgba)
    return (
        f'<body name="{oid}" pos="{px:.17g} {py:.17g} {pz:.17g}">\n'
        f'  <freejoint name="{oid}_free"/>\n'
        f'  <geom name="{oid}_geom" type="box" '
        f'size="{dx / 2:.17g} {dy / 2:.17g} {dz / 2:.17g}" '
        f'mass="{mass:.17g}" rgba="{rgba}" friction="1 0.005 0.0001"/>\n'
        f'</body>'
    )


MODEL_CAMERAS = ("overview", "top", "wrist")


def build_scene_xml(
    model: RobotModel,
    objects: tuple[SceneObjectSpec, ...] = DEFAULT_SCENE_OBJECTS,
    *,
    timestep: float = DEFAULT_TIMESTEP,
) -> str:
    """根据 RobotModel 和物体规格生成完整 MJCF XML 字符串。"""
    if not isinstance(model, RobotModel):
        raise ConfigurationError("MuJoCo 场景需要 RobotModel")
    if model.kinematics_type != "planar_revolute":
        raise ConfigurationError(
            "MuJoCo 平面场景仅支持 planar_revolute 模型",
            kinematics_type=model.kinematics_type,
        )
    if not (model.joint_names and len(model.joint_names) == model.dof):
        raise ConfigurationError("MuJoCo 场景需要完整关节名称")
    if not 0.0 < float(timestep) <= 0.01:
        raise ConfigurationError("MuJoCo timestep 必须在 (0, 0.01] 秒内", timestep=timestep)

    ids = [spec.object_id for spec in objects]
    if len(set(ids)) != len(ids):
        raise ConfigurationError("MuJoCo 场景物体 ID 必须唯一", object_ids=ids)

    arm_xml, last_body = _link_bodies_xml(model)
    object_xml = "\n".join(f"    {_object_body_xml(spec)}" for spec in objects)
    actuators = "\n".join(
        f'    <position name="act_{escape(name)}" joint={quoteattr(name)} '
        f'kp="200" kv="15" ctrllimited="true" '
        f'ctrlrange="{float(model.joint_lower[i]):.17g} '
        f'{float(model.joint_upper[i]):.17g}" '
        f'forcelimited="true" forcerange="-80 80"/>'
        for i, name in enumerate(model.joint_names)
    )
    welds = "\n".join(
        f'    <weld name="weld_{escape(spec.object_id)}" body1="{last_body}" '
        f'body2="{escape(spec.object_id)}" active="false" solref="0.01 1"/>'
        for spec in objects
    )
    return f"""<mujoco model="robot_skill_library_planar_arm">
  <compiler angle="radian"/>
  <option timestep="{float(timestep):.17g}" gravity="0 0 -9.81"
          iterations="50" tolerance="1e-8"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
  </visual>
  <worldbody>
    <light pos="0 0 2" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>
    <camera name="overview" pos="0.35 -0.75 0.65"
            xyaxes="1 0 0 0 0.6547 0.7559" fovy="45"/>
    <camera name="top" pos="0.35 0 1.0" xyaxes="1 0 0 0 1 0" fovy="45"/>
    <geom name="table" type="plane" size="2 2 0.05"
          pos="0 0 {TABLE_SURFACE_Z:.17g}"
          friction="1 0.005 0.0001" rgba="0.82 0.82 0.82 1"/>
    {arm_xml}
{object_xml}
  </worldbody>
  <actuator>
{actuators}
  </actuator>
  <equality>
{welds}
  </equality>
</mujoco>
"""


__all__ = [
    "DEFAULT_SCENE_OBJECTS", "DEFAULT_TIMESTEP", "MODEL_CAMERAS", "TABLE_SURFACE_Z",
    "SceneObjectSpec", "build_scene_xml",
]
