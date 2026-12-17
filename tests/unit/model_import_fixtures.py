"""Analytic two-joint chain. All XML fixtures are written to temporary directories."""
from pathlib import Path
import tempfile
import numpy as np

from runtime.robot_models import load_mjcf, load_urdf


def read(xml, base="base", tip="tool", loader=load_urdf):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "model.xml"
        path.write_text(xml, encoding="utf-8")
        return loader(path, base_link=base, end_effector_link=tip)


URDF = """<robot name="fixture">
<link name="base"/><link name="mount"/><link name="arm"/><link name="slide"/>
<link name="f"/><link name="tool"/><link name="other"/>
<joint name="off" type="fixed"><parent link="base"/><child link="other"/></joint>
<joint name="wrist" type="fixed"><parent link="slide"/><child link="f"/>
<origin xyz=".3 0 0" rpy="1.5707963267948966 0 0"/></joint>
<joint name="tcp" type="fixed"><parent link="f"/><child link="tool"/>
<origin xyz="0 0 .2"/></joint>
<joint name="turn" type="revolute"><parent link="mount"/><child link="arm"/>
<origin xyz="0 .2 0"/><axis xyz="0 1 1"/>
<limit lower="-1.5707963267948966" upper="1.5707963267948966" velocity="1.5"/></joint>
<joint name="travel" type="prismatic"><parent link="arm"/><child link="slide"/>
<origin xyz=".6 0 0"/><axis xyz="2 0 0"/>
<limit lower="-.1" upper=".3" velocity=".4"/></joint>
<joint name="stand" type="fixed"><parent link="base"/><child link="mount"/>
<origin xyz=".1 .2 .3" rpy="0 0 1.5707963267948966"/></joint></robot>"""

MJCF = """<mujoco model="fixture"><worldbody><body name="base">
<body name="other"/><body name="mount" pos=".1 .2 .3" quat="1 0 0 1">
<body name="arm" pos="0 .2 0"><joint name="turn" axis="0 1 1" range="-90 90"/>
<body name="slide" pos=".6 0 0"><joint name="travel" type="slide" axis="1 0 0" range="-.1 .3"/>
<body name="f" pos=".3 0 0" euler="90 0 0"><body name="tool" pos="0 0 .2"/>
</body></body></body></body></body></worldbody></mujoco>"""


def oracle(q):
    # Independent matrix product, no library rotation or parser calls.
    a = 1 / np.sqrt(2)
    skew = np.array([[0, -a, a], [a, 0, 0], [-a, 0, 0]])
    R = np.eye(3) + np.sin(q[0])*skew + (1-np.cos(q[0]))*(skew @ skew)
    Rz = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    T = np.eye(4)
    T[:3, :3] = Rz @ R @ Rx
    T[:3, 3] = [-.1, .2, .3] + Rz @ R @ np.array([.9+q[1], -.2, 0.])
    return T


def central_difference(q):
    T = oracle(q)
    J = np.zeros((6, 2))
    for i, step in enumerate(1e-6 * np.eye(2)):
        d = (oracle(q+step) - oracle(q-step)) / 2e-6
        omega = d[:3, :3] @ T[:3, :3].T
        J[:, i] = [*d[:3, 3], omega[2, 1], omega[0, 2], omega[1, 0]]
    return J
