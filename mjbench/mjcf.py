"""MJCF generator for the 7-DoF arm + table + cube."""
from __future__ import annotations

import numpy as np

from mjbench import kinematics as K

KP = np.array([400.0, 400.0, 400.0, 400.0, 250.0, 250.0, 250.0])
KV = np.array([40.0, 40.0, 40.0, 40.0, 25.0, 25.0, 25.0])
FORCE = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0])
CUBE_HALF = 0.02
TIP_RADIUS = 0.012


def _f(v) -> str:
    return " ".join(f"{x:.7g}" for x in v)


def build_mjcf(timestep: float = 0.004, cube_friction: float = 0.6) -> str:
    # Nested kinematic chain; every link is gravity-compensated (gravcomp) so the position
    # actuators only fight inertia/contacts, mirroring a gravity-compensated real arm.
    body_open, body_close = [], []
    for i in range(K.N_JOINTS):
        j = i + 1
        body_open.append(
            f'<body name="link{j}" pos="{_f(K.BODY_POS[i])}" quat="{_f(K.BODY_QUAT[i])}" gravcomp="1">\n'
            f'  <inertial pos="0 0 0.05" mass="2.0" diaginertia="0.02 0.02 0.02"/>\n'
            f'  <joint name="joint{j}" type="hinge" axis="0 0 1" range="{K.JOINT_LO[i]:.5f} {K.JOINT_HI[i]:.5f}" '
            f'damping="1.0" armature="0.1" frictionloss="0.05"/>\n'
            f'  <geom type="capsule" fromto="0 0 0 0 0 0.08" size="0.045" rgba="0.92 0.92 0.92 1"/>'
        )
        body_close.append("</body>")
    hand = (
        f'<body name="hand" pos="{_f(K.HAND_POS)}" quat="{_f(K.HAND_QUAT)}" gravcomp="1">\n'
        f'  <inertial pos="0 0 0.05" mass="0.7" diaginertia="0.002 0.002 0.002"/>\n'
        f'  <geom type="box" size="0.03 0.1 0.03" pos="0 0 0.03" rgba="0.3 0.3 0.3 1"/>\n'
        f'  <geom name="tip" type="sphere" size="{TIP_RADIUS}" pos="{_f(K.EE_OFFSET)}" mass="0.01" '
        f'contype="1" conaffinity="1" friction="0.5 0.005 0.0001" rgba="0.9 0.2 0.2 1"/>\n'
        f'  <site name="ee" pos="{_f(K.EE_OFFSET)}" size="0.005"/>\n'
        f"</body>"
    )
    chain = "\n".join(body_open) + "\n" + hand + "\n" + "\n".join(reversed(body_close))
    actuators = "\n".join(
        f'<position name="act{i + 1}" joint="joint{i + 1}" kp="{KP[i]:g}" kv="{KV[i]:g}" '
        f'ctrlrange="{K.JOINT_LO[i]:.5f} {K.JOINT_HI[i]:.5f}" forcerange="-{FORCE[i]:g} {FORCE[i]:g}"/>'
        for i in range(K.N_JOINTS)
    )
    return f"""<mujoco model="mjbench_arm">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{timestep:g}" integrator="implicitfast" gravity="0 0 -9.81"/>
  <default>
    <geom contype="0" conaffinity="0"/>
  </default>
  <worldbody>
    <light pos="0.5 0 2" dir="0 0 -1"/>
    <geom name="table" type="box" size="0.6 0.7 0.01" pos="0.5 0 -0.01" contype="1" conaffinity="1"
          friction="0.8 0.005 0.0001" rgba="0.55 0.45 0.35 1"/>
    <body name="link0">
      <geom type="cylinder" size="0.07 0.05" pos="0 0 0.05" rgba="0.8 0.8 0.8 1"/>
{chain}
    </body>
    <body name="cube" pos="0.45 0 {CUBE_HALF}">
      <freejoint name="cube_free"/>
      <geom name="cube" type="box" size="{CUBE_HALF} {CUBE_HALF} {CUBE_HALF}" mass="0.05" contype="1" conaffinity="1"
            friction="{cube_friction:g} 0.005 0.0001" rgba="0.2 0.5 0.9 1"/>
    </body>
  </worldbody>
  <actuator>
{actuators}
  </actuator>
</mujoco>
"""
