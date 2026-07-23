import mujoco
import numpy as np

model = mujoco.MjModel.from_xml_path("mrobot.xml")
data = mujoco.MjData(model)

# Print Body Names
print("Bodies:")
for i in range(model.nbody):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
    print(f"ID {i}: {name}")

print("-" * 20)

# 1. Setup Robot at Theta=90 (Facing +Y)
# Quaternion for 90 deg around Z: [cos(45), 0, 0, sin(45)] = [0.707, 0, 0, 0.707]
theta = 1.5708
data.qpos[3:7] = [np.cos(theta / 2), 0, 0, np.sin(theta / 2)]
mujoco.mj_step(model, data)

# 2. Check Jacobian at End Effector
site_name = "end_effector"
site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
print(f"\nSite '{site_name}' ID: {site_id}")

# 6xNv Jacobian
jacp = np.zeros((3, model.nv))
jacr = np.zeros((3, model.nv))
mujoco.mj_jacSite(model, data, jacp, jacr, site_id)

# Extract Base part (Indices 0-5 for free joint usually)
# Check qpos/qvel adresses
print(f"Base qvel address: {model.jnt_dofadr[0]}")
# Usually 0 for free joint

J_base_p = jacp[:, 0:6]
J_base_r = jacr[:, 0:6]

print("\n--- Jacobian Analysis at Theta=90 deg (+Y) ---")
print("We expect qvel[0] (global x) to move EE in global x.")
print("We expect qvel[1] (global y) to move EE in global y.")
print("J_base_linear (first 3 cols):\n", J_base_p[:, 0:3])

print("\nIf we drive Forward (body x), that is Global +Y.")
print("Forward Kinematics check:")
# Set v_body = 1.0 => v_global = [0, 1, 0]
# qvel = [0, 1, 0, 0, 0, 0, ...]
data.qvel[:] = 0
data.qvel[1] = 1.0  # Global Y
# Resulting EE velocity?
# v_ee = J @ qvel
v_ee = J_base_p @ data.qvel[0:6]
print(f"Applying qvel=[0, 1, 0] (Global Y motion). Resulting EE Vel: {v_ee}")

# Now check S_base logic
c = np.cos(theta)  # 0
s = np.sin(theta)  # 1
# u = [1, 0] (Forward 1m/s)
# qdot_base = [c, s, 0, 0, 0, 0] = [0, 1, 0, 0, 0, 0]
qdot_base = np.array([c, s, 0, 0, 0, 0])
v_ee_eff = J_base_p @ qdot_base
print(
    f"Applying u=[1, 0] (Forward). Mapped qdot={qdot_base}. Resulting EE Vel: {v_ee_eff}"
)
