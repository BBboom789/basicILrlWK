import mujoco
import mujoco.viewer
import time
import numpy as np

# --- 1. Load Model ---
model_path = "mrobot.xml"
model = mujoco.MjModel.from_xml_path(model_path)
data = mujoco.MjData(model)

# --- 2. Setup/Verification ---
print("\n=== Robot System Verification ===")
print(f"Total qvel (nv): {model.nv}")

# Verify indices dynamically
# We want to identify indices for: Base Vx, Base Wz, Arm Joints (7)
# Base is fixed at joint 0 (freejoint).
# Arm joints are 'panda_joint1'...'panda_joint7'.

base_joint_id = 0
arm_joint_names = [f"panda_joint{i+1}" for i in range(7)]
arm_joint_ids = [
    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in arm_joint_names
]
arm_qvel_indices = [model.jnt_dofadr[i] for i in arm_joint_ids]
arm_qpos_indices = [model.jnt_qposadr[i] for i in arm_joint_ids]
arm_limits = [model.jnt_range[i] for i in arm_joint_ids]

print(
    f"Base Joint ID: {base_joint_id} | Type: {model.jnt_type[base_joint_id]} (Free=0)"
)
print("Arm Joint Indices (qvel):", arm_qvel_indices)
print("Arm Joint Indices (qpos):", arm_qpos_indices)

# Construct Index Map for Jacobian (Excluding Vy=1, Vz=2, Wx=3, Wy=4)
# Base DOFs (Body Frame): 0=Vx, 1=Vy, 2=Vz, 3=Wx, 4=Wy, 5=Wz
# We keep 0 and 5.
jacobian_idx_map = [0, 5] + arm_qvel_indices
print("Jacobian Slice Indices:", jacobian_idx_map)
print("===============================\n")


# --- 3. Helper Classes ---


class DiffDriveController:
    def __init__(self, wheel_radius, wheel_separation):
        self.r = wheel_radius
        self.L = wheel_separation

    def compute(self, v, w):
        vl = (v - w * self.L / 2.0) / self.r
        vr = (v + w * self.L / 2.0) / self.r
        return vl, vr


class LowPassFilter:
    def __init__(self, alpha):
        self.alpha = alpha
        self.val = None

    def filter(self, new_val):
        if self.val is None:
            self.val = new_val
        else:
            self.val = (1 - self.alpha) * self.val + self.alpha * new_val
        return self.val


class AdmittanceController:
    """
    Implements 2nd-order Admittance Control (Mass-Spring-Damper).
    Equation: M * acc + D * vel = K * error + F_ext
    """

    def __init__(self, M, K, D, dt):
        self.M = np.array(M, dtype=np.float64)
        self.K = np.array(K, dtype=np.float64)
        self.D = np.array(D, dtype=np.float64)
        self.dt = dt
        # State: Virtual Velocity
        self.v_cmd = np.zeros(3)

    def step(self, pos_error, f_ext):
        """
        pos_error: target - current (Vector pointing to goal)
        f_ext: External force acting on the robot (World Frame)
        """
        # 1. Compute Driving Forces
        f_spring = self.K * pos_error
        f_damping = self.D * self.v_cmd
        f_total = f_spring + f_ext - f_damping

        # 2. Compute Acceleration
        acc = f_total / self.M

        # 3. Integrate Velocity
        self.v_cmd += acc * self.dt
        return self.v_cmd

    def reset(self):
        self.v_cmd = np.zeros(3)


def get_yaw_from_quat(quat):
    # w, x, y, z
    w, x, y, z = quat
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    return np.arctan2(siny_cosp, cosy_cosp)


def get_whole_body_jacobian(model, data, site_id):
    """
    Computes J_whole (6x9) for Non-holonomic Mobile Manipulator.
    Maps Body-Frame [v, w] -> World-Frame task velocities.
    """
    theta = get_yaw_from_quat(data.qpos[3:7])
    c, s = np.cos(theta), np.sin(theta)

    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, jacr, site_id)

    # Base Indices: 0-5. Arm Indices: Dynamic
    J_base_p = jacp[:, :6]
    J_base_r = jacr[:, :6]
    J_arm_p = jacp[:, arm_qvel_indices]
    J_arm_r = jacr[:, arm_qvel_indices]

    # Non-holonomic constraint mapping S: [v, w] -> [vx, vy, vz, wx, wy, wz]
    S_base = np.zeros((6, 2))
    S_base[0, 0] = c  # vx = v*cos(theta)
    S_base[1, 0] = s  # vy = v*sin(theta)
    S_base[5, 1] = 1.0  # wz = w

    J_eff = np.vstack([J_base_p @ S_base, J_base_r @ S_base])
    J_arm = np.vstack([J_arm_p, J_arm_r])

    return np.hstack([J_eff, J_arm])


def get_orientation_error(current_xmat, target_xmat):
    R_curr = current_xmat.reshape(3, 3)
    R_targ = target_xmat.reshape(3, 3)
    R_err = R_targ @ R_curr.T

    tr = np.trace(R_err)
    cos_theta = np.clip((tr - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos_theta)

    if abs(theta) < 1e-4:
        return np.zeros(3)

    sin_theta = np.sin(theta)
    axis = (1.0 / (2.0 * sin_theta)) * np.array(
        [
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1],
        ]
    )
    return axis * theta


def solve_simple_ik(J, target_vel, q_null=None, weights=None):
    """
    Weighted Damped Least Squares IK with Null Space Projection.
    Weights (W) is a diagonal matrix. Larger weight = harder to move.
    Formula: qdot = W_inv * J.T * inv(J * W_inv * J.T + damp^2*I) * v_task
    """
    damp = 0.05
    n_dof = J.shape[1]

    if weights is None:
        weights = np.ones(n_dof)

    # W_inv is often called the "compliance" of the joints
    W_inv = np.diag(1.0 / weights)

    # M = J * W_inv * J.T + damp^2 * I
    M = J @ W_inv @ J.T + (damp**2) * np.eye(6)

    try:
        # J_weighted_inv = W_inv @ J.T @ inv(M)
        J_inv = W_inv @ J.T @ np.linalg.inv(M)
        q_primary = J_inv @ target_vel
    except np.linalg.LinAlgError:
        q_primary, _, _, _ = np.linalg.lstsq(J, target_vel, rcond=1e-2)
        J_inv = np.linalg.pinv(J, rcond=1e-2)

    if np.any(np.isnan(q_primary)):
        q_primary = np.zeros(n_dof)

    if q_null is None:
        return q_primary

    # Null Space Projection: P = I - J_inv @ J
    identity = np.eye(n_dof)
    P = identity - J_inv @ J
    return q_primary + P @ q_null


# --- 4. Initialization ---

wheel_controller = DiffDriveController(wheel_radius=0.055, wheel_separation=0.336)
site_name = "end_effector"
site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
site_body_id = model.site_bodyid[site_id]  # Body ID for Force Sensing

# Admittance Parameters
# Increased Mass and Damping to smooth out high-frequency vibrations
M_adm = [10.0, 10.0, 10.0]  # Virtual Mass (Higher = Heavier/Smoother)
K_adm = [400.0, 400.0, 200.0]  # Stiffness (Slightly reduced)
D_adm = [150.0, 150.0, 100.0]  # Damping (Increased)

admittance_ctrl = AdmittanceController(M_adm, K_adm, D_adm, model.opt.timestep)
# Reduce smoothing lag (Less phase lag = less oscillation)
vel_filter = LowPassFilter(alpha=0.5)

home_arm_qpos = [0, -0.785, 0, -2.356, 0, 1.571, 0.785]

for i in range(7):
    data.qpos[arm_qpos_indices[i]] = home_arm_qpos[i]

mujoco.mj_step(model, data)

arm_command_q = np.array(home_arm_qpos, dtype=np.float64)

# --- 5. Main Loop ---
print("开始装配伴随控制 (Assembly Chase)...")

# Reset Environment for Demo
# Robot Start Pose: Perpendicular to table, facing the hole directly
data.qpos[0] = -1.5  # Match Hole Start X
data.qpos[1] = -1.0  # Back from table (Give room to turn!)

# Orientation: Face +Y (Yaw = 90 deg = 1.57 rad)
# Quat from Yaw: [cos(y/2), 0, 0, sin(y/2)]
init_yaw = 1.57
data.qpos[3:7] = [np.cos(init_yaw / 2), 0, 0, np.sin(init_yaw / 2)]

# Conveyor Settings
conveyor_speed = 0.2
hole_start_x = -1.5
hole_y = 0.85
hole_z = 0.85

# Current Hole State
hole_pos = np.array([hole_start_x, hole_y, hole_z])

# Sync initial state
mujoco.mj_step(model, data)

# Capture Goal Orientation (from initial state)
# We want to maintain this orientation relative to world
target_ee_orient_mat = data.site_xmat[site_id].copy().reshape(3, 3)

with mujoco.viewer.launch_passive(model, data) as viewer:
    # Timing Variables
    start_time = time.time()
    last_render_time = 0

    # Mocap ID (Fixed: Restore missing definition)
    mocap_id = model.body_mocapid[
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_hole")
    ]

    while viewer.is_running():
        # 1. Catch up to Real-Time
        # This loop ensures that simulation time (data.time) matches wall-clock time
        real_time_now = time.time() - start_time
        max_steps_per_frame = 100  # Safeguard: Don't get stuck if lag is severe
        steps = 0

        while data.time < real_time_now and steps < max_steps_per_frame:
            step_start = time.time()
            steps += 1

            # 1. Update Conveyor / Hole
            hole_pos[0] = hole_start_x + conveyor_speed * data.time

            # Reset logic (Cyclic Demo)
            if hole_pos[0] > 2.0:
                # To reset correctly: shift start_time by current data.time
                # This keeps real_time_now and data.time synchronized after reset
                start_time = time.time()
                data.time = 0
                hole_pos[0] = hole_start_x
                # Reset robot
                data.qpos[0] = -1.5
                data.qpos[1] = -1.0
                data.qpos[3:7] = [np.cos(init_yaw / 2), 0, 0, np.sin(init_yaw / 2)]
                for i in range(7):
                    data.qpos[arm_qpos_indices[i]] = home_arm_qpos[i]
                data.qvel[:] = 0
                admittance_ctrl.reset()
                vel_filter.val = None
                break

            # Update Visual Mocap
            data.mocap_pos[mocap_id] = hole_pos

            # --- WHOLE BODY IK CONTROL STRATEGY ---
            current_yaw = get_yaw_from_quat(data.qpos[3:7])
            current_ee_pos = data.site_xpos[site_id]

            pos_error = hole_pos - current_ee_pos
            f_ext_force = np.where(
                np.abs(data.cfrc_ext[site_body_id][3:6]) < 1.0,
                0.0,
                data.cfrc_ext[site_body_id][3:6],
            )

            v_compliant = admittance_ctrl.step(pos_error, f_ext_force)
            v_ff = np.array([conveyor_speed, 0.0, 0.0])
            target_v_ee = v_ff + v_compliant

            ori_error = get_orientation_error(
                data.site_xmat[site_id], target_ee_orient_mat
            )
            K_ori = 6.0
            target_w_ee = K_ori * ori_error
            target_vel_6d = np.concatenate([target_v_ee, target_w_ee])

            # Desire to return to home posture
            # qdot_null = Kp * (q_home - q_curr)
            q_null = np.zeros(9)
            K_posture = 5.0  # Increased for better centering

            for i in range(7):
                q_err = home_arm_qpos[i] - data.qpos[arm_qpos_indices[i]]
                q_null[2 + i] = K_posture * q_err

            # --- JOINT WEIGHTING ---
            # Penalize base motion so it only moves when the arm can't reach
            # [Base_v, Base_w, Arm_1..7]
            weights = np.array([10.0, 5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])

            J_wb = get_whole_body_jacobian(model, data, site_id)

            # Solve with Weights and Null Space
            qdot_raw = solve_simple_ik(
                J_wb, target_vel_6d, q_null=q_null, weights=weights
            )
            qdot_solution = vel_filter.filter(qdot_raw)

            # Extract Commands
            wl, wr = wheel_controller.compute(
                np.clip(qdot_solution[0], -0.6, 0.6),
                np.clip(qdot_solution[1], -1.5, 1.5),
            )
            data.ctrl[0], data.ctrl[1] = wl, wr

            # Gravity Comp + Arm Velocity
            for i in arm_qvel_indices:
                data.qfrc_applied[i] = data.qfrc_bias[i]
            for i in range(7):
                data.ctrl[2 + i] = np.clip(qdot_solution[2 + i], -2.0, 2.0)

            data.ctrl[9], data.ctrl[10] = 0.04, 0.04

            mujoco.mj_step(model, data)

            # Diagnostics (Throttle to 10Hz console print)
            if int(data.time * 10) != int((data.time - model.opt.timestep) * 10):
                q_max = np.max(np.abs(qdot_solution))
                print(
                    f"\rT={data.time:.1f} | Err: {np.linalg.norm(pos_error):.3f} | V_Req: {np.linalg.norm(target_vel_6d):.2f} | Q_Max: {q_max:.2f}",
                    end="",
                )

        # 2. Sync Viewer at 60Hz
        if (time.time() - last_render_time) > (1.0 / 60.0):
            viewer.sync()
            last_render_time = time.time()
