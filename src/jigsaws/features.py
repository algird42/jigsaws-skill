"""Hand-crafted per-trial features from the slave-side kinematics.

Column layout of the kinematics files (1-based, from data/<Task>/readme.txt;
identical for the three tasks):

     1-19  master left      39-57  slave left
    20-38  master right     58-76  slave right

Each 19-column block is: tooltip xyz (3), rotation matrix (9), translational
velocity (3), rotational velocity (3), gripper angle (1). So, 1-based, the
slave-left position is 39-41 and its gripper angle 57; the slave-right
position is 58-60 and its gripper angle 76. Positions are in metres, sampled
at 30 Hz.

Every feature is computed from a single trial with constants fixed in advance,
so feature extraction cannot leak information between trials.
"""
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from .data import load_kinematics

FS = 30.0  # Hz
TOOLS = {  # 0-based columns
    "left": {"pos": slice(38, 41), "vel": slice(50, 53), "grip": 56},
    "right": {"pos": slice(57, 60), "vel": slice(69, 72), "grip": 75},
}

# Fixed a priori, not tuned on the labels.
IDLE_SPEED = 0.005     # m/s; below this a tool counts as idle
SG_WINDOW, SG_ORDER = 15, 4  # 0.5 s Savitzky-Golay window
JUMP_SPEED = 0.15      # m/s; see remove_jumps
JUMP_RATIO = 2.0


def trim_frozen(x):
    """Drop leading/trailing frames in which neither tool moves at all.

    Some recordings are padded with exactly repeated positions (up to 40% of
    the file), which would inflate duration and idle fraction.
    """
    pos = np.hstack([x[:, t["pos"]] for t in TOOLS.values()])
    moving = np.flatnonzero((np.diff(pos, axis=0) != 0).any(axis=1))
    if moving.size == 0:
        raise ValueError("no tool motion in trial")
    return x[moving[0]: moving[-1] + 2]


def remove_jumps(pos, vel):
    """Remove position discontinuities that the recorded velocity does not show.

    A step is dropped when it implies a speed above JUMP_SPEED and more than
    JUMP_RATIO times the velocity recorded by the robot on either side.
    """
    step = np.diff(pos, axis=0)
    step_speed = np.linalg.norm(step, axis=1) * FS
    recorded = np.linalg.norm(vel, axis=1)
    recorded = np.maximum(recorded[:-1], recorded[1:])
    step[(step_speed > JUMP_SPEED) & (step_speed > JUMP_RATIO * recorded)] = 0.0
    return np.vstack([pos[:1], pos[0] + np.cumsum(step, axis=0)])


def log_dimensionless_jerk(speed, jerk):
    """-ln(T^3 / v_peak^2 * integral |jerk|^2 dt); higher means smoother."""
    duration = len(speed) / FS
    return -np.log(duration**3 / speed.max() ** 2 * np.sum(jerk**2) / FS)


def extract_features(x):
    """Features of one trial from its (n_frames, 76) kinematics array."""
    x = trim_frozen(np.asarray(x, dtype=float))
    feats = {"duration": len(x) / FS}
    speeds = {}
    for name, cols in TOOLS.items():
        pos = remove_jumps(x[:, cols["pos"]], x[:, cols["vel"]])
        smooth = dict(window_length=SG_WINDOW, polyorder=SG_ORDER, delta=1 / FS, axis=0)
        speed = np.linalg.norm(savgol_filter(pos, deriv=1, **smooth), axis=1)
        jerk = np.linalg.norm(savgol_filter(pos, deriv=3, **smooth), axis=1)
        speeds[name] = speed
        grip = x[:, cols["grip"]]

        feats[f"{name}_path_length"] = speed.sum() / FS
        feats[f"{name}_speed_mean"] = speed.mean()
        feats[f"{name}_speed_std"] = speed.std()
        feats[f"{name}_smoothness_ldlj"] = log_dimensionless_jerk(speed, jerk)
        feats[f"{name}_idle_fraction"] = np.mean(speed < IDLE_SPEED)
        feats[f"{name}_grip_mean"] = grip.mean()
        feats[f"{name}_grip_std"] = grip.std()
        feats[f"{name}_grip_speed_mean"] = np.abs(np.diff(grip)).mean() * FS

    left, right = speeds["left"], speeds["right"]
    feats["bimanual_speed_corr"] = np.corrcoef(left, right)[0, 1]
    feats["bimanual_idle_fraction"] = np.mean((left < IDLE_SPEED) & (right < IDLE_SPEED))
    return feats


def feature_table(meta):
    """Feature matrix with one row per row of `meta`, in the same order."""
    rows = [extract_features(load_kinematics(r.task, r.trial)) for r in meta.itertuples()]
    table = pd.DataFrame(rows, index=meta.index)
    if not np.isfinite(table.to_numpy()).all():
        raise ValueError("non-finite feature value")
    return table
