"""Load JIGSAWS metadata and kinematics.

Only trials that are listed in a task's meta file AND have a non-empty
kinematics file are used. (The raw folders also contain recordings without
ratings, e.g. Suturing_H002, and an empty file, Knot_Tying_H002.)
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

TASKS = ("Suturing", "Knot_Tying", "Needle_Passing")
GRS_ITEMS = (
    "respect_for_tissue",
    "suture_needle_handling",
    "time_and_motion",
    "flow_of_operation",
    "overall_performance",
    "quality_of_final_product",
)
N_KINEMATIC_COLUMNS = 76


def kinematics_path(task, trial, data_dir=DATA_DIR):
    return Path(data_dir) / task / "kinematics" / "AllGestures" / f"{trial}.txt"


def load_meta(data_dir=DATA_DIR, tasks=TASKS):
    """One row per usable trial, for all tasks."""
    frames = []
    for task in tasks:
        path = Path(data_dir) / task / f"meta_file_{task}.txt"
        df = pd.read_csv(
            path, sep=r"\s+", header=None,
            names=["trial", "level", "grs_total", *GRS_ITEMS],
        )
        df.insert(0, "task", task)
        frames.append(df)
    meta = pd.concat(frames, ignore_index=True)

    # Trial names look like <Task>_<surgeon letter><3-digit trial number>.
    code = meta["trial"].str.extract(r"_([A-Z])(\d{3})$")
    if code.isna().any().any():
        raise ValueError("unexpected trial name in a meta file")
    meta.insert(2, "surgeon", code[0])
    meta.insert(3, "trial_number", code[1].astype(int))

    if not (meta[list(GRS_ITEMS)].sum(axis=1) == meta["grs_total"]).all():
        raise ValueError("GRS items do not add up to the GRS total")
    if meta["trial"].duplicated().any():
        raise ValueError("duplicate trial in a meta file")

    usable = [
        p.is_file() and p.stat().st_size > 0
        for p in (kinematics_path(t, n, data_dir) for t, n in zip(meta["task"], meta["trial"]))
    ]
    return meta[usable].reset_index(drop=True)


def load_kinematics(task, trial, data_dir=DATA_DIR):
    """Return an (n_frames, 76) float array sampled at 30 Hz."""
    x = np.loadtxt(kinematics_path(task, trial, data_dir), ndmin=2)
    if x.shape[1] != N_KINEMATIC_COLUMNS:
        raise ValueError(f"{trial}: expected {N_KINEMATIC_COLUMNS} columns, got {x.shape[1]}")
    return x


def trial_counts(meta):
    """Surgeon x task table of the number of usable trials."""
    counts = pd.crosstab(meta["surgeon"], meta["task"]).reindex(columns=list(TASKS), fill_value=0)
    counts.insert(0, "level", meta.groupby("surgeon")["level"].first())
    counts["total"] = counts[list(TASKS)].sum(axis=1)
    return counts


if __name__ == "__main__":
    table = trial_counts(load_meta())
    OUTPUT_DIR.mkdir(exist_ok=True)
    table.to_csv(OUTPUT_DIR / "trial_counts.csv")
    print(table)
    print(table[[*TASKS, "total"]].sum().to_string())
