"""Print the Knot Tying duration ablation as Markdown."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jigsaws import evaluate as ev  # noqa: E402
from jigsaws.data import load_meta  # noqa: E402
from jigsaws.features import feature_table  # noqa: E402

TASK = "Knot_Tying"


def main():
    meta = load_meta(tasks=(TASK,))
    features = feature_table(meta)
    surgeons = meta["surgeon"].to_numpy()
    trials = meta["trial_number"].to_numpy()
    resamples = ev.surgeon_resamples(surgeons)
    estimator, grid = ev.models("grs")["Ridge"]
    targets = {
        "Full GRS": meta["grs_total"],
        "GRS without Time and motion": meta["grs_total"] - meta["time_and_motion"],
    }

    print("| Target | Duration MAE | Duration + kinematics MAE | Δ MAE [95% interval] |")
    print("| --- | ---: | ---: | ---: |")
    surgeon_rows = []
    for label, target in targets.items():
        y = target.to_numpy(dtype=float)
        predictions = [
            ev.nested_predict(
                estimator, grid, x.to_numpy(), y, surgeons, trials, "LOUO",
                ev.TUNING_SCORE["grs"],
            )
            for x in (features[["duration"]], features)
        ]
        duration, full = predictions
        errors = [ev.bootstrap_values(ev.mae, y, p, resamples) for p in predictions]
        lo, hi = ev.interval(errors[1] - errors[0])
        duration_mae, full_mae = (ev.mae(y, p) for p in predictions)
        print(f"| {label} | {duration_mae:.3f} | {full_mae:.3f} | "
              f"{full_mae - duration_mae:+.3f} [{lo:+.2f}, {hi:+.2f}] |")
        for surgeon in np.unique(surgeons):
            held_out = surgeons == surgeon
            delta = ev.mae(y[held_out], full[held_out]) - ev.mae(y[held_out], duration[held_out])
            surgeon_rows.append((label, surgeon, held_out.sum(), delta))

    print("\n| Target | Surgeon | Trials | Δ MAE |")
    print("| --- | --- | ---: | ---: |")
    for label, surgeon, count, delta in surgeon_rows:
        print(f"| {label} | {surgeon} | {count} | {delta:+.2f} |")


if __name__ == "__main__":
    main()
