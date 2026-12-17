"""Compare Knot Tying GRS models under LOUO and print Markdown tables."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jigsaws import evaluate as ev  # noqa: E402
from jigsaws.data import load_kinematics, load_meta  # noqa: E402
from jigsaws.features import TOOLS, feature_table, remove_jumps, trim_frozen  # noqa: E402

TASK = "Knot_Tying"
N_TIMEPOINTS = 256
N_KERNELS = 1008


def minirocket_inputs(meta):
    """Resample each cleaned robot-side trial on a fixed relative-time grid."""
    series = []
    timepoints = np.linspace(0, 1, N_TIMEPOINTS)
    for trial in meta["trial"]:
        x = trim_frozen(load_kinematics(TASK, trial))
        channels = []
        for tool in TOOLS.values():
            position = remove_jumps(x[:, tool["pos"]], x[:, tool["vel"]])
            channels.append(np.column_stack((position, x[:, tool["grip"]])))
        relative_time = np.linspace(0, 1, len(x))
        series.append([
            np.interp(timepoints, relative_time, channel)
            for channel in np.column_stack(channels).T
        ])
    return np.asarray(series, dtype=np.float32)


def minirocket_model():
    from aeon.transformations.collection.convolution_based import MiniRocket
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(
        MiniRocket(n_kernels=N_KERNELS, random_state=ev.SEED, n_jobs=1),
        StandardScaler(),
        Ridge(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minirocket", action="store_true", help="compare duration with MiniRocket")
    args = parser.parse_args()
    meta = load_meta(tasks=(TASK,))
    features = feature_table(meta)
    surgeons = meta["surgeon"].to_numpy()
    trials = meta["trial_number"].to_numpy()
    resamples = ev.surgeon_resamples(surgeons)
    estimator, grid = ev.models("grs")["Ridge"]
    if args.minirocket:
        model_label = "MiniRocket + Ridge"
        comparison = minirocket_model()
        comparison_input = minirocket_inputs(meta)
    else:
        model_label = "Duration + kinematics"
        comparison = estimator
        comparison_input = features.to_numpy()
    models = [(estimator, features[["duration"]].to_numpy()), (comparison, comparison_input)]
    targets = {
        "Full GRS": meta["grs_total"],
        "GRS without Time and motion": meta["grs_total"] - meta["time_and_motion"],
    }

    print(f"| Target | Duration MAE | {model_label} MAE | Δ MAE [95% interval] |")
    print("| --- | ---: | ---: | ---: |")
    surgeon_rows = []
    for label, target in targets.items():
        y = target.to_numpy(dtype=float)
        predictions = [
            ev.nested_predict(
                model, grid, x, y, surgeons, trials, "LOUO",
                ev.TUNING_SCORE["grs"],
            )
            for model, x in models
        ]
        duration, alternative = predictions
        errors = [ev.bootstrap_values(ev.mae, y, p, resamples) for p in predictions]
        lo, hi = ev.interval(errors[1] - errors[0])
        duration_mae, alternative_mae = (ev.mae(y, p) for p in predictions)
        print(f"| {label} | {duration_mae:.3f} | {alternative_mae:.3f} | "
              f"{alternative_mae - duration_mae:+.3f} [{lo:+.2f}, {hi:+.2f}] |")
        for surgeon in np.unique(surgeons):
            held_out = surgeons == surgeon
            delta = ev.mae(y[held_out], alternative[held_out]) - ev.mae(y[held_out], duration[held_out])
            surgeon_rows.append((label, surgeon, held_out.sum(), delta))

    print("\n| Target | Surgeon | Trials | Δ MAE |")
    print("| --- | --- | ---: | ---: |")
    for label, surgeon, count, delta in surgeon_rows:
        print(f"| {label} | {surgeon} | {count} | {delta:+.2f} |")


if __name__ == "__main__":
    main()
