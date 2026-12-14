"""Run the baseline and write results to outputs/.

    python scripts/run_baseline.py

Writes predictions.csv, metrics.csv, differences.csv, per_surgeon_louo.csv and
baseline_tables.md (the tables pasted into results/baseline.md).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jigsaws import evaluate as ev  # noqa: E402
from jigsaws.data import OUTPUT_DIR, TASKS, load_meta, trial_counts  # noqa: E402
from jigsaws.features import feature_table  # noqa: E402

SCHEMES = ("LOUO", "LOSO")
TARGET_COLUMN = {"grs": "grs_total", "level": "level"}
METRIC_LABEL = {"spearman": "Spearman rho", "mae": "MAE",
                "balanced_accuracy": "Balanced accuracy", "macro_f1": "Macro-F1"}


def fmt(value, lo, hi, sign=False):
    if np.isnan(value):
        return "n/a"
    s = "+" if sign else ""
    return f"{value:{s}.2f} [{lo:{s}.2f}, {hi:{s}.2f}]"


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    meta = load_meta()
    features = feature_table(meta)
    trial_counts(meta).to_csv(OUTPUT_DIR / "trial_counts.csv")
    pd.concat([meta, features], axis=1).to_csv(OUTPUT_DIR / "features.csv", index=False)

    predictions, metrics, differences = [], [], []
    for task in TASKS:
        m = meta[meta["task"] == task]
        X = features.loc[m.index].to_numpy()
        surgeons, trials = m["surgeon"].to_numpy(), m["trial_number"].to_numpy()
        resamples = ev.surgeon_resamples(surgeons)

        for target, column in TARGET_COLUMN.items():
            y = m[column].to_numpy(dtype=float if target == "grs" else object)
            point, boot = {}, {}
            for model, (estimator, grid) in ev.models(target).items():
                for scheme in SCHEMES:
                    pred = ev.nested_predict(estimator, grid, X, y, surgeons, trials,
                                             scheme, ev.TUNING_SCORE[target])
                    predictions.append(pd.DataFrame({
                        "task": task, "target": target, "model": model, "scheme": scheme,
                        "trial": m["trial"], "surgeon": surgeons, "y_true": y, "y_pred": pred,
                    }))
                    for name, metric in ev.METRICS[target].items():
                        key = (model, scheme, name)
                        point[key] = metric(y, pred)
                        boot[key] = ev.bootstrap_values(metric, y, pred, resamples)
                        lo, hi = ev.interval(boot[key])
                        metrics.append(dict(task=task, target=target, model=model, scheme=scheme,
                                            metric=name, value=point[key], ci_low=lo, ci_high=hi))
                    print(f"done: {task} {target} {model} {scheme}", flush=True)

            # Paired differences on the same surgeon resamples.
            baseline, *fitted = ev.models(target)
            for name in ev.METRICS[target]:
                pairs = [(f, "LOSO - LOUO", (f, "LOSO", name), (f, "LOUO", name)) for f in fitted]
                pairs += [(f, f"model - baseline ({s})", (f, s, name), (baseline, s, name))
                          for f in fitted for s in SCHEMES]
                for model, comparison, a, b in pairs:
                    lo, hi = ev.interval(boot[a] - boot[b])
                    differences.append(dict(task=task, target=target, model=model,
                                            comparison=comparison, metric=name,
                                            value=point[a] - point[b], ci_low=lo, ci_high=hi))

    predictions = pd.concat(predictions, ignore_index=True)
    metrics, differences = pd.DataFrame(metrics), pd.DataFrame(differences)
    predictions.to_csv(OUTPUT_DIR / "predictions.csv", index=False)
    metrics.to_csv(OUTPUT_DIR / "metrics.csv", index=False)
    differences.to_csv(OUTPUT_DIR / "differences.csv", index=False)
    per_surgeon = per_surgeon_louo(predictions, meta)
    per_surgeon.to_csv(OUTPUT_DIR / "per_surgeon_louo.csv", index=False)
    text = tables(metrics, differences, per_surgeon)
    (OUTPUT_DIR / "baseline_tables.md").write_text(text)
    print(text)


def per_surgeon_louo(predictions, meta):
    p = predictions[(predictions["task"] == "Suturing") & (predictions["scheme"] == "LOUO")]
    m = meta[meta["task"] == "Suturing"].groupby("surgeon")
    out = pd.DataFrame({"Level": m["level"].first(), "Trials": m.size(),
                        "Mean GRS": m["grs_total"].mean()})
    for model in ev.models("grs"):
        q = p[(p["target"] == "grs") & (p["model"] == model)]
        err = (q["y_pred"].astype(float) - q["y_true"].astype(float)).groupby(q["surgeon"])
        out[f"{model}: MAE"] = err.apply(lambda e: e.abs().mean())
        out[f"{model}: bias"] = err.mean()
    q = p[(p["target"] == "level") & (p["model"] == "Logistic regression")]
    out["Level accuracy (LR)"] = (q["y_pred"] == q["y_true"]).groupby(q["surgeon"]).mean()
    return out.reset_index(names="Surgeon")


def md(df):
    rows = [list(df.columns), ["---"] * df.shape[1]]
    rows += [[f"{v:.2f}" if isinstance(v, float) else str(v) for v in r]
             for r in df.itertuples(index=False)]
    return "\n".join("| " + " | ".join(r) + " |" for r in rows) + "\n"


def tables(metrics, differences, per_surgeon):
    parts = []
    for target, names in ev.METRICS.items():
        for title, df, key, sign in (
            ("Metrics", metrics, "scheme", False),
            ("Paired differences", differences, "comparison", True),
        ):
            rows = []
            for group, g in df[df["target"] == target].groupby(["task", "model", key], sort=False):
                g = g.set_index("metric")
                rows.append([*group, *(fmt(*g.loc[n, ["value", "ci_low", "ci_high"]], sign)
                                       for n in names)])
            cols = ["Task", "Model", key.capitalize(), *(METRIC_LABEL[n] for n in names)]
            parts.append(f"### {title}: {target}\n\n{md(pd.DataFrame(rows, columns=cols))}")
    parts.append(f"### Suturing, LOUO errors per surgeon\n\n{md(per_surgeon)}")
    return "\n".join(parts)


if __name__ == "__main__":
    main()
