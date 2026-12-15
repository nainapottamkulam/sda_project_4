from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.io
from scipy import stats

MAIN_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = MAIN_DIR / "outputs"

def load_eeg_dataset(
    data_dir=None,
    resting_indices=(1, 7, 9, 10),
    active_indices=(0, 2, 3, 6, 8),
    eyes_closed_indices=(1, 7, 9, 10),
    eyes_open_indices=(0, 2, 6, 8),
    cognitive_challenge_indices=(3,),
):
    base_path = Path(data_dir) if data_dir is not None else MAIN_DIR / "data" / "EEG"

    files = {
        "FADHD.mat": {"adhd": 1, "gender": 1},
        "MADHD.mat": {"adhd": 1, "gender": 0},
        "FC.mat": {"adhd": 0, "gender": 1},
        "MC.mat": {"adhd": 0, "gender": 0},
    }

    rows = []
    participant_id = 0

    for filename, meta in files.items():
        mat = scipy.io.loadmat(base_path / filename, squeeze_me=True)
        var_name = [k for k in mat.keys() if not k.startswith("__")][0]
        participants = mat[var_name]

        for subj_tasks in participants:
            task_vals = np.array([float(np.mean(cell)) for cell in subj_tasks], dtype=float)

            rows.append({
                "participant_id": participant_id,
                "adhd": meta["adhd"],
                "gender": meta["gender"],
                "overall_mean": float(np.mean(task_vals)),
                "resting_mean": float(np.mean(task_vals[list(resting_indices)])),
                "active_mean": float(np.mean(task_vals[list(active_indices)])),
                "eyes_closed_mean": float(np.mean(task_vals[list(eyes_closed_indices)])),
                "eyes_open_mean": float(np.mean(task_vals[list(eyes_open_indices)])),
                "cognitive_challenge_mean": float(np.mean(task_vals[list(cognitive_challenge_indices)])),
            })
            participant_id += 1

    return pd.DataFrame(rows)


def run_two_sample_ks_tests(dataset, alpha=0.05):
    """
    Runs two-sample Kolmogorov-Smirnov tests (H0: both samples come from the same continuous distribution).
    """
    comparisons = [
        (
            "ADHD vs Control (Overall Mean)",
            "ADHD",
            dataset.loc[dataset["adhd"] == 1, "overall_mean"].to_numpy(),
            "Control",
            dataset.loc[dataset["adhd"] == 0, "overall_mean"].to_numpy(),
        ),
        (
            "Female vs Male (Overall Mean)",
            "Female",
            dataset.loc[dataset["gender"] == 1, "overall_mean"].to_numpy(),
            "Male",
            dataset.loc[dataset["gender"] == 0, "overall_mean"].to_numpy(),
        ),
        (
            "Female ADHD vs Female Control (Overall Mean)",
            "Female ADHD",
            dataset.loc[(dataset["adhd"] == 1) & (dataset["gender"] == 1), "overall_mean"].to_numpy(),
            "Female Control",
            dataset.loc[(dataset["adhd"] == 0) & (dataset["gender"] == 1), "overall_mean"].to_numpy(),
        ),
        (
            "Male ADHD vs Male Control (Overall Mean)",
            "Male ADHD",
            dataset.loc[(dataset["adhd"] == 1) & (dataset["gender"] == 0), "overall_mean"].to_numpy(),
            "Male Control",
            dataset.loc[(dataset["adhd"] == 0) & (dataset["gender"] == 0), "overall_mean"].to_numpy(),
        ),
        (
            "Active vs Resting State",
            "Active",
            dataset["active_mean"].to_numpy(),
            "Resting",
            dataset["resting_mean"].to_numpy(),
        ),
        (
            "Eyes Open vs Eyes Closed",
            "Eyes Open",
            dataset["eyes_open_mean"].to_numpy(),
            "Eyes Closed",
            dataset["eyes_closed_mean"].to_numpy(),
        ),
        (
            "Cognitive Challenge vs Eyes Closed",
            "Cognitive Challenge",
            dataset["cognitive_challenge_mean"].to_numpy(),
            "Eyes Closed",
            dataset["eyes_closed_mean"].to_numpy(),
        ),
        (
            "Cognitive Challenge vs Eyes Open",
            "Cognitive Challenge",
            dataset["cognitive_challenge_mean"].to_numpy(),
            "Eyes Open",
            dataset["eyes_open_mean"].to_numpy(),
        ),
    ]

    results = []
    for title, label_a, sample_a, label_b, sample_b in comparisons:
        sample_a = sample_a[np.isfinite(sample_a)]
        sample_b = sample_b[np.isfinite(sample_b)]

        ks_res = stats.ks_2samp(sample_a, sample_b, alternative="two-sided")
        results.append({
            "Comparison": title,
            "Label_A": label_a,
            "n_A": len(sample_a),
            "Label_B": label_b,
            "n_B": len(sample_b),
            "KS_Statistic_D": ks_res.statistic,
            "p_value": ks_res.pvalue,
            "Reject_H0": ks_res.pvalue < alpha,
            "sample_a": sample_a,
            "sample_b": sample_b,
        })

    return pd.DataFrame(results)


def run_normality_ks_tests(dataset, alpha=0.05):
    """
    Runs one-sample K-S goodness-of-fit tests against a fitted Normal distribution.
    """
    groups = {
        "ADHD (Overall Mean)": dataset.loc[dataset["adhd"] == 1, "overall_mean"].to_numpy(),
        "Control (Overall Mean)": dataset.loc[dataset["adhd"] == 0, "overall_mean"].to_numpy(),
        "Females (Overall Mean)": dataset.loc[dataset["gender"] == 1, "overall_mean"].to_numpy(),
        "Males (Overall Mean)": dataset.loc[dataset["gender"] == 0, "overall_mean"].to_numpy(),
        "Eyes Closed Mean": dataset["eyes_closed_mean"].to_numpy(),
        "Eyes Open Mean": dataset["eyes_open_mean"].to_numpy(),
        "Cognitive Challenge Mean": dataset["cognitive_challenge_mean"].to_numpy(),
    }

    rows = []
    for name, vals in groups.items():
        vals = vals[np.isfinite(vals)]
        mu, sigma = np.mean(vals), np.std(vals, ddof=1)
        res = stats.kstest(vals, "norm", args=(mu, sigma))
        rows.append({
            "Series": name,
            "n": len(vals),
            "Mean": mu,
            "SD": sigma,
            "KS_Statistic_D": res.statistic,
            "p_value": res.pvalue,
            "Normal_at_0.05": res.pvalue >= alpha,
        })

    return pd.DataFrame(rows)


def plot_ecdf_comparisons(results_df, per_fig=4, output_dir=OUTPUT_DIR):
    """
    Splits ECDF comparison plots across multiple figures and saves PNGs inside `output_dir`.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    n_tests = len(results_df)
    num_figs = int(np.ceil(n_tests / per_fig))

    for f_idx in range(num_figs):
        start = f_idx * per_fig
        end = min(start + per_fig, n_tests)
        batch = results_df.iloc[start:end].reset_index(drop=True)
        k = len(batch)

        cols = 2 if k > 1 else 1
        rows = int(np.ceil(k / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(13, 5.2 * rows), squeeze=False)
        axes_flat = axes.ravel()

        for i, row in batch.iterrows():
            ax = axes_flat[i]
            a = np.sort(row["sample_a"])
            b = np.sort(row["sample_b"])

            ecdf_a = np.arange(1, len(a) + 1) / len(a)
            ecdf_b = np.arange(1, len(b) + 1) / len(b)

            ax.step(a, ecdf_a, where="post", label=f"{row['Label_A']} (n={len(a)})", linewidth=2)
            ax.step(b, ecdf_b, where="post", label=f"{row['Label_B']} (n={len(b)})", linewidth=2)

            sig_text = "Reject H0" if row["Reject_H0"] else "Fail to reject H0"
            ax.set_title(
                f"{row['Comparison']}\nD = {row['KS_Statistic_D']:.4f}, p = {row['p_value']:.4f} ({sig_text})",
                fontsize=10.5,
                pad=10,
            )
            ax.set_xlabel("EEG Mean Value", fontsize=9.5, labelpad=6)
            ax.set_ylabel("Empirical CDF", fontsize=9.5)
            ax.grid(True, linestyle=":", alpha=0.6)
            ax.legend(loc="lower right", fontsize=8.5)

        for extra_idx in range(k, len(axes_flat)):
            axes_flat[extra_idx].set_visible(False)

        fig.subplots_adjust(left=0.08, right=0.97, top=0.90, bottom=0.10, wspace=0.25, hspace=0.45)

        out_file = output_dir / f"ks_ecdf_plots_part{f_idx + 1}.png"
        fig.savefig(out_file, dpi=300)
        print(f"Saved plot: {out_file}")

    plt.show()


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dataset = load_eeg_dataset()

    ks_two_sample_df = run_two_sample_ks_tests(dataset)
    summary_cols = ["Comparison", "Label_A", "n_A", "Label_B", "n_B", "KS_Statistic_D", "p_value", "Reject_H0"]
    print("TWO-SAMPLE K-S TEST RESULTS")
    print(ks_two_sample_df[summary_cols].to_string(index=False))

    two_sample_csv = OUTPUT_DIR / "ks_two_sample_results.csv"
    ks_two_sample_df[summary_cols].to_csv(two_sample_csv, index=False)
    print(f"Saved table: {two_sample_csv}")

    ks_norm_df = run_normality_ks_tests(dataset)
    print("ONE-SAMPLE K-S NORMALITY TEST RESULTS")
    print(ks_norm_df.to_string(index=False))

    norm_csv = OUTPUT_DIR / "ks_normality_results.csv"
    ks_norm_df.to_csv(norm_csv, index=False)
    print(f"Saved table: {norm_csv}\n")

    plot_ecdf_comparisons(ks_two_sample_df, per_fig=4, output_dir=OUTPUT_DIR)