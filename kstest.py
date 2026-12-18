from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.io
from scipy import signal, stats

MAIN_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = MAIN_DIR / "ks-outputs"

METRICS = [
    "delta",
    "theta",
    "alpha",
    "beta",
    "theta_beta_ratio",
    "delta_beta_ratio",
    "alpha_beta_ratio",
    "theta_alpha_ratio",
]

BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
}

TASK_CH1_ELECTRODE = {
    0: "Cz",
    1: "Cz",
    2: "Cz",
    3: "Cz",
    4: "Cz",
    5: "Cz",
    6: "O1",
    7: "O1",
    8: "O1",
    9: "F3",
    10: "Fz",
}


def detect_artifacts(
    sig,
    fs=256,
    epoch_sec=4,
    ptp_threshold=150.0,
    min_clean_fraction=0.5,
    min_clean_epochs=2,
):
    epoch_len = int(fs * epoch_sec)
    n_epochs = len(sig) // epoch_len
    if n_epochs == 0:
        return [], False

    epochs = sig[: n_epochs * epoch_len].reshape(n_epochs, epoch_len)
    good_epochs = [
        ep
        for ep in epochs
        if np.all(np.isfinite(ep)) and 0 < np.ptp(ep) <= ptp_threshold
    ]
    clean_fraction = len(good_epochs) / n_epochs
    accepted = (clean_fraction >= min_clean_fraction) and (len(good_epochs) >= min_clean_epochs)
    return good_epochs, accepted


def get_clean_band_power(sig, fs=256, epoch_sec=4, ptp_threshold=150.0):
    nan_result = {m: np.nan for m in METRICS}
    good_epochs, accepted = detect_artifacts(
        sig,
        fs=fs,
        epoch_sec=epoch_sec,
        ptp_threshold=ptp_threshold,
    )
    if not accepted:
        return nan_result

    epoch_len = int(fs * epoch_sec)
    psds = []
    freqs = None
    for ep in good_epochs:
        f, p = signal.welch(ep, fs=fs, nperseg=epoch_len, detrend="linear")
        freqs = f
        psds.append(p)

    mean_psd = np.mean(psds, axis=0)
    df = freqs[1] - freqs[0]

    res = {}
    for band, (low, high) in BANDS.items():
        mask = (freqs >= low) & (freqs < high)
        res[band] = float(np.sum(mean_psd[mask]) * df)

    res["theta_beta_ratio"] = res["theta"] / res["beta"] if res["beta"] > 0 else np.nan
    res["delta_beta_ratio"] = res["delta"] / res["beta"] if res["beta"] > 0 else np.nan
    res["alpha_beta_ratio"] = res["alpha"] / res["beta"] if res["beta"] > 0 else np.nan
    res["theta_alpha_ratio"] = res["theta"] / res["alpha"] if res["alpha"] > 0 else np.nan
    return res


def nanmean_or_nan(values):
    arr = np.asarray(values, dtype=float)
    valid = arr[np.isfinite(arr)]
    return float(np.mean(valid)) if len(valid) > 0 else np.nan


def load_eeg_dataset(
    data_dir=None,
    fs=256,
    epoch_sec=4,
    ptp_threshold=150.0,
    resting_indices=(1, 7, 9, 10),
    active_indices=(0, 2, 3, 6, 8),
    eyes_closed_indices=(1, 7, 9, 10),
    eyes_open_indices=(0, 2, 6, 8),
    cognitive_challenge_indices=(3,),
):
    base_path = Path(data_dir) if data_dir is not None else MAIN_DIR / "data" / "EEG"

    files = {
        "FADHD.mat": {"adhd": 1, "gender": 1, "skip_indices": {6}},
        "MADHD.mat": {"adhd": 1, "gender": 0, "skip_indices": set()},
        "FC.mat": {"adhd": 0, "gender": 1, "skip_indices": set()},
        "MC.mat": {"adhd": 0, "gender": 0, "skip_indices": set()},
    }

    rows = []
    participant_id = 0

    for filename, meta in files.items():
        mat = scipy.io.loadmat(base_path / filename, squeeze_me=True)
        var_name = [k for k in mat.keys() if not k.startswith("__")][0]
        tasks_cell = mat[var_name]
        num_subjects = tasks_cell[0].shape[0]

        for subj_idx in range(num_subjects):
            if subj_idx in meta["skip_indices"]:
                continue

            f4_by_task = {m: [] for m in METRICS}
            cz_by_task = {}
            o1_by_task = {}
            f3_task9 = {}
            fz_task10 = {}

            for task_idx in range(len(tasks_cell)):
                eeg_sig = np.asarray(tasks_cell[task_idx][subj_idx], dtype=float)
                ch1_res = get_clean_band_power(
                    eeg_sig[:, 0], fs=fs, epoch_sec=epoch_sec, ptp_threshold=ptp_threshold
                )
                ch2_res = get_clean_band_power(
                    eeg_sig[:, 1], fs=fs, epoch_sec=epoch_sec, ptp_threshold=ptp_threshold
                )

                for m in METRICS:
                    f4_by_task[m].append(ch2_res[m])

                electrode = TASK_CH1_ELECTRODE[task_idx]
                if electrode == "Cz":
                    cz_by_task[task_idx] = ch1_res
                elif electrode == "O1":
                    o1_by_task[task_idx] = ch1_res
                elif electrode == "F3":
                    f3_task9 = ch1_res
                elif electrode == "Fz":
                    fz_task10 = ch1_res

            row = {
                "participant_id": participant_id,
                "source_file": filename,
                "subject_index_in_file": subj_idx,
                "adhd": meta["adhd"],
                "gender": meta["gender"],
            }

            for m in METRICS:
                f4_arr = np.array(f4_by_task[m], dtype=float)

                row[f"F4_overall_{m}"] = nanmean_or_nan(f4_arr)
                row[f"F4_resting_{m}"] = nanmean_or_nan(f4_arr[list(resting_indices)])
                row[f"F4_active_{m}"] = nanmean_or_nan(f4_arr[list(active_indices)])
                row[f"F4_eyes_closed_{m}"] = nanmean_or_nan(f4_arr[list(eyes_closed_indices)])
                row[f"F4_eyes_open_{m}"] = nanmean_or_nan(f4_arr[list(eyes_open_indices)])
                row[f"F4_cognitive_{m}"] = nanmean_or_nan(f4_arr[list(cognitive_challenge_indices)])

                row[f"Cz_eyes_closed_{m}"] = float(cz_by_task[1][m])
                row[f"Cz_eyes_open_{m}"] = nanmean_or_nan([cz_by_task[0][m], cz_by_task[2][m]])
                row[f"Cz_cognitive_{m}"] = float(cz_by_task[3][m])

                row[f"O1_eyes_closed_{m}"] = float(o1_by_task[7][m])
                row[f"O1_eyes_open_{m}"] = nanmean_or_nan([o1_by_task[6][m], o1_by_task[8][m]])

                row[f"F3_eyes_closed_{m}"] = float(f3_task9[m])
                row[f"Fz_eyes_closed_{m}"] = float(fz_task10[m])

            rows.append(row)
            participant_id += 1

    return pd.DataFrame(rows)


def run_ks_gender_tests(dataset, metrics=METRICS, alpha=0.05):
    results = []

    for m in metrics:
        gender_comparisons = [
            (
                f"F4 Overall ({m}): Female vs Male",
                "Female",
                dataset.loc[dataset["gender"] == 1, f"F4_overall_{m}"].to_numpy(),
                "Male",
                dataset.loc[dataset["gender"] == 0, f"F4_overall_{m}"].to_numpy(),
            ),
            (
                f"F4 Overall ({m}): Female Control vs Male Control",
                "Female Control",
                dataset.loc[(dataset["adhd"] == 0) & (dataset["gender"] == 1), f"F4_overall_{m}"].to_numpy(),
                "Male Control",
                dataset.loc[(dataset["adhd"] == 0) & (dataset["gender"] == 0), f"F4_overall_{m}"].to_numpy(),
            ),
            (
                f"F4 Overall ({m}): Female ADHD vs Male ADHD",
                "Female ADHD",
                dataset.loc[(dataset["adhd"] == 1) & (dataset["gender"] == 1), f"F4_overall_{m}"].to_numpy(),
                "Male ADHD",
                dataset.loc[(dataset["adhd"] == 1) & (dataset["gender"] == 0), f"F4_overall_{m}"].to_numpy(),
            ),
        ]

        for title, label_a, sample_a, label_b, sample_b in gender_comparisons:
            sample_a = sample_a[np.isfinite(sample_a)]
            sample_b = sample_b[np.isfinite(sample_b)]
            res = stats.ks_2samp(sample_a, sample_b, alternative="two-sided")
            results.append({
                "Metric": m,
                "Test": "KS_2samp",
                "Comparison": title,
                "Label_A": label_a,
                "n_A": len(sample_a),
                "Label_B": label_b,
                "n_B": len(sample_b),
                "Statistic": res.statistic,
                "p_value": res.pvalue,
                "Reject_H0": res.pvalue < alpha,
                "sample_a": sample_a,
                "sample_b": sample_b,
            })

    return pd.DataFrame(results)


def plot_ecdf_comparisons(results_df, per_fig=3, output_dir=OUTPUT_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    n_tests = len(results_df)
    num_figs = int(np.ceil(n_tests / per_fig))

    for f_idx in range(num_figs):
        start = f_idx * per_fig
        end = min(start + per_fig, n_tests)
        batch = results_df.iloc[start:end].reset_index(drop=True)
        k = len(batch)

        cols = min(k, 3)
        rows = int(np.ceil(k / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(6.2 * cols, 5.0 * rows), squeeze=False)
        axes_flat = axes.ravel()

        for i, row in batch.iterrows():
            ax = axes_flat[i]
            a = np.sort(row["sample_a"])
            b = np.sort(row["sample_b"])

            ecdf_a = np.arange(1, len(a) + 1) / len(a)
            ecdf_b = np.arange(1, len(b) + 1) / len(b)

            ax.step(a, ecdf_a, where="post", label=f"{row['Label_A']} (n={len(a)})", linewidth=2)
            ax.step(b, ecdf_b, where="post", label=f"{row['Label_B']} (n={len(b)})", linewidth=2)

            if np.all(a > 0) and np.all(b > 0):
                ax.set_xscale("log")

            p_text = "p < 0.0001" if row["p_value"] < 0.0001 else f"p = {row['p_value']:.4f}"
            sig_text = "Reject H0" if row["Reject_H0"] else "Fail to reject H0"

            ax.set_title(
                f"{row['Comparison']}\nKS: D = {row['Statistic']:.4f}, {p_text} ({sig_text})",
                fontsize=10.5,
                pad=10,
            )
            ax.set_xlabel(f"Band Power / Ratio ({row['Metric']}, log scale)", fontsize=9.5, labelpad=6)
            ax.set_ylabel("Empirical CDF", fontsize=9.5)
            ax.grid(True, which="both", linestyle=":", alpha=0.6)
            ax.legend(loc="lower right", fontsize=8.5)

        for extra_idx in range(k, len(axes_flat)):
            axes_flat[extra_idx].set_visible(False)

        fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.14, wspace=0.25, hspace=0.40)

        out_file = output_dir / f"ks_gender_ecdf_part{f_idx + 1}.png"
        fig.savefig(out_file, dpi=300)
        print(f"Saved plot: {out_file}")

    plt.close("all")


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dataset = load_eeg_dataset()

    tests_df = run_ks_gender_tests(dataset)
    summary_cols = [
        "Metric",
        "Comparison",
        "Label_A",
        "n_A",
        "Label_B",
        "n_B",
        "Statistic",
        "p_value",
        "Reject_H0",
    ]
    print("GENDER K-S TEST RESULTS (ALPHA=0.05)")
    print(tests_df[summary_cols].to_string(index=False))

    tests_csv = OUTPUT_DIR / "ks_gender_results.csv"
    tests_df[summary_cols].to_csv(tests_csv, index=False)
    print(f"\nSaved full table ({len(tests_df)} tests): {tests_csv}\n")

    plot_subset = tests_df[tests_df["Metric"].isin(["delta", "theta", "alpha", "beta"])]
    plot_ecdf_comparisons(plot_subset, per_fig=3, output_dir=OUTPUT_DIR)