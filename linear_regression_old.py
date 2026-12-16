import numpy as np
import math
import random
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
import scipy.io

# find the optimal parameters for a linear regression model using the least squares method
def reference_fit_lrm(sample):
    values = np.asarray(sample, dtype=float)
    if values.ndim != 2 or values.shape[1] != 2 or len(values) < 3:
        raise ValueError("Expected at least three (x, y) pairs.")
    if not np.isfinite(values).all():
        raise ValueError("All observations must be finite.")
    x, y = values[:, 0], values[:, 1]
    xc, yc = x - x.mean(), y - y.mean()
    ssx = float(xc @ xc)
    if ssx <= np.finfo(float).eps * max(1.0, float(x @ x)):
        raise ValueError("Slope is unidentified: insufficient variation in X.")
    beta = float((xc @ yc) / ssx)
    alpha = float(y.mean() - beta * x.mean())
    residuals = y - (alpha + beta * x)
    variance = float(residuals @ residuals) / len(x)
    if variance <= np.finfo(float).eps * max(1.0, float(yc @ yc) / len(x)):
        raise ValueError("No finite positive-noise MLE for an effectively perfect fit.")
    return alpha, beta, math.sqrt(variance)


# bootstrap the linear regression model to estimate the distribution of the parameters
def bootstrap_lrm(paired_list, B=1000, seed=42):

    alphas = []
    betas = []
    sigmas = []

    for _ in range(B):
        resampled = []
        for _ in range(len(paired_list)):
            index = np.random.choice(len(paired_list))
            resampled.append(paired_list[index])

        alpha, beta, sigma = reference_fit_lrm(resampled)
        alphas.append(alpha)
        betas.append(beta)
        sigmas.append(sigma)

    return np.array(alphas), np.array(betas), np.array(sigmas)


# test the hypothesis that the slope of the linear regression model is equal to zero
def test_hypothesis(list_x, list_y, B=1000, alpha=0.05, seed=42):

    paired_sample = list(zip(list_x, list_y))
    
    # MLE estimates on observed sample
    alpha_hat, beta_hat, sigma_hat = reference_fit_lrm(paired_sample)

    # bootstrap distribution of the parameters
    alphas, betas, sigmas = bootstrap_lrm(paired_sample, B=B, seed=seed)

    # 95% confidence interval for beta
    lower_ci_beta  = np.quantile(betas, 0.025)
    upper_ci_beta = np.quantile(betas, 0.975)
    
    # calculate p-value for beta
    centered_betas = betas - beta_hat
    p_value_beta = float(np.mean(np.abs(centered_betas) >= np.abs(beta_hat)))

    return {
        "alpha_hat": alpha_hat,
        "beta_hat": beta_hat,
        "sigma_hat": sigma_hat,
        "alphas": alphas,
        "betas": betas,
        "sigmas": sigmas,
        "lower_ci_beta": lower_ci_beta,
        "upper_ci_beta": upper_ci_beta,
        "p_value_beta": p_value_beta,
        "reject_H0": p_value_beta < alpha
    }


# load the data

def load_eeg_dataset(
    data_dir="data/EEG",
    resting_indices=(1, 7, 9, 10),
    active_indices=(0, 2, 3, 6, 8),
    eyes_closed_indices=(1, 7, 9, 10),
    eyes_open_indices=(0, 2, 6, 8),
    cognitive_challenge_indices=(3,)):

    base_path = Path(data_dir)

    files = {
        "FADHD.mat": {"adhd": 1, "gender": 1}, # female ADHD
        "MADHD.mat": {"adhd": 1, "gender": 0},  # male ADHD
        "FC.mat": {"adhd": 0, "gender": 1}, # female controls
        "MC.mat": {"adhd": 0, "gender": 0} # male controls
    }

    rows = []
    participant_id = 0

    for filename, meta in files.items():
        # load the .mat file into a dictionary
        mat = scipy.io.loadmat(base_path / filename, squeeze_me=True)

        # get the variable name in the .mat file that contains the data
        data_keys = []
        for key in mat.keys():
            if not key.startswith("__"):
                data_keys.append(key)

        var_name = data_keys[0] # get the first variable name that does not start with "__" (usually FADHD, MADHD, FC, or MC)

        participants = mat[var_name]

        # loop over each participant in this file
        for subj_tasks in participants:
            task_vals_list = []
            # loop over each task for this participant
            for cell in subj_tasks:
                cell_summary = float(np.mean(cell))
                task_vals_list.append(cell_summary)

            task_vals = np.array(task_vals_list, dtype=float) # convert to numpy array

            overall_mean = float(np.mean(task_vals)) # compute the overall mean for this participant across all tasks

            # compute the mean for this participant across the resting tasks
            resting_vals = []
            for idx in resting_indices:
                resting_vals.append(task_vals[idx])
            resting_mean = float(np.mean(resting_vals)) # compute the mean for this participant across the resting tasks

            # compute the mean for this participant across the active tasks
            active_vals = []
            for idx in active_indices:
                active_vals.append(task_vals[idx])
            active_mean = float(np.mean(active_vals)) # compute the mean for this participant across the active tasks

            eyes_closed_vals = []
            for idx in eyes_closed_indices:
                eyes_closed_vals.append(task_vals[idx])
            eyes_closed_mean = float(np.mean(eyes_closed_vals)) # compute the mean for this participant across the eyes closed tasks

            # compute the mean for this participant across the eyes open tasks
            eyes_open_vals = []
            for idx in eyes_open_indices:
                eyes_open_vals.append(task_vals[idx])
            eyes_open_mean = float(np.mean(eyes_open_vals)) # compute the mean for this participant across the eyes open tasks

            # compute the mean for this participant across the cognitive challenge tasks
            cognitive_challenge_vals = []
            for idx in cognitive_challenge_indices:
                cognitive_challenge_vals.append(task_vals[idx])
            cognitive_challenge_mean = float(np.mean(cognitive_challenge_vals)) # compute the mean for this participant across the cognitive challenge tasks

            rows.append({
                "participant_id": participant_id,
                "adhd": meta["adhd"],
                "gender": meta["gender"],
                "overall_mean": overall_mean,
                "resting_mean": resting_mean,
                "active_mean": active_mean,
                "eyes_closed_mean": eyes_closed_mean,
                "eyes_open_mean": eyes_open_mean,
                "cognitive_challenge_mean": cognitive_challenge_mean
            })

            participant_id += 1
    
    return pd.DataFrame(rows)

def plot_regression_results(results_list, per_fig=2, save_path=None):
    """
    Plots:
      1) A spacious forest plot of beta_hat and 95% bootstrap CIs.
      2) Separate figures containing `per_fig` side-by-side regression plots
         (observations + fitted MLE line) with plenty of vertical spacing so
         titles and x-axis labels never collide.
    """
    n_tests = len(results_list)
    if n_tests == 0:
        raise ValueError("results_list must contain at least one test result.")
    if per_fig < 1:
        raise ValueError("per_fig must be at least 1.")

    # --- 1. Forest Plot Figure ---
    fig_forest, ax_forest = plt.subplots(figsize=(13, max(5.0, 1.05 * n_tests + 1.8)))

    y_positions = np.arange(n_tests)
    labels = [item[0] for item in results_list]
    betas = np.array([item[1]["beta_hat"] for item in results_list], dtype=float)
    lowers = np.array([item[1]["lower_ci_beta"] for item in results_list], dtype=float)
    uppers = np.array([item[1]["upper_ci_beta"] for item in results_list], dtype=float)
    p_vals = [item[1]["p_value_beta"] for item in results_list]
    rejects = [item[1]["reject_H0"] for item in results_list]

    ax_forest.axvline(0.0, color="crimson", linestyle="--", linewidth=1.2, label="Null ($\\beta = 0$)")

    data_min = min(float(lowers.min()), 0.0)
    data_max = max(float(uppers.max()), 0.0)
    data_span = max(data_max - data_min, 0.5)
    text_offset = 0.03 * data_span

    ax_forest.set_xlim(data_min - 0.12 * data_span, data_max + 1.15 * data_span)

    for i in range(n_tests):
        color = "tab:blue" if rejects[i] else "tab:gray"
        err_low = max(0.0, float(betas[i] - lowers[i]))
        err_high = max(0.0, float(uppers[i] - betas[i]))

        ax_forest.errorbar(
            betas[i],
            y_positions[i],
            xerr=[[err_low], [err_high]],
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=2,
            capsize=4,
            markersize=6,
        )

        p_str = "p < 0.001" if p_vals[i] == 0.0 else f"p = {p_vals[i]:.3f}"
        sig_marker = " *" if rejects[i] else ""
        label_x = max(float(uppers[i]), float(betas[i])) + text_offset

        ax_forest.text(
            label_x,
            y_positions[i],
            f"$\\hat{{\\beta}}$={betas[i]:.3f} [{lowers[i]:.2f}, {uppers[i]:.2f}], {p_str}{sig_marker}",
            va="center",
            ha="left",
            fontsize=9,
            color=color,
            clip_on=True,
        )

    ax_forest.set_yticks(y_positions)
    ax_forest.set_yticklabels(labels, fontsize=9.5)
    ax_forest.invert_yaxis()
    ax_forest.set_xlabel("Estimated Slope $\\hat{\\beta}$ (with 95% Bootstrap CI)", fontsize=10)
    ax_forest.set_title("Linear Regression Slope Estimates Across All Comparisons", fontsize=11.5, pad=14)
    ax_forest.grid(axis="x", linestyle=":", alpha=0.6)
    ax_forest.legend(loc="lower right", frameon=True)
    fig_forest.subplots_adjust(left=0.30, right=0.98, top=0.90, bottom=0.14)

    # --- 2. Split Individual Regression Figures (e.g. 2 per figure) ---
    rng = np.random.default_rng(42)
    num_figs = math.ceil(n_tests / per_fig)

    for f_idx in range(num_figs):
        start = f_idx * per_fig
        end = min(start + per_fig, n_tests)
        batch = results_list[start:end]
        k = len(batch)

        fig_sub, axes = plt.subplots(1, k, figsize=(6.5 * k, 5.2), squeeze=False)
        axes_row = axes[0]

        for j, (label, res, lx, ly) in enumerate(batch):
            ax = axes_row[j]
            x_arr = np.asarray(lx, dtype=float)
            y_arr = np.asarray(ly, dtype=float)

            jitter = rng.uniform(-0.06, 0.06, size=len(x_arr))
            ax.scatter(x_arr + jitter, y_arr, alpha=0.45, s=24, color="tab:blue", label="Observations")

            x_line = np.array([0.0, 1.0])
            y_line = res["alpha_hat"] + res["beta_hat"] * x_line
            ax.plot(x_line, y_line, color="darkorange", linewidth=2.2, label="MLE fit")

            ax.set_xticks([0, 1])
            ax.set_xticklabels(["Group 0", "Group 1"], fontsize=9.5)
            ax.set_xlim(-0.35, 1.35)
            ax.set_ylabel("EEG Summary Value", fontsize=9.5)

            p_str = "p < 0.001" if res["p_value_beta"] == 0.0 else f"p = {res['p_value_beta']:.3f}"
            ax.set_title(f"{label}\n$\\hat{{\\beta}}$={res['beta_hat']:.3f}, {p_str}", fontsize=10, pad=10)
            ax.grid(axis="y", linestyle=":", alpha=0.6)
            ax.legend(loc="best", fontsize=8.5)

        fig_sub.subplots_adjust(left=0.10, right=0.97, top=0.84, bottom=0.16, wspace=0.28)

        if save_path is not None:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            sub_file = save_path.with_name(f"{save_path.stem}_part{f_idx + 1}{save_path.suffix}")
            fig_sub.savefig(sub_file, dpi=300)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        forest_file = save_path.with_name(f"{save_path.stem}_forest{save_path.suffix}")
        fig_forest.savefig(forest_file, dpi=300)

    plt.show()

def plot_eeg_histograms(dataset, bins=10, show_normal=True, per_fig=4, save_path=None):
    """
    Plots histograms for each requested EEG group/state variable to visually
    check shape, skewness, and approximate normality.
    """
    series_specs = [
        (
            "ADHD Group (All Tasks Avg, adhd=1)",
            dataset.loc[dataset["adhd"] == 1, "overall_mean"].to_numpy(dtype=float),
            "tab:red",
        ),
        (
            "Control Group (All Tasks Avg, adhd=0)",
            dataset.loc[dataset["adhd"] == 0, "overall_mean"].to_numpy(dtype=float),
            "tab:blue",
        ),
        (
            "Males (All Tasks Avg, gender=0)",
            dataset.loc[dataset["gender"] == 0, "overall_mean"].to_numpy(dtype=float),
            "tab:green",
        ),
        (
            "Females (All Tasks Avg, gender=1)",
            dataset.loc[dataset["gender"] == 1, "overall_mean"].to_numpy(dtype=float),
            "tab:purple",
        ),
        (
            "Eyes Closed (Eyes Closed Tasks Avg)",
            dataset["eyes_closed_mean"].to_numpy(dtype=float),
            "tab:cyan",
        ),
        (
            "Eyes Open (Eyes Open Tasks Avg)",
            dataset["eyes_open_mean"].to_numpy(dtype=float),
            "tab:orange",
        ),
        (
            "Cognitive Challenge (Cognitive Challenge Meas.)",
            dataset["cognitive_challenge_mean"].to_numpy(dtype=float),
            "tab:brown",
        ),
    ]

    n_items = len(series_specs)
    num_figs = math.ceil(n_items / per_fig)

    for f_idx in range(num_figs):
        start = f_idx * per_fig
        end = min(start + per_fig, n_items)
        batch = series_specs[start:end]
        k = len(batch)

        cols = 2 if k > 1 else 1
        rows = math.ceil(k / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(6.8 * cols, 4.6 * rows), squeeze=False)
        axes_flat = axes.ravel()

        for i, (title, vals, color) in enumerate(batch):
            ax = axes_flat[i]
            vals = vals[np.isfinite(vals)]

            mean_val = float(np.mean(vals))
            median_val = float(np.median(vals))
            std_val = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

            counts, bin_edges, _ = ax.hist(
                vals,
                bins=bins,
                color=color,
                alpha=0.55,
                edgecolor="black",
                linewidth=0.8,
                label="Count",
            )

            if show_normal and std_val > 0 and len(bin_edges) > 1:
                bin_width = float(bin_edges[1] - bin_edges[0])
                x_grid = np.linspace(
                    min(float(vals.min()), float(bin_edges[0])) - 0.1 * abs(std_val),
                    max(float(vals.max()), float(bin_edges[-1])) + 0.1 * abs(std_val),
                    200,
                )
                normal_pdf = (1.0 / (std_val * math.sqrt(2.0 * math.pi))) * np.exp(
                    -0.5 * ((x_grid - mean_val) / std_val) ** 2
                )
                # Scale density to expected histogram bar height: N * bin_width * pdf(x)
                expected_counts = len(vals) * bin_width * normal_pdf
                ax.plot(x_grid, expected_counts, color="navy", linewidth=1.8, linestyle="-", label="Normal ref")

            ax.axvline(mean_val, color="darkorange", linewidth=1.8, linestyle="--", label=f"Mean ({mean_val:.2f})")
            ax.axvline(median_val, color="black", linewidth=1.5, linestyle=":", label=f"Median ({median_val:.2f})")

            ax.set_xlabel("EEG Signal Value", fontsize=9.5)
            ax.set_ylabel("Number of Observations", fontsize=9.5)
            ax.set_title(f"{title}\n(n={len(vals)}, SD={std_val:.2f})", fontsize=10, pad=8)
            ax.grid(axis="y", linestyle=":", alpha=0.6)
            ax.legend(loc="best", fontsize=8)

        for extra_idx in range(k, len(axes_flat)):
            axes_flat[extra_idx].set_visible(False)

        fig.subplots_adjust(left=0.10, right=0.97, top=0.88, bottom=0.14, wspace=0.28, hspace=0.45)

        if save_path is not None:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            out_file = save_path.with_name(f"{save_path.stem}_hist_part{f_idx + 1}{save_path.suffix}")
            fig.savefig(out_file, dpi=300)

    plt.show()


if __name__ == "__main__":

    dataset = load_eeg_dataset()
    all_plot_items = []

    # store EEG readings
    list_overall_mean = dataset["overall_mean"].tolist()
    list_resting_mean = dataset["resting_mean"].tolist()
    list_active_mean = dataset["active_mean"].tolist()
    list_eyes_closed_mean = dataset["eyes_closed_mean"].tolist()
    list_eyes_open_mean = dataset["eyes_open_mean"].tolist()
    list_cognitive_challenge_mean = dataset["cognitive_challenge_mean"].tolist()

    # linear regression adhd vs control
    list_adhd = dataset["adhd"].tolist() # 0 = control, 1 = adhd

    adhd_results = test_hypothesis(list_adhd, list_overall_mean)

    print(f"ADHD vs Control Linear Regression Results: alpha={adhd_results['alpha_hat']}, beta={adhd_results['beta_hat']}, sigma={adhd_results['sigma_hat']}, lower_ci_beta={adhd_results['lower_ci_beta']}, upper_ci_beta={adhd_results['upper_ci_beta']}, p_value_beta={adhd_results['p_value_beta']}, reject_H0={adhd_results['reject_H0']}")
    all_plot_items.append(("ADHD (1) vs Control (0)", adhd_results, list_adhd, list_overall_mean))

    # linear regression male vs female
    list_gender = dataset["gender"].tolist() # 0 = male, 1 = female
    
    gender_results = test_hypothesis(list_gender, list_overall_mean)
    print(f"Male vs Female Linear Regression Results: alpha={gender_results['alpha_hat']}, beta={gender_results['beta_hat']}, sigma={gender_results['sigma_hat']}, lower_ci_beta={gender_results['lower_ci_beta']}, upper_ci_beta={gender_results['upper_ci_beta']}, p_value_beta={gender_results['p_value_beta']}, reject_H0={gender_results['reject_H0']}")
    all_plot_items.append(("Male (1) vs Female (0)", gender_results, list_gender, list_overall_mean))

    # linear regression of active_mean vs resting_mean
    list_resting_state = [0] * len(list_resting_mean) + [1] * len(list_active_mean) # 0 = resting state, 1 = active state
    list_resting_active = list_resting_mean + list_active_mean
    resting_state_results = test_hypothesis(list_resting_state, list_resting_active)
    print(f"Resting vs Active Linear Regression Results: alpha={resting_state_results['alpha_hat']}, beta={resting_state_results['beta_hat']}, sigma={resting_state_results['sigma_hat']}, lower_ci_beta={resting_state_results['lower_ci_beta']}, upper_ci_beta={resting_state_results['upper_ci_beta']}, p_value_beta={resting_state_results['p_value_beta']}, reject_H0={resting_state_results['reject_H0']}")
    all_plot_items.append(("Resting (0) vs Active (1)", resting_state_results, list_resting_state, list_resting_active))

    # linear regression of eyes_closed_mean vs eyes_open_mean vs cognitive_challenge_mean
    state_pairs = [
        ("Eyes Closed (0) vs Eyes Open (1)", list_eyes_closed_mean, list_eyes_open_mean),
        ("Eyes Closed (0) vs Cognitive Challenge (1)", list_eyes_closed_mean, list_cognitive_challenge_mean),
        ("Eyes Open (0) vs Cognitive Challenge (1)", list_eyes_open_mean, list_cognitive_challenge_mean),
    ]

    for label, group_0, group_1 in state_pairs:
        x_state = [0] * len(group_0) + [1] * len(group_1) # 0 = group_0, 1 = group_1
        y_state = group_0 + group_1
        state_results = test_hypothesis(x_state, y_state)
        print(
            f"{label}: alpha={state_results['alpha_hat']:.4f}, beta={state_results['beta_hat']:.4f}, "
            f"CI=[{state_results['lower_ci_beta']:.4f}, {state_results['upper_ci_beta']:.4f}], "
            f"p={state_results['p_value_beta']:.4f}, reject_H0={state_results['reject_H0']}"
        )
        all_plot_items.append((label, state_results, x_state, y_state))
    
    # Display plots (and optionally save PNGs to outputs/regression_results_*.png)
    plot_regression_results(all_plot_items, save_path="outputs/regression_results.png")

    # Display distributions (and optionally save PNGs to outputs/eeg_distributions_*.png)
    plot_eeg_histograms(dataset, save_path="outputs/eeg_distributions.png")