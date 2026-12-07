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
    resting_indices=(0, 1),
    active_indices=tuple(range(2, 11))):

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

            rows.append({
                "participant_id": participant_id,
                "adhd": meta["adhd"],
                "gender": meta["gender"],
                "overall_mean": overall_mean,
                "resting_mean": resting_mean,
                "active_mean": active_mean
            })

            participant_id += 1
    
    return pd.DataFrame(rows)


if __name__ == "__main__":

    dataset = load_eeg_dataset()

    # store EEG readings
    list_overall_mean = dataset["overall_mean"].tolist()
    list_resting_mean = dataset["resting_mean"].tolist()
    list_active_mean = dataset["active_mean"].tolist()

    # linear regression adhd vs control
    list_adhd = dataset["adhd"].tolist() # 0 = control, 1 = adhd

    adhd_results = test_hypothesis(list_adhd, list_overall_mean)

    print(f"ADHD vs Control Linear Regression Results: alpha={adhd_results['alpha_hat']}, beta={adhd_results['beta_hat']}, sigma={adhd_results['sigma_hat']}, lower_ci_beta={adhd_results['lower_ci_beta']}, upper_ci_beta={adhd_results['upper_ci_beta']}, p_value_beta={adhd_results['p_value_beta']}, reject_H0={adhd_results['reject_H0']}")


    # linear regression male vs female
    list_gender = dataset["gender"].tolist() # 0 = male, 1 = female
    
    gender_results = test_hypothesis(list_gender, list_overall_mean)
    print(f"Male vs Female Linear Regression Results: alpha={gender_results['alpha_hat']}, beta={gender_results['beta_hat']}, sigma={gender_results['sigma_hat']}, lower_ci_beta={gender_results['lower_ci_beta']}, upper_ci_beta={gender_results['upper_ci_beta']}, p_value_beta={gender_results['p_value_beta']}, reject_H0={gender_results['reject_H0']}")

    # linear regression of active_mean vs resting_mean
    list_resting_state = [0] * len(list_resting_mean) + [1] * len(list_active_mean) # 0 = resting state, 1 = active state
    list_resting_active = list_resting_mean + list_active_mean
    resting_state_results = test_hypothesis(list_resting_state, list_resting_active)
    print(f"Resting vs Active Linear Regression Results: alpha={resting_state_results['alpha_hat']}, beta={resting_state_results['beta_hat']}, sigma={resting_state_results['sigma_hat']}, lower_ci_beta={resting_state_results['lower_ci_beta']}, upper_ci_beta={resting_state_results['upper_ci_beta']}, p_value_beta={resting_state_results['p_value_beta']}, reject_H0={resting_state_results['reject_H0']}")