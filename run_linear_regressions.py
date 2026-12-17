import os
import json
import matplotlib
matplotlib.use('Agg')  # Save plots in the background without popping up windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm


def load_df_from_notebook(notebook_path='data.ipynb', var_name='df_preprocessed'):
    """Runs code cells from a .ipynb file in memory and returns the requested variable."""
    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)

    namespace = {}
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            # Skip Jupyter magic lines like %matplotlib inline
            lines = [
                line for line in cell['source']
                if not line.lstrip().startswith(('%', '!'))
            ]
            code = ''.join(lines)
            if code.strip():
                exec(code, namespace)

    return namespace[var_name]


def prepare_wide_data_from_df(df):
    """
    Adapts df_preprocessed directly from data.ipynb into the dictionary of
    wide DataFrames expected by run_all_regressions().

    Channel / Task mapping (1-based channel indexing):
      - Cells 1–6: [Cz, F4] -> Cz = 1, F4 = 2
      - Cells 8–9 (O1 Eyes Closed / Eyes Open) are skipped as they duplicate cells 2 and 3.
    """
    df = df.copy()

    # Standardize column names to match the plotting functions
    df = df.rename(columns={
        'group': 'Group',
        'participant': 'Participant',
        'ADHD': 'Is_ADHD',
    })
    df['Is_Female'] = (df['sex'] == 'Female').astype(int)

    # Calculate the remaining band ratios not yet in df_preprocessed
    df['delta_beta_ratio'] = df['delta'] / df['beta'].replace(0, np.nan)
    df['alpha_beta_ratio'] = df['alpha'] / df['beta'].replace(0, np.nan)
    df['theta_alpha_ratio'] = df['theta'] / df['alpha'].replace(0, np.nan)

    # Add Log10-transformed features (guarding against <= 0 values)
    feature_cols = [
        'delta', 'theta', 'alpha', 'beta',
        'theta_beta_ratio', 'delta_beta_ratio',
        'alpha_beta_ratio', 'theta_alpha_ratio'
    ]
    for col in feature_cols:
        if col in df.columns:
            df[f'log_{col}'] = np.log10(df[col].replace(0, np.nan))

    def get_subset(channel, tasks):
        sub = df[(df['channel'] == channel) & (df['task'].isin(tasks))]
        # Average across tasks if a condition contains multiple tasks
        cols_to_avg = feature_cols + [f'log_{c}' for c in feature_cols]
        return (
            sub.groupby(['Group', 'Participant', 'Is_ADHD', 'Is_Female'])[cols_to_avg]
            .mean()
            .reset_index()
        )

    return {
        'F4_EC':      get_subset(channel=2, tasks=[2]),  # F4 | Cell 2: Eyes Closed
        'F4_EO':      get_subset(channel=2, tasks=[3]),  # F4 | Cell 3: Eyes Open
        'F4_Cog':     get_subset(channel=2, tasks=[4]),  # F4 | Cell 4: Cognitive Challenge
        'F4_EO_Base': get_subset(channel=2, tasks=[1]),  # F4 | Cell 1: Eyes Open Baseline
    }


def format_p(p):
    """Formats p-values cleanly for presentation slides without scientific notation."""
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.3f}"


def fit_ols(df, x_col, y_col):
    """Fits a simple OLS regression and returns key statistics + fitted model."""
    clean = df[[x_col, y_col]].dropna()
    X = sm.add_constant(clean[x_col])
    Y = clean[y_col]
    model = sm.OLS(Y, X).fit()

    return {
        'Predictor (X)': x_col,
        'Outcome (Y)': y_col,
        'N': int(model.nobs),
        'Intercept (b0)': model.params['const'],
        'Slope (b1)': model.params[x_col],
        'R_squared': model.rsquared,
        't_stat': model.tvalues[x_col],
        'p_value': model.pvalues[x_col],
        'model': model
    }


def plot_binary_regression_panel(
    wide_df,
    results_table,
    x_col,
    group_labels,
    pretty_names,
    main_title,
    filename,
    output_dir
):
    """
    Creates a 2-panel presentation slide for binary regressions:
    Left: Horizontal bar chart ranking R², Slope (b1), and clean p-values.
    Right: Actual participant distribution + regression fit for the #1 strongest predictor.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={'width_ratios': [1.15, 1]})

    plot_df = results_table.sort_values('R_squared', ascending=True).reset_index(drop=True)
    y_labels = [pretty_names.get(col, col) for col in plot_df['Outcome (Y)']]

    colors = ['#7f8c8d' if p >= 0.05 else '#2b5c8f' for p in plot_df['p_value']]
    bars = ax1.barh(y_labels, plot_df['R_squared'], color=colors, height=0.55, edgecolor='black', linewidth=0.6)

    max_r2 = max(plot_df['R_squared'].max(), 0.05)
    ax1.set_xlim(0, max_r2 * 1.48)

    for bar, (_, row) in zip(bars, plot_df.iterrows()):
        p_str = format_p(row['p_value'])
        sig = "*" if row['p_value'] < 0.05 else " (ns)"
        label_txt = f" R²={row['R_squared']:.2f} | b1={row['Slope (b1)']:+.2f}\n {p_str}{sig}"
        ax1.text(
            bar.get_width() + max_r2 * 0.02,
            bar.get_y() + bar.get_height() / 2,
            label_txt,
            va='center', ha='left', fontsize=8.5, fontweight='bold' if row['p_value'] < 0.05 else 'normal'
        )

    ax1.set_xlabel('R² (Proportion of Variance Explained)')
    ax1.set_title('Model Comparison (Ranked by R²)')
    ax1.grid(axis='x', linestyle='--', alpha=0.4)

    best_row = results_table.sort_values('p_value', ascending=True).iloc[0]
    best_y = best_row['Outcome (Y)']
    best_y_label = pretty_names.get(best_y, best_y)

    rng = np.random.default_rng(42)
    point_colors = ['#1f77b4', '#d62728']

    for idx, grp_val in enumerate([0, 1]):
        vals = wide_df[wide_df[x_col] == grp_val][best_y].dropna()
        jitter = rng.uniform(-0.08, 0.08, size=len(vals))
        ax2.scatter(
            np.full(len(vals), grp_val) + jitter,
            vals,
            color=point_colors[idx],
            alpha=0.65,
            s=45,
            edgecolors='black',
            linewidth=0.5,
            label=f"{group_labels[grp_val]} (n={len(vals)}, mean={vals.mean():.2f})"
        )
        ax2.hlines(vals.mean(), grp_val - 0.16, grp_val + 0.16, color='black', linewidth=2.5, zorder=5)

    x_line = np.array([0, 1])
    y_line = best_row['Intercept (b0)'] + best_row['Slope (b1)'] * x_line
    ax2.plot(
        x_line, y_line, color='black', linestyle='--', linewidth=1.8,
        label=f"OLS Slope b1={best_row['Slope (b1)']:+.2f} ({format_p(best_row['p_value'])})"
    )

    ax2.set_xticks([0, 1])
    ax2.set_xticklabels([group_labels[0], group_labels[1]], fontsize=10, fontweight='bold')
    ax2.set_xlim(-0.4, 1.4)
    ax2.set_ylabel(best_y_label)
    ax2.set_title(f"Top Biomarker: {best_y_label}")
    ax2.legend(fontsize=8.5, loc='best')
    ax2.grid(True, linestyle='--', alpha=0.4)

    fig.suptitle(main_title, fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, filename), dpi=150)
    plt.close(fig)


def run_group_comparisons(wide_df, label, pretty_condition, output_dir, use_log=True):
    """
    Runs group & sex comparisons, delta power, and alpha power regressions
    in either Log10 or Raw units.
    """
    prefix = 'log_' if use_log else ''
    scale_label = 'Log10' if use_log else 'Raw'

    ratios = [
        f'{prefix}theta_beta_ratio',
        f'{prefix}delta_beta_ratio',
        f'{prefix}alpha_beta_ratio',
        f'{prefix}theta_alpha_ratio'
    ]

    pretty_names = {
        f'{prefix}theta_beta_ratio': f'{scale_label} Theta/Beta Ratio',
        f'{prefix}delta_beta_ratio': f'{scale_label} Delta/Beta Ratio',
        f'{prefix}alpha_beta_ratio': f'{scale_label} Alpha/Beta Ratio',
        f'{prefix}theta_alpha_ratio': f'{scale_label} Theta/Alpha Ratio',
        f'{prefix}delta': f'{scale_label} Delta Power',
        f'{prefix}alpha': f'{scale_label} Alpha Power',
    }

    # --- ADHD vs Control across all 4 ratios ---
    adhd_results = [fit_ols(wide_df, 'Is_ADHD', r) for r in ratios]
    adhd_table = pd.DataFrame(adhd_results).drop(columns=['model']).sort_values('p_value')

    print(f"\n{'='*70}")
    print(f"[{scale_label.upper()}] ADHD vs. Control across 4 Ratios ({pretty_condition})")
    print(f"{'='*70}")
    print(adhd_table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    plot_binary_regression_panel(
        wide_df=wide_df,
        results_table=adhd_table,
        x_col='Is_ADHD',
        group_labels={0: 'Control (FC + MC)', 1: 'ADHD (FADHD + MADHD)'},
        pretty_names=pretty_names,
        main_title=f"Band Ratios Predicting ADHD vs. Control ({scale_label} | {pretty_condition})",
        filename=f"ADHD_ratio_comparison_{label}.png",
        output_dir=output_dir
    )

    # --- Male vs Female across all 4 ratios ---
    sex_results = [fit_ols(wide_df, 'Is_Female', r) for r in ratios]
    sex_table = pd.DataFrame(sex_results).drop(columns=['model']).sort_values('p_value')

    print(f"\n{'='*70}")
    print(f"[{scale_label.upper()}] Female vs. Male across 4 Ratios ({pretty_condition})")
    print(f"{'='*70}")
    print(sex_table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    plot_binary_regression_panel(
        wide_df=wide_df,
        results_table=sex_table,
        x_col='Is_Female',
        group_labels={0: 'Male (MADHD + MC)', 1: 'Female (FADHD + FC)'},
        pretty_names=pretty_names,
        main_title=f"Sex Differences Across Band Ratios ({scale_label} | {pretty_condition})",
        filename=f"Sex_ratio_comparison_{label}.png",
        output_dir=output_dir
    )

    # --- Diagnosis effect on Delta power ---
    delta_col = f'{prefix}delta'
    delta_res = fit_ols(wide_df, 'Is_ADHD', delta_col)
    delta_table = pd.DataFrame([delta_res]).drop(columns=['model'])

    print(f"\n{'='*70}")
    print(f"[{scale_label.upper()}] Diagnosis Effect on Delta Power ({pretty_condition})")
    print(f"{'='*70}")
    print(delta_table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    fig, ax = plt.subplots(figsize=(7, 5))
    rng = np.random.default_rng(42)
    group_colors = {'FC': '#1f77b4', 'MC': '#2ca02c', 'FADHD': '#d62728', 'MADHD': '#ff7f0e'}

    for grp, sub in wide_df.groupby('Group'):
        x_base = 1 if grp in ['FADHD', 'MADHD'] else 0
        jitter = rng.uniform(-0.1, 0.1, size=len(sub))
        ax.scatter(
            np.full(len(sub), x_base) + jitter,
            sub[delta_col],
            color=group_colors[grp],
            label=f"{grp} (n={len(sub)})",
            s=55, alpha=0.85, edgecolors='black', linewidth=0.5
        )

    for grp_val in [0, 1]:
        m_val = wide_df[wide_df['Is_ADHD'] == grp_val][delta_col].mean()
        ax.hlines(m_val, grp_val - 0.18, grp_val + 0.18, color='black', linewidth=2.5, zorder=5)

    x_line = np.array([0, 1])
    y_line = delta_res['Intercept (b0)'] + delta_res['Slope (b1)'] * x_line
    ax.plot(
        x_line, y_line, color='black', linestyle='--', linewidth=2,
        label=f"OLS Fit: b1={delta_res['Slope (b1)']:+.2f}, R²={delta_res['R_squared']:.2f}, {format_p(delta_res['p_value'])}"
    )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Control (FC + MC)', 'ADHD (FADHD + MADHD)'], fontsize=10, fontweight='bold')
    ax.set_xlim(-0.4, 1.4)
    ax.set_ylabel(f'{scale_label} Delta Power (0.5–4 Hz)')
    ax.set_title(f"Diagnosis Effect on Frontal Delta Power ({scale_label} | {pretty_condition})")
    ax.legend(fontsize=8.5, loc='best')
    ax.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"ADHD_delta_power_{label}.png"), dpi=150)
    plt.close(fig)

    # --- Diagnosis effect on Alpha power ---
    alpha_col = f'{prefix}alpha'
    alpha_res = fit_ols(wide_df, 'Is_ADHD', alpha_col)
    alpha_table = pd.DataFrame([alpha_res]).drop(columns=['model'])

    print(f"\n{'='*70}")
    print(f"[{scale_label.upper()}] Diagnosis Effect on Alpha Power ({pretty_condition})")
    print(f"{'='*70}")
    print(alpha_table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    fig, ax = plt.subplots(figsize=(7, 5))
    rng = np.random.default_rng(42)

    for grp, sub in wide_df.groupby('Group'):
        x_base = 1 if grp in ['FADHD', 'MADHD'] else 0
        jitter = rng.uniform(-0.1, 0.1, size=len(sub))
        ax.scatter(
            np.full(len(sub), x_base) + jitter,
            sub[alpha_col],
            color=group_colors[grp],
            label=f"{grp} (n={len(sub)})",
            s=55, alpha=0.85, edgecolors='black', linewidth=0.5
        )

    for grp_val in [0, 1]:
        m_val = wide_df[wide_df['Is_ADHD'] == grp_val][alpha_col].mean()
        ax.hlines(m_val, grp_val - 0.18, grp_val + 0.18, color='black', linewidth=2.5, zorder=5)

    x_line = np.array([0, 1])
    y_line = alpha_res['Intercept (b0)'] + alpha_res['Slope (b1)'] * x_line
    ax.plot(
        x_line, y_line, color='black', linestyle='--', linewidth=2,
        label=f"OLS Fit: b1={alpha_res['Slope (b1)']:+.2f}, R²={alpha_res['R_squared']:.2f}, {format_p(alpha_res['p_value'])}"
    )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Control (FC + MC)', 'ADHD (FADHD + MADHD)'], fontsize=10, fontweight='bold')
    ax.set_xlim(-0.4, 1.4)
    ax.set_ylabel(f'{scale_label} Alpha Power (8–13 Hz)')
    ax.set_title(f"Diagnosis Effect on Frontal Alpha Power ({scale_label} | {pretty_condition})")
    ax.legend(fontsize=8.5, loc='best')
    ax.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"ADHD_alpha_power_{label}.png"), dpi=150)
    plt.close(fig)


def plot_continuous_regression(
    df,
    x_col,
    y_col,
    x_label,
    y_label,
    title,
    filename,
    output_dir,
    split_by_adhd=True
):
    """
    Fits and plots a continuous X -> Y simple linear regression with clear predictor/outcome labels.
    """
    overall = fit_ols(df, x_col, y_col)
    print(f"\n{'='*70}")
    print(f"{title}")
    print(f"{'='*70}")
    print(overall['model'].summary().tables[1])
    print(f"Overall R² = {overall['R_squared']:.4f} | {format_p(overall['p_value'])}")

    fig, ax = plt.subplots(figsize=(8, 5.5))

    group_colors = {'FADHD': '#d62728', 'MADHD': '#ff7f0e', 'FC': '#1f77b4', 'MC': '#2ca02c'}
    for grp, sub in df.groupby('Group'):
        ax.scatter(
            sub[x_col], sub[y_col],
            label=f'{grp} (n={len(sub)})',
            color=group_colors.get(grp, 'gray'),
            alpha=0.85, s=55, edgecolors='black', linewidth=0.5
        )

    x_grid = np.linspace(df[x_col].min(), df[x_col].max(), 100)
    y_overall = overall['Intercept (b0)'] + overall['Slope (b1)'] * x_grid
    ax.plot(
        x_grid, y_overall, color='black', linewidth=2, linestyle='--',
        label=f"Overall Fit: b1={overall['Slope (b1)']:.2f}, R²={overall['R_squared']:.2f}, {format_p(overall['p_value'])}"
    )

    if split_by_adhd:
        for is_adhd, lbl, col in [(1, 'ADHD Fit', '#b22222'), (0, 'Control Fit', '#104e8b')]:
            sub_diag = df[df['Is_ADHD'] == is_adhd]
            res = fit_ols(sub_diag, x_col, y_col)
            xg = np.linspace(sub_diag[x_col].min(), sub_diag[x_col].max(), 100)
            yg = res['Intercept (b0)'] + res['Slope (b1)'] * xg
            ax.plot(
                xg, yg, color=col, linewidth=2.2,
                label=f"{lbl}: b1={res['Slope (b1)']:.2f}, R²={res['R_squared']:.2f}, {format_p(res['p_value'])}"
            )

    ax.set_xlabel(x_label, fontsize=10)
    ax.set_ylabel(y_label, fontsize=10)
    ax.set_title(title, fontsize=11.5, fontweight='bold')
    ax.legend(fontsize=8.5, loc='best')
    ax.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, filename), dpi=150)
    plt.close(fig)


def run_all_regressions(data, use_log=True, output_dir='regression_plots'):
    """Runs all regression analyses, including Alpha Power and Frontal Alpha Reactivity on F4 (cells 2 & 3)."""
    os.makedirs(output_dir, exist_ok=True)
    prefix = 'log_' if use_log else ''
    scale_label = 'Log10' if use_log else 'Raw'

    # PART 1: Group & Sex Comparisons (Ratios, Delta Power, Alpha Power)
    run_group_comparisons(
        data['F4_EC'], label='F4_Eyes_Closed',
        pretty_condition='F4 | Eyes Closed', output_dir=output_dir, use_log=use_log
    )
    run_group_comparisons(
        data['F4_Cog'], label='F4_Cognitive_Challenge',
        pretty_condition='F4 | Cognitive Challenge', output_dir=output_dir, use_log=use_log
    )

    # PART 2: Continuous Predictor -> Outcome Hypotheses
    plot_continuous_regression(
        data['F4_EC'],
        x_col=f'{prefix}theta',
        y_col=f'{prefix}beta',
        x_label=f'{scale_label} Frontal Theta Power (Predictor, 4–8 Hz)',
        y_label=f'{scale_label} Frontal Beta Power (Outcome, 13–30 Hz)',
        title=f'Frontal Theta Predicting Beta Power ({scale_label} | F4 | Eyes Closed)',
        filename='theta_predicting_beta_F4_EC.png',
        output_dir=output_dir,
        split_by_adhd=True
    )
    plot_continuous_regression(
        data['F4_Cog'],
        x_col=f'{prefix}theta',
        y_col=f'{prefix}beta',
        x_label=f'{scale_label} Frontal Theta Power (Predictor, 4–8 Hz)',
        y_label=f'{scale_label} Frontal Beta Power (Outcome, 13–30 Hz)',
        title=f'Frontal Theta Predicting Beta Power ({scale_label} | F4 | Cognitive Challenge)',
        filename='theta_predicting_beta_F4_Cog.png',
        output_dir=output_dir,
        split_by_adhd=True
    )

    # Frontal Alpha Reactivity (F4 | Cell 2: Eyes Closed -> Cell 3: Eyes Open)
    alpha_col = f'{prefix}alpha'
    alpha_react_df = pd.merge(
        data['F4_EC'][['Group', 'Participant', 'Is_ADHD', alpha_col]],
        data['F4_EO'][['Group', 'Participant', alpha_col]],
        on=['Group', 'Participant'],
        suffixes=('_EC', '_EO')
    )
    plot_continuous_regression(
        alpha_react_df,
        x_col=f'{alpha_col}_EC',
        y_col=f'{alpha_col}_EO',
        x_label=f'{scale_label} Frontal Alpha Power — Eyes Closed (Predictor)',
        y_label=f'{scale_label} Frontal Alpha Power — Eyes Open (Outcome)',
        title=f'Frontal Alpha Reactivity: Eyes Closed Predicting Eyes Open ({scale_label} | F4)',
        filename='alpha_reactivity_F4.png',
        output_dir=output_dir,
        split_by_adhd=True
    )

    tbr_col = f'{prefix}theta_beta_ratio'
    beta_col = f'{prefix}beta'
    rest_to_task_df = pd.merge(
        data['F4_EO_Base'][['Group', 'Participant', 'Is_ADHD', tbr_col, beta_col]],
        data['F4_Cog'][['Group', 'Participant', tbr_col, beta_col]],
        on=['Group', 'Participant'],
        suffixes=('_Baseline', '_CogChallenge')
    )
    plot_continuous_regression(
        rest_to_task_df,
        x_col=f'{tbr_col}_Baseline',
        y_col=f'{tbr_col}_CogChallenge',
        x_label=f'{scale_label} Baseline Theta/Beta Ratio — Eyes Open (Predictor)',
        y_label=f'{scale_label} Task Theta/Beta Ratio — Cognitive Challenge (Outcome)',
        title=f'Baseline TBR Predicting Cognitive Challenge TBR ({scale_label} | F4)',
        filename='baseline_to_task_TBR_F4.png',
        output_dir=output_dir,
        split_by_adhd=True
    )
    plot_continuous_regression(
        rest_to_task_df,
        x_col=f'{beta_col}_Baseline',
        y_col=f'{beta_col}_CogChallenge',
        x_label=f'{scale_label} Baseline Beta Power — Eyes Open (Predictor)',
        y_label=f'{scale_label} Task Beta Power — Cognitive Challenge (Outcome)',
        title=f'Baseline Beta Predicting Cognitive Challenge Beta ({scale_label} | F4)',
        filename='baseline_to_task_Beta_F4.png',
        output_dir=output_dir,
        split_by_adhd=True
    )


def main(df_preprocessed):
    data = prepare_wide_data_from_df(df_preprocessed)

    # 1. Log10 plots in 'regression_plots/'
    run_all_regressions(data, use_log=True, output_dir='regression_plots')

    # 2. Raw (unlogged) plots in 'regression_plots_raw/' for side-by-side comparison
    run_all_regressions(data, use_log=False, output_dir='regression_plots_raw')

    print("\nDone! Compare 'regression_plots/' (Log10) vs. 'regression_plots_raw/' (Raw).")


if __name__ == '__main__':
    df_preprocessed = load_df_from_notebook('data.ipynb', 'df_preprocessed')
    main(df_preprocessed)