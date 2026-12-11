import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt


def prepare_wide_data(csv_path='extracted_band_powers.csv'):
    """
    Loads extracted band powers and creates clean participant-level wide DataFrames
    for the specific electrodes and conditions needed in each hypothesis.
    """
    df = pd.read_csv(csv_path)

    def get_subset(electrode, condition=None, task_name=None):
        sub = df[df['Electrode'] == electrode]
        if condition is not None:
            sub = sub[sub['Condition'] == condition]
        if task_name is not None:
            sub = sub[sub['Task_Name'] == task_name]

        wide = (
            sub.groupby(['Group', 'Participant', 'Band'])['Power']
            .mean()
            .unstack('Band')
            .reset_index()
        )

        wide['Is_ADHD'] = wide['Group'].isin(['FADHD', 'MADHD']).astype(int)
        wide['Is_Female'] = wide['Group'].isin(['FADHD', 'FC']).astype(int)

        feature_cols = [
            'delta', 'theta', 'alpha', 'beta',
            'theta_beta_ratio', 'delta_beta_ratio',
            'alpha_beta_ratio', 'theta_alpha_ratio'
        ]
        for col in feature_cols:
            if col in wide.columns:
                wide[f'log_{col}'] = np.log10(wide[col])

        return wide

    return {
        'F4_EC': get_subset(electrode='F4', condition='Eyes_Closed'),
        'F4_Cog': get_subset(electrode='F4', condition='Cognitive_Challenge'),
        'O1_EC': get_subset(electrode='O1', condition='Eyes_Closed'),
        'O1_EO': get_subset(electrode='O1', condition='Eyes_Open'),
        'F4_EO_Base': get_subset(electrode='F4', task_name='EO_Baseline_1'),
    }


def format_p(p):
    """Formats p-values cleanly for presentation slides."""
    if p < 0.001:
        return f"{p:.1e}"
    return f"{p:.3f}"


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
    Left: Horizontal bar chart ranking R², Slope (b1), and exact p-values.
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
        label_txt = f" R²={row['R_squared']:.2f} | b1={row['Slope (b1)']:+.2f}\n p={p_str}{sig}"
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
        label=f"OLS Slope b1={best_row['Slope (b1)']:+.2f} (p={format_p(best_row['p_value'])})"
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
    Runs Analyses 1, 2, and 3 in either Log10 or Raw units.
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
        f'{prefix}delta': f'{scale_label} Delta Power'
    }

    # --- 1. ADHD vs Control across all 4 ratios ---
    adhd_results = [fit_ols(wide_df, 'Is_ADHD', r) for r in ratios]
    adhd_table = pd.DataFrame(adhd_results).drop(columns=['model']).sort_values('p_value')

    print(f"\n{'='*70}")
    print(f"[{scale_label.upper()}] ANALYSIS 1: ADHD vs. Control across 4 Ratios ({pretty_condition})")
    print(f"{'='*70}")
    print(adhd_table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    plot_binary_regression_panel(
        wide_df=wide_df,
        results_table=adhd_table,
        x_col='Is_ADHD',
        group_labels={0: 'Control (FC + MC)', 1: 'ADHD (FADHD + MADHD)'},
        pretty_names=pretty_names,
        main_title=f"Analysis 1 ({scale_label}): Band Ratios Predicting ADHD vs. Control ({pretty_condition})",
        filename=f"1_ADHD_ratio_comparison_{label}.png",
        output_dir=output_dir
    )

    # --- 2. Male vs Female across all 4 ratios ---
    sex_results = [fit_ols(wide_df, 'Is_Female', r) for r in ratios]
    sex_table = pd.DataFrame(sex_results).drop(columns=['model']).sort_values('p_value')

    print(f"\n{'='*70}")
    print(f"[{scale_label.upper()}] ANALYSIS 2: Female vs. Male across 4 Ratios ({pretty_condition})")
    print(f"{'='*70}")
    print(sex_table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    plot_binary_regression_panel(
        wide_df=wide_df,
        results_table=sex_table,
        x_col='Is_Female',
        group_labels={0: 'Male (MADHD + MC)', 1: 'Female (FADHD + FC)'},
        pretty_names=pretty_names,
        main_title=f"Analysis 2 ({scale_label}): Sex Differences Across Band Ratios ({pretty_condition})",
        filename=f"2_Sex_ratio_comparison_{label}.png",
        output_dir=output_dir
    )

    # --- 3. Diagnosis effect on Delta power ---
    delta_col = f'{prefix}delta'
    delta_res = fit_ols(wide_df, 'Is_ADHD', delta_col)
    delta_table = pd.DataFrame([delta_res]).drop(columns=['model'])

    print(f"\n{'='*70}")
    print(f"[{scale_label.upper()}] ANALYSIS 3: Diagnosis Effect on Delta Power ({pretty_condition})")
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
        label=f"OLS Fit: b1={delta_res['Slope (b1)']:+.2f}, R²={delta_res['R_squared']:.2f}, p={format_p(delta_res['p_value'])}"
    )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Control (FC + MC)', 'ADHD (FADHD + MADHD)'], fontsize=10, fontweight='bold')
    ax.set_xlim(-0.4, 1.4)
    ax.set_ylabel(f'{scale_label} Delta Power (0.5–4 Hz)')
    ax.set_title(f"Analysis 3 ({scale_label}): Diagnosis Effect on Frontal Delta Power ({pretty_condition})")
    ax.legend(fontsize=8.5, loc='best')
    ax.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"3_ADHD_delta_power_{label}.png"), dpi=150)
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
    print(f"Overall R² = {overall['R_squared']:.4f} | p = {format_p(overall['p_value'])}")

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
        label=f"Overall Fit: b1={overall['Slope (b1)']:.2f}, R²={overall['R_squared']:.2f}, p={format_p(overall['p_value'])}"
    )

    if split_by_adhd:
        for is_adhd, lbl, col in [(1, 'ADHD Fit', '#b22222'), (0, 'Control Fit', '#104e8b')]:
            sub_diag = df[df['Is_ADHD'] == is_adhd]
            res = fit_ols(sub_diag, x_col, y_col)
            xg = np.linspace(sub_diag[x_col].min(), sub_diag[x_col].max(), 100)
            yg = res['Intercept (b0)'] + res['Slope (b1)'] * xg
            ax.plot(
                xg, yg, color=col, linewidth=2.2,
                label=f"{lbl}: b1={res['Slope (b1)']:.2f}, R²={res['R_squared']:.2f}, p={format_p(res['p_value'])}"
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
    """Runs the full suite of analyses in either Log10 or Raw units."""
    os.makedirs(output_dir, exist_ok=True)
    prefix = 'log_' if use_log else ''
    scale_label = 'Log10' if use_log else 'Raw'

    # PART 1: Group & Sex Comparisons (Analyses 1, 2, 3)
    run_group_comparisons(
        data['F4_EC'], label='F4_Eyes_Closed',
        pretty_condition='F4 | Eyes Closed', output_dir=output_dir, use_log=use_log
    )
    run_group_comparisons(
        data['F4_Cog'], label='F4_Cognitive_Challenge',
        pretty_condition='F4 | Cognitive Challenge', output_dir=output_dir, use_log=use_log
    )

    # PART 2: Continuous Predictor -> Outcome Hypotheses (Analyses 4, 5, 6)
    plot_continuous_regression(
        data['F4_EC'],
        x_col=f'{prefix}theta',
        y_col=f'{prefix}beta',
        x_label=f'{scale_label} Frontal Theta Power (Predictor, 4–8 Hz)',
        y_label=f'{scale_label} Frontal Beta Power (Outcome, 13–30 Hz)',
        title=f'Analysis 4a ({scale_label}): Frontal Theta Predicting Beta Power (F4 | Eyes Closed)',
        filename='4a_theta_predicting_beta_F4_EC.png',
        output_dir=output_dir,
        split_by_adhd=True
    )
    plot_continuous_regression(
        data['F4_Cog'],
        x_col=f'{prefix}theta',
        y_col=f'{prefix}beta',
        x_label=f'{scale_label} Frontal Theta Power (Predictor, 4–8 Hz)',
        y_label=f'{scale_label} Frontal Beta Power (Outcome, 13–30 Hz)',
        title=f'Analysis 4b ({scale_label}): Frontal Theta Predicting Beta Power (F4 | Cognitive Challenge)',
        filename='4b_theta_predicting_beta_F4_Cog.png',
        output_dir=output_dir,
        split_by_adhd=True
    )

    alpha_col = f'{prefix}alpha'
    alpha_react_df = pd.merge(
        data['O1_EC'][['Group', 'Participant', 'Is_ADHD', alpha_col]],
        data['O1_EO'][['Group', 'Participant', alpha_col]],
        on=['Group', 'Participant'],
        suffixes=('_EC', '_EO')
    )
    plot_continuous_regression(
        alpha_react_df,
        x_col=f'{alpha_col}_EC',
        y_col=f'{alpha_col}_EO',
        x_label=f'{scale_label} Occipital Alpha Power — Eyes Closed (Predictor)',
        y_label=f'{scale_label} Occipital Alpha Power — Eyes Open (Outcome)',
        title=f'Analysis 5 ({scale_label}): Occipital Alpha Reactivity — Eyes Closed Predicting Eyes Open (O1)',
        filename='5_alpha_reactivity_O1.png',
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
        title=f'Analysis 6a ({scale_label}): Baseline TBR Predicting Cognitive Challenge TBR (F4)',
        filename='6a_baseline_to_task_TBR_F4.png',
        output_dir=output_dir,
        split_by_adhd=True
    )
    plot_continuous_regression(
        rest_to_task_df,
        x_col=f'{beta_col}_Baseline',
        y_col=f'{beta_col}_CogChallenge',
        x_label=f'{scale_label} Baseline Beta Power — Eyes Open (Predictor)',
        y_label=f'{scale_label} Task Beta Power — Cognitive Challenge (Outcome)',
        title=f'Analysis 6b ({scale_label}): Baseline Beta Predicting Cognitive Challenge Beta (F4)',
        filename='6b_baseline_to_task_Beta_F4.png',
        output_dir=output_dir,
        split_by_adhd=True
    )


def main():
    data = prepare_wide_data('extracted_band_powers.csv')

    # 1. Keep your Log10 plots in 'regression_plots/'
    run_all_regressions(data, use_log=True, output_dir='regression_plots')

    # 2. Generate Raw (unlogged) plots in 'regression_plots_raw/' for side-by-side comparison
    run_all_regressions(data, use_log=False, output_dir='regression_plots_raw')

    print("\nDone! Compare 'regression_plots/' (Log10) vs. 'regression_plots_raw/' (Raw).")


if __name__ == '__main__':
    main()