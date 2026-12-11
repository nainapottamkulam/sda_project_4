import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.stats import gaussian_kde

from calculate_power import get_band_power

# Exact metadata for each of the 11 cells (0-indexed)
TASK_METADATA = {
    0:  {'Task_Name': 'EO_Baseline_1',  'Condition': 'Eyes_Open',           'Channels': ['Cz', 'F4']},
    1:  {'Task_Name': 'EC_1',           'Condition': 'Eyes_Closed',         'Channels': ['Cz', 'F4']},
    2:  {'Task_Name': 'EO_1',           'Condition': 'Eyes_Open',           'Channels': ['Cz', 'F4']},
    3:  {'Task_Name': 'Cog_Challenge',  'Condition': 'Cognitive_Challenge', 'Channels': ['Cz', 'F4']},
    4:  {'Task_Name': 'Omni_Baseline',  'Condition': 'Omni_Baseline',       'Channels': ['Cz', 'F4']},
    5:  {'Task_Name': 'Omni_Assess',    'Condition': 'Omni_Assessment',     'Channels': ['Cz', 'F4']},
    6:  {'Task_Name': 'EO_Baseline_2',  'Condition': 'Eyes_Open',           'Channels': ['O1', 'F4']},
    7:  {'Task_Name': 'EC_2',           'Condition': 'Eyes_Closed',         'Channels': ['O1', 'F4']},
    8:  {'Task_Name': 'EO_2',           'Condition': 'Eyes_Open',           'Channels': ['O1', 'F4']},
    9:  {'Task_Name': 'EC_3',           'Condition': 'Eyes_Closed',         'Channels': ['F3', 'F4']},
    10: {'Task_Name': 'EC_4',           'Condition': 'Eyes_Closed',         'Channels': ['Fz', 'F4']},
}


def load_eeg_data(data_dir=r'data\EEG'):
    """Loads the .mat files and removes the corrupted participant from FADHD."""
    FADHD = loadmat(rf'{data_dir}\FADHD.mat')['FADHD'][0]
    MADHD = loadmat(rf'{data_dir}\MADHD.mat')['MADHD'][0]
    FC = loadmat(rf'{data_dir}\FC.mat')['FC'][0]
    MC = loadmat(rf'{data_dir}\MC.mat')['MC'][0]

    # Exclude corrupted participant
    FADHD = [np.delete(task, 6, axis=0) for task in FADHD]

    return {'FADHD': FADHD, 'MADHD': MADHD, 'FC': FC, 'MC': MC}


def extract_band_powers(groups, fs=256, save_path='extracted_band_powers.csv'):
    """Extracts band powers labeled with the exact Electrode (Cz, F4, O1, F3, Fz) and Condition."""
    records = []

    for group_name, group_data in groups.items():
        for task_idx, task_data in enumerate(group_data):
            meta = TASK_METADATA[task_idx]
            channels = meta['Channels']

            for subj_idx in range(task_data.shape[0]):
                eeg_signal = task_data[subj_idx]
                channel_dict = get_band_power(eeg_signal, fs)

                # Map Channel_1 -> channels[0] and Channel_2 -> channels[1]
                for ch_idx, ch_key in enumerate(['Channel_1', 'Channel_2']):
                    electrode = channels[ch_idx]
                    band_dict = channel_dict[ch_key]

                    for band, power_val in band_dict.items():
                        records.append({
                            'Group': group_name,
                            'Task_Index': task_idx + 1,
                            'Task_Name': meta['Task_Name'],
                            'Condition': meta['Condition'],
                            'Electrode': electrode,
                            'Participant': subj_idx,
                            'Band': band,
                            'Power': power_val
                        })

    df = pd.DataFrame(records)
    if save_path:
        df.to_csv(save_path, index=False)

    return df


def plot_condition_distributions(
    df,
    electrode='F4',
    conditions=('Eyes_Open', 'Eyes_Closed', 'Cognitive_Challenge'),
    output_dir='plots_summary',
    use_log_x=True
):
    """
    Averages repeated tasks within each Condition per participant for a chosen Electrode,
    then plots clean KDE probability density curves with individual participant rug marks
    for all bands per Group and Condition.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Filter to selected electrode and conditions
    sub_df = df[(df['Electrode'] == electrode) & (df['Condition'].isin(conditions))]

    # Average across repeated tasks (e.g. all Eyes_Open cells) per Participant
    agg_df = (
        sub_df
        .groupby(['Group', 'Condition', 'Participant', 'Band'], as_index=False)['Power']
        .mean()
    )

    bands = ['delta', 'theta', 'alpha', 'beta']
    colors = {'delta': '#1f77b4', 'theta': '#ff7f0e', 'alpha': '#2ca02c', 'beta': '#d62728'}

    grouped = agg_df.groupby(['Group', 'Condition'])

    for (group, condition), subset in grouped:
        fig, ax = plt.subplots(figsize=(8, 5))

        all_vals = subset[subset['Band'].isin(bands)]['Power'].values
        all_vals = all_vals[all_vals > 0]

        if use_log_x:
            x_grid = np.logspace(np.log10(all_vals.min()), np.log10(all_vals.max()), 200)
        else:
            x_grid = np.linspace(all_vals.min(), all_vals.max(), 200)

        for band in bands:
            vals = subset[subset['Band'] == band]['Power'].values
            vals = vals[vals > 0]

            if len(vals) > 2:
                if use_log_x:
                    kde = gaussian_kde(np.log10(vals))
                    y_grid = kde(np.log10(x_grid))
                else:
                    kde = gaussian_kde(vals)
                    y_grid = kde(x_grid)

                ax.plot(
                    x_grid,
                    y_grid,
                    color=colors[band],
                    linewidth=2.5,
                    label=f'{band.capitalize()} (n={len(vals)})'
                )
                ax.fill_between(x_grid, y_grid, color=colors[band], alpha=0.15)

            # Mark each actual participant along the bottom axis
            ax.plot(
                vals,
                np.zeros_like(vals),
                '|',
                color=colors[band],
                markersize=12,
                markeredgewidth=1.5
            )

        if use_log_x:
            ax.set_xscale('log')
            ax.set_xlabel('Mean Band Power (log scale)')
        else:
            ax.set_xlabel('Mean Band Power')

        ax.set_ylabel('Probability Density')
        ax.set_ylim(bottom=0)
        ax.set_title(f'{group} | {condition.replace("_", " ")} | Electrode {electrode}')
        ax.legend(title='Frequency Band')
        ax.grid(True, which='both', linestyle='--', alpha=0.4)

        plt.tight_layout()
        filename = f'{group}_{condition}_{electrode}.png'
        plt.savefig(os.path.join(output_dir, filename), dpi=150)
        plt.close(fig)

    print(f"Saved {len(grouped)} summary plots to '{output_dir}/'.")


def main():
    groups = load_eeg_data()
    df = extract_band_powers(groups, fs=256)

    # Generate 12 clean plots for F4 (present in every cell) across your 3 main conditions
    plot_condition_distributions(
        df,
        electrode='F4',
        conditions=('Eyes_Open', 'Eyes_Closed', 'Cognitive_Challenge'),
        output_dir='plots_summary',
        use_log_x=True
    )

    # Optional: Also generate Eyes Open vs Eyes Closed for O1 (occipital alpha reactivity)
    plot_condition_distributions(
        df,
        electrode='O1',
        conditions=('Eyes_Open', 'Eyes_Closed'),
        output_dir='plots_summary',
        use_log_x=True
    )


if __name__ == '__main__':
    main()