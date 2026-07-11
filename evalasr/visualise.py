"""
Visualisation module for evalasr output directories.

Usage:
    python -m evalasr.visualise <output_dir> [min_entity_freq] [window_divisor] [sigma_threshold]

Reads evaluation_summary.csv and evaluation_per_utt.csv from <output_dir>
and writes PNG plots (and semdist_outliers.json) to <output_dir>/plots/.
"""

import json
import os
import sys


def _load_summary(output_dir):
    import pandas as pd
    path = os.path.join(output_dir, 'evaluation_summary.csv')
    return pd.read_csv(path).iloc[0].to_dict()


def _load_per_utt(output_dir):
    import pandas as pd
    path = os.path.join(output_dir, 'evaluation_per_utt.csv')
    return pd.read_csv(path)


def _load_entity_stats(output_dir):
    """Parse entities.txt → list of {entity, correct, total} dicts."""
    path = os.path.join(output_dir, 'entities.txt')
    entities = []
    with open(path) as fh:
        for line in fh:
            parts = line.strip().split('\t')
            if len(parts) != 3:
                continue
            entity, _, ratio_str = parts
            try:
                correct, total = ratio_str.split('/')
                entities.append({
                    'entity': entity,
                    'correct': int(correct),
                    'total': int(total),
                })
            except (ValueError, AttributeError):
                continue
    return entities


def _bar_chart(ax, labels, values, title, color):
    bars = ax.bar(labels, values, color=color, width=0.5, edgecolor='white', linewidth=0.8)
    ax.set_title(title, fontsize=13, fontweight='bold', pad=12)
    ax.set_ylabel('%', fontsize=11)
    ax.set_ylim(0, max(values) * 1.25)
    ax.yaxis.grid(True, linestyle='--', alpha=0.6)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(values) * 0.02,
            f'{val:.1f}',
            ha='center', va='bottom', fontsize=11, fontweight='bold',
        )


def create_plots(output_dir, min_entity_freq=3, window_divisor=20, sigma_threshold=1.5):
    """Create bar-plot PNGs from evaluation_summary.csv in output_dir.

    Args:
        min_entity_freq: Minimum entity occurrences for the recall curve. Default 3.
        window_divisor: Rolling mean window = n_utts // window_divisor. Default 20.
        sigma_threshold: Outliers are utterances whose residual (semdist - predicted_semdist)
            exceeds sigma_threshold * std(residuals). Default 1.5.
    """
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        raise RuntimeError('matplotlib is not installed. Run: pip install matplotlib')

    import numpy as np

    summary = _load_summary(output_dir)
    plots_dir = os.path.join(output_dir, 'plots')
    os.makedirs(plots_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Plot 1: WER, MER, WIL
    # ------------------------------------------------------------------
    cols1 = [('WER', 'wer'), ('MER', 'mer'), ('WIL', 'wil')]
    vals1 = [summary.get(k) for _, k in cols1]
    if all(v is not None and str(v) != 'nan' for v in vals1):
        fig, ax = plt.subplots(figsize=(8, 5))
        _bar_chart(ax, [l for l, _ in cols1], [float(v) for v in vals1],
                   'Basic Error Metrics', color='#4C72B0')
        fig.tight_layout()
        fig.savefig(os.path.join(plots_dir, 'metrics_comparison.png'), dpi=150)
        plt.close(fig)

    # ------------------------------------------------------------------
    # Plot 2: WER, Entity WER, Non-Entity WER
    # ------------------------------------------------------------------
    cols2 = [('WER', 'wer'), ('Entity WER', 'entity_wer'), ('Non-Entity WER', 'non_entity_wer')]
    vals2 = [summary.get(k) for _, k in cols2]
    if all(v is not None and str(v) != 'nan' for v in vals2):
        fig, ax = plt.subplots(figsize=(7, 5))
        _bar_chart(ax, [l for l, _ in cols2], [float(v) for v in vals2],
                   'WER vs Entity WER', color='#DD8452')
        fig.tight_layout()
        fig.savefig(os.path.join(plots_dir, 'entity_wer_vs_wer.png'), dpi=150)
        plt.close(fig)

    # ------------------------------------------------------------------
    # Plot 3: Entity Recall, Precision, F1
    # ------------------------------------------------------------------
    cols3 = [('Entity Recall', 'entity_recall'), ('Entity Precision', 'entity_precision'),
             ('Entity F1', 'entity_f1')]
    vals3 = [summary.get(k) for _, k in cols3]
    if all(v is not None and str(v) != 'nan' for v in vals3):
        fig, ax = plt.subplots(figsize=(7, 5))
        _bar_chart(ax, [l for l, _ in cols3], [float(v) for v in vals3],
                   'Entity Recall, Precision & F1', color='#55A868')
        fig.tight_layout()
        fig.savefig(os.path.join(plots_dir, 'entity_scores.png'), dpi=150)
        plt.close(fig)

    # ------------------------------------------------------------------
    # Plot 4: SemDist vs WER scatter + HuberRegressor outlier JSON
    # ------------------------------------------------------------------
    df = _load_per_utt(output_dir)
    df_sem = df[['utt_id', 'ref', 'hyp', 'wer', 'semdist']].dropna()

    if not df_sem.empty:
        from sklearn.linear_model import HuberRegressor

        X = df_sem[['wer']].values
        y = df_sem['semdist'].values

        huber = HuberRegressor()
        huber.fit(X, y)

        df_sem = df_sem.copy()
        df_sem['predicted_semdist'] = huber.predict(X)
        df_sem['residual'] = df_sem['semdist'] - df_sem['predicted_semdist']

        sigma = df_sem['residual'].std()
        threshold = sigma_threshold * sigma

        def _classify(row):
            if abs(row['residual']) <= threshold:
                return 'normal'
            return 'low_wer_high_semdist' if row['residual'] > 0 else 'high_wer_low_semdist'

        df_sem['category'] = df_sem.apply(_classify, axis=1)

        def _to_records(subset):
            return [
                {
                    'utt_id': r['utt_id'],
                    'ref': r['ref'],
                    'hyp': r['hyp'],
                    'wer': round(float(r['wer']), 2),
                    'semdist': round(float(r['semdist']), 4),
                    'predicted_semdist': round(float(r['predicted_semdist']), 4),
                    'residual': round(float(r['residual']), 4),
                }
                for _, r in subset.iterrows()
            ]

        outliers_json = {
            'method': 'HuberRegressor residuals',
            'sigma_threshold': sigma_threshold,
            'residual_std': round(float(sigma), 6),
            'threshold': round(float(threshold), 6),
            'high_wer_low_semdist': _to_records(
                df_sem[df_sem['category'] == 'high_wer_low_semdist']
                .sort_values('residual')
            ),
            'low_wer_high_semdist': _to_records(
                df_sem[df_sem['category'] == 'low_wer_high_semdist']
                .sort_values('residual', ascending=False)
            ),
        }
        with open(os.path.join(output_dir, 'semdist_outliers.json'), 'w') as fh:
            json.dump(outliers_json, fh, indent=2)

        # scatter plot coloured by category
        colors_cat = {
            'normal': ('#4C72B0', 0.3, 6),
            'high_wer_low_semdist': ('#C44E52', 0.8, 30),
            'low_wer_high_semdist': ('#55A868', 0.8, 30),
        }
        fig, ax = plt.subplots(figsize=(8, 6))
        for cat, (color, alpha, size) in colors_cat.items():
            mask = df_sem['category'] == cat
            label = cat.replace('_', ' ') if cat != 'normal' else None
            ax.scatter(df_sem.loc[mask, 'wer'], df_sem.loc[mask, 'semdist'],
                       color=color, alpha=alpha, s=size, linewidths=0, label=label)

        # HuberRegressor fit line
        x_line = np.linspace(df_sem['wer'].min(), df_sem['wer'].max(), 200)
        ax.plot(x_line, huber.predict(x_line.reshape(-1, 1)),
                color='#333333', linewidth=1.5, linestyle='--', label='HuberRegressor fit')

        ax.set_xlabel('Word Error Rate (%)', fontsize=12)
        ax.set_ylabel('Semantic Distance', fontsize=12)
        ax.set_title('SemDist vs WER (per utterance)', fontsize=13, fontweight='bold', pad=12)
        ax.yaxis.grid(True, linestyle='--', alpha=0.5)
        ax.xaxis.grid(True, linestyle='--', alpha=0.5)
        ax.set_axisbelow(True)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.legend(fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(plots_dir, 'semdist_vs_wer.png'), dpi=150)
        plt.close(fig)

    # ------------------------------------------------------------------
    # Plot 5: Entity Recall Curve
    # ------------------------------------------------------------------
    entities_path = os.path.join(output_dir, 'entities.txt')
    if os.path.exists(entities_path):
        entities = _load_entity_stats(output_dir)
        entities = [e for e in entities if e['total'] >= min_entity_freq]
        entities = sorted(entities, key=lambda e: e['total'], reverse=True)

        cumulative_correct = 0
        cumulative_total = 0
        x_vals, y_vals, freq_vals = [], [], []
        for i, ent in enumerate(entities, 1):
            cumulative_correct += ent['correct']
            cumulative_total += ent['total']
            x_vals.append(i)
            y_vals.append(cumulative_correct / cumulative_total * 100)
            freq_vals.append(ent['total'])

        if x_vals:
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(x_vals, y_vals, color='#4C72B0', linewidth=2, zorder=3, label='Cumulative recall')
            per_recall = [e['correct'] / e['total'] * 100 for e in entities]
            sc = ax.scatter(x_vals, per_recall, c=freq_vals, cmap='YlOrRd',
                            s=18, alpha=0.7, zorder=4, label='Per-entity recall')
            plt.colorbar(sc, ax=ax, label='Entity frequency')
            ax.set_xlabel('Top-N entities (sorted by frequency, high → low)', fontsize=11)
            ax.set_ylabel('Recall (%)', fontsize=11)
            ax.set_title(f'Entity Recall Curve (min freq ≥ {min_entity_freq}, n={len(entities)} entities)',
                         fontsize=13, fontweight='bold', pad=12)
            ax.set_ylim(0, 110)
            ax.yaxis.grid(True, linestyle='--', alpha=0.5)
            ax.set_axisbelow(True)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.legend(fontsize=10)
            fig.tight_layout()
            fig.savefig(os.path.join(plots_dir, 'entity_recall_curve.png'), dpi=150)
            plt.close(fig)

    # ------------------------------------------------------------------
    # Plots 6 & 7: WER, MER, WIL per utterance (original order + WER-sorted)
    # ------------------------------------------------------------------
    metrics_temporal = [
        ('WER', 'wer',  '#4C72B0'),
        ('MER', 'mer',  '#DD8452'),
        ('WIL', 'wil',  '#C44E52'),
    ]

    def _plot_metrics_per_utt(data, title, filename):
        n = len(data)
        if n == 0:
            return
        window = max(1, n // window_divisor)
        x = np.arange(1, n + 1)
        fig, ax = plt.subplots(figsize=(12, 5))
        for label, col, color in metrics_temporal:
            y = data[col].fillna(0).values
            ax.scatter(x, y, color=color, alpha=0.3, s=6, linewidths=0)
            kernel = np.ones(window) / window
            y_smooth = np.convolve(y, kernel, mode='same')
            ax.plot(x, y_smooth, color=color, linewidth=1.8,
                    label=f'{label} (rolling mean, w={window})')
        ax.set_xlabel('Utterance index', fontsize=11)
        ax.set_ylabel('%', fontsize=11)
        ax.set_title(title, fontsize=13, fontweight='bold', pad=12)
        ax.set_xlim(1, n)
        ax.set_ylim(0, 110)
        ax.yaxis.grid(True, linestyle='--', alpha=0.5)
        ax.set_axisbelow(True)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.legend(fontsize=9, ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(plots_dir, filename), dpi=150)
        plt.close(fig)

    _plot_metrics_per_utt(df,
                          'Temporal Analysis — WER, MER, WIL per Utterance',
                          'metrics_per_utt.png')
    _plot_metrics_per_utt(df.sort_values('wer', ascending=False).reset_index(drop=True),
                          'WER, MER, WIL per Utterance (sorted by WER, high → low)',
                          'metrics_per_utt_sorted.png')

    return plots_dir


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: python -m evalasr.visualise <output_dir> [min_entity_freq] [window_divisor] [sigma_threshold]')
        sys.exit(1)
    import inspect
    _params = inspect.signature(create_plots).parameters
    min_freq  = int(sys.argv[2])   if len(sys.argv) > 2 else _params['min_entity_freq'].default
    w_div     = int(sys.argv[3])   if len(sys.argv) > 3 else _params['window_divisor'].default
    sigma_t   = float(sys.argv[4]) if len(sys.argv) > 4 else _params['sigma_threshold'].default
    plots_dir = create_plots(sys.argv[1], min_entity_freq=min_freq,
                             window_divisor=w_div, sigma_threshold=sigma_t)
    print(f'Plots saved to {plots_dir}')
