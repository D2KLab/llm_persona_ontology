"""Descriptive YAML complexity metrics and score profiles; no model calls."""

import csv

import numpy as np


def key_metrics(value):
    """Count mapping entries recursively, including mappings nested inside lists."""
    def walk(node):
        if isinstance(node, dict):
            children = [walk(v) for v in node.values()]
            return (len(node) + sum(c[0] for c in children),
                    sum(len(str(k).split()) for k in node) + sum(c[1] for c in children))
        if isinstance(node, list):
            children = [walk(v) for v in node]
            return sum(c[0] for c in children), sum(c[1] for c in children)
        return 0, 0

    def words(node):
        if isinstance(node, dict):
            return sum(words(v) for v in node.values())
        if isinstance(node, list):
            return sum(words(v) for v in node)
        return 0 if node is None else len(str(node).split())

    count, key_words = walk(value)
    return dict(yaml_key_count=count,
                yaml_top_level_keys=len(value) if isinstance(value, dict) else 0,
                yaml_key_words=key_words, yaml_words_with_keys=words(value) + key_words)


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def complexity_clusters(values):
    """Exact 1D k-means (SSE), k=2..5; choose by silhouette, ties prefer lower k.

    Equal key counts never split. Each cluster needs >= max(5, ceil(5% N))
    personas. With insufficient variation/sample size return one descriptive group.
    """
    x = np.asarray(values, dtype=float)
    order = np.argsort(x, kind='stable')
    sorted_x = x[order]
    n = len(x)
    if not n:
        return np.array([], dtype=int), []
    minimum = max(5, int(np.ceil(.05 * n)))
    sums = np.r_[0., np.cumsum(sorted_x)]
    squares = np.r_[0., np.cumsum(sorted_x ** 2)]
    dp = np.full((6, n + 1), np.inf)
    back = np.full((6, n + 1), -1, dtype=int)
    dp[0, 0] = 0
    boundaries = np.r_[0, np.flatnonzero(np.diff(sorted_x)) + 1, n]
    distances = abs(x[:, None] - x[None, :])
    best_score, best_labels, candidates = -np.inf, np.zeros(n, dtype=int), []
    for k in range(1, 6):
        for end in boundaries[1:]:
            starts = boundaries[(boundaries <= end - minimum) & (boundaries >= (k - 1) * minimum)]
            if not len(starts):
                continue
            costs = dp[k - 1, starts] + squares[end] - squares[starts] - (sums[end] - sums[starts]) ** 2 / (end - starts)
            index = np.argmin(costs)
            dp[k, end], back[k, end] = costs[index], starts[index]
        if k < 2 or not np.isfinite(dp[k, n]):
            continue
        labels = np.zeros(n, dtype=int)
        end = n
        for group in range(k - 1, -1, -1):
            start = back[group + 1, end]
            labels[order[start:end]] = group
            end = start
        silhouettes = np.zeros(n)
        for i in range(n):
            own = labels == labels[i]
            a = distances[i, own].sum() / (own.sum() - 1)
            b = min(distances[i, labels == other].mean() for other in range(k) if other != labels[i])
            silhouettes[i] = (b - a) / max(a, b) if max(a, b) else 0
        score = float(silhouettes.mean())
        candidates.append(dict(k=k, silhouette=score, within_cluster_sse=float(max(0, dp[k, n])),
                               minimum_cluster_n=minimum))
        if score > best_score:
            best_score, best_labels = score, labels.copy()
    return best_labels, candidates


def profile(cols, use, rng, ci_mean):
    delta = cols['yaml_minus_txt'][use]
    low, high = ci_mean(delta, rng)
    difference = float(delta.mean())
    return dict(n=int(use.sum()), txt_mean=float(cols['txt_score'][use].mean()),
                yaml_mean=float(cols['yaml_score'][use].mean()), difference_mean=difference,
                difference_ci_low=low, difference_ci_high=high,
                higher_mean_format='YAML' if difference > 1e-9 else 'TXT' if difference < -1e-9 else 'tie',
                ci_supported_format='YAML' if low > 0 else 'TXT' if high < 0 else 'inconclusive',
                yaml_wins=int((delta > 1e-9).sum()), txt_wins=int((delta < -1e-9).sum()),
                ties=int((abs(delta) <= 1e-9).sum()))


def complexity_analysis(output, rows, cols, rng, ci_mean, correlation):
    x = cols['yaml_key_count']
    lines = ['', 'YAML KEY COMPLEXITY ASSOCIATIONS (same paired personas)']
    associations = []
    for outcome in ['txt_score', 'yaml_score', 'yaml_minus_txt']:
        r, rho = correlation(x, cols[outcome])
        associations.append(dict(complexity='yaml_key_count', outcome=outcome, n=len(x), pearson_r=r, spearman_rho=rho))
        f = lambda v: 'N/A' if v is None else f'{v:.4f}'
        lines.append(f"Key count vs {outcome}: Pearson r={f(r)}, Spearman rho={f(rho)}")
    write_csv(output / 'complexity_correlations.csv', associations)
    bins = np.searchsorted(np.unique(np.quantile(x, [.25, .5, .75])), x, side='right')
    groups = []
    for group in sorted(set(bins)):
        use = bins == group
        groups.append(dict(quartile=int(group + 1), min_keys=int(x[use].min()), max_keys=int(x[use].max()),
                           **profile(cols, use, rng, ci_mean)))
    write_csv(output / 'comparison_by_complexity.csv', groups)
    lines += ['', 'FORMAT WITH HIGHER MEAN SCORE BY COMPLEXITY',
              'Quartiles use empirical key-count cutpoints; ties stay together; empty bins omitted.',
              'Higher sample mean is descriptive; CI support requires the paired difference interval to exclude zero.']
    for g in groups:
        lines.append(f"Q{g['quartile']} ({g['min_keys']}–{g['max_keys']} keys), N={g['n']}: "
                     f"TXT={g['txt_mean']:.6f}, YAML={g['yaml_mean']:.6f}; higher mean={g['higher_mean_format']}; "
                     f"difference={g['difference_mean']:+.6f}, 95% CI [{g['difference_ci_low']:+.6f}, {g['difference_ci_high']:+.6f}]; "
                     f"CI support={g['ci_supported_format']}")
    labels, candidates = complexity_clusters(x)
    write_csv(output / 'complexity_cluster_candidates.csv', candidates)
    assignments = [dict(persona=row['persona'], cluster=int(label + 1), yaml_key_count=int(count),
                        txt_score=row['txt_score'], yaml_score=row['yaml_score'], yaml_minus_txt=row['yaml_minus_txt'])
                   for row, label, count in zip(rows, labels, x)]
    write_csv(output / 'complexity_cluster_assignments.csv', assignments)
    summaries = []
    for label in sorted(set(labels)):
        use = labels == label
        summaries.append(dict(cluster=int(label + 1), min_keys=int(x[use].min()), max_keys=int(x[use].max()),
                              mean_keys=float(x[use].mean()), **profile(cols, use, rng, ci_mean)))
    write_csv(output / 'complexity_clusters.csv', summaries)
    lines += ['', 'EXPLORATORY COMPLEXITY CLUSTERS',
              'Exact one-dimensional k-means on key count only; scores excluded from clustering.',
              'Candidates k=2..5; select highest mean silhouette (ties prefer fewer clusters).',
              'Each cluster requires max(5, ceil(5% N)) personas; equal key counts never split.',
              'These are exploratory partitions, not evidence of natural persona types or validated predictive rules.',
              'Discrete key counts can favor more clusters; the k=5 search limit may constrain the selected partition.',
              'Group intervals are pointwise and unadjusted for multiple comparisons; no held-out validation.']
    if candidates:
        selected = max(candidates, key=lambda c: c['silhouette'])
        lines.append(f"Selected k={selected['k']}, silhouette={selected['silhouette']:.4f}")
    else:
        lines.append('Insufficient sample size or distinct key counts for clustering; one descriptive group.')
    for g in summaries:
        lines.append(f"Cluster {g['cluster']}: {g['min_keys']}–{g['max_keys']} keys, N={g['n']}; "
                     f"TXT={g['txt_mean']:.6f}, YAML={g['yaml_mean']:.6f}; "
                     f"difference={g['difference_mean']:+.6f}; CI support={g['ci_supported_format']}")
    plot_complexity(output, cols, labels, groups)
    return lines


def plot_complexity(output, cols, labels, groups):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), layout='constrained')
    x = cols['yaml_key_count']
    for mode, color in [('txt', '#377EB8'), ('yaml', '#159875')]:
        axes[0].scatter(x, cols[f'{mode}_score'], alpha=.3, s=14, color=color, label=mode.upper())
    axes[0].set(xlabel='YAML mapping keys', ylabel='Overall score', title='Complexity vs scores')
    axes[0].legend()
    y = np.array([g['difference_mean'] for g in groups])
    bounds = np.array([[g['difference_ci_low'], g['difference_ci_high']] for g in groups])
    axes[1].errorbar(range(len(y)), y, yerr=np.maximum(0, [y - bounds[:, 0], bounds[:, 1] - y]), fmt='o', capsize=5)
    axes[1].axhline(0, color='gray', lw=1)
    axes[1].set(xticks=range(len(y)), xticklabels=[f"{g['min_keys']}–{g['max_keys']}\nn={g['n']}" for g in groups],
                xlabel='Key-count quartile', ylabel='Mean YAML − TXT score', title='Format comparison · 95% bootstrap CI')
    for label in sorted(set(labels)):
        use = labels == label
        axes[2].scatter(x[use], cols['yaml_minus_txt'][use], s=18, alpha=.5, label=f'Cluster {label + 1} (n={use.sum()})')
    axes[2].axhline(0, color='gray', lw=1)
    axes[2].set(xlabel='YAML mapping keys', ylabel='YAML − TXT score', title='Complexity clusters and score profiles')
    axes[2].legend(fontsize=8)
    fig.savefig(output / '06_complexity_analysis.png', dpi=180)
    plt.close(fig)
