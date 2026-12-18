"""Read-only snapshot analysis of paired scores, source lengths and YAML key complexity."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import yaml

from analyze_results import collect_runs, paired_runs, build_report, make_plots, ranges
from analyze_complexity import key_metrics, complexity_analysis

HERE = Path(__file__).resolve().parent



def ci_mean(values, rng):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return [None, None]
    means = values[rng.integers(0, len(values), size=(10000, len(values)))].mean(axis=1)
    return np.quantile(means, [.025, .975]).tolist()


def ranks(values):
    values = np.asarray(values)
    return np.array([np.sum(values < v) + (np.sum(values == v) + 1) / 2 for v in values])


def correlation(x, y):
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None, None
    return float(np.corrcoef(x, y)[0, 1]), float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def format_correlation(value):
    return "N/A" if value is None else f"{value:.4f}"


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def analyze(output, source_root, results_root):
    snapshot = datetime.now(timezone.utc).isoformat()
    runs, scanned = collect_runs(results_root, 1, 500)
    pairs, mismatched = paired_runs(runs)
    if not pairs:
        raise ValueError('No compatible scored pairs available')
    rng = np.random.default_rng(20261208)
    rows = []
    changed_yaml = []
    for txt, ont in pairs:
        name = f'persona_{txt.persona}'
        txt_path = source_root / 'personas_txt' / f'{name}.txt'
        yaml_path = source_root / 'persona_yaml' / f'{name}.yaml'
        saved = json.loads(ont.path.read_text())
        reference = saved['ground_truth']
        current = yaml.safe_load(yaml_path.read_text())
        for field in ont.configuration['excluded_yaml_fields']:
            current.pop(field, None)
        if current != reference:
            changed_yaml.append(txt.persona)
        txt_words = len(txt_path.read_text().split())
        metrics = key_metrics(reference)
        if not txt_words or not metrics["yaml_words_with_keys"]:
            raise ValueError(f'Empty length for {name}')
        rows.append(dict(persona=txt.persona, txt_words=txt_words,
                         **metrics,
                         yaml_with_keys_to_txt_words=metrics["yaml_words_with_keys"] / txt_words,
                         txt_score=txt.overall, yaml_score=ont.overall,
                         yaml_minus_txt=ont.overall - txt.overall,
                         txt_source=str(txt_path), yaml_source=str(yaml_path),
                         txt_result=str(txt.path), yaml_result=str(ont.path)))
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / 'paired_personas.csv', rows)
    (output / 'overall_comparison.txt').write_text(
        build_report(runs, pairs, mismatched, results_root, snapshot, scanned))
    make_plots(pairs, output)
    cols = {key: np.array([r[key] for r in rows]) for key in
            ['txt_words', 'yaml_key_count', 'yaml_top_level_keys',
             'yaml_key_words', 'yaml_words_with_keys',
             'yaml_with_keys_to_txt_words', 'txt_score', 'yaml_score', 'yaml_minus_txt']}
    delta = cols['yaml_minus_txt']
    overall_ci = ci_mean(delta, rng)
    lines = [f'PERSONA SCORES AND LENGTH — snapshot UTC {snapshot}',
             f'Compatible latest scored pairs: {len(pairs)}/500.',
             'Only these same paired personas are used in every table and plot.',
             'Length = whitespace-separated words, not model tokens.',
             'TXT: current source description. Historical TXT content is not saved in result.json.',
             'YAML: saved ground_truth (the injected reference), including all key names and scalar values.',
             'YAML words with keys = scalar value words + whitespace-separated key-name words.',
             'List markers, YAML punctuation and null values excluded; repetitions retained.',
             'CamelCase key names count as one word; repeated mapping keys count at every occurrence.',
             'Complexity = recursive mapping key count in saved ground_truth after field exclusions.',
             f'Current YAML differing from the saved reference after field exclusions: {ranges(changed_yaml)}.',
             'Quartiles use empirical 25/50/75% word-count cutpoints; ties stay together (unequal N).',
             'Intervals: 95% percentile bootstrap of persona means, 10,000 resamples, seed 20261208.',
             'Intervals describe persona sampling uncertainty, not repeated-model-run uncertainty.',
             '', 'OVERALL COMPARISON']
    for mode in ['txt', 'yaml']:
        a = cols[f'{mode}_score']
        lines.append(f'{mode.upper()}: N={len(a)}, mean={a.mean():.6f}, SD={a.std(ddof=1):.6f}, median={np.median(a):.6f}')
    lines += [f'Paired YAML minus TXT: mean={delta.mean():+.6f}; 95% CI [{overall_ci[0]:+.6f}, {overall_ci[1]:+.6f}]',
              f'YAML higher={int((delta > 1e-9).sum())}; TXT higher={int((delta < -1e-9).sum())}; ties={int((abs(delta) <= 1e-9).sum())}',
              '', 'LENGTH DISTRIBUTIONS']
    for key in ['txt_words', 'yaml_words_with_keys', 'yaml_key_count',
                'yaml_top_level_keys', 'yaml_with_keys_to_txt_words']:
        x = cols[key]
        lines.append(f'{key}: mean={x.mean():.3f}, SD={x.std(ddof=1):.3f}, median={np.median(x):.3f}, range={x.min():.3f}–{x.max():.3f}')
    grouped = []
    for basis in ['txt_words', 'yaml_words_with_keys']:
        x = cols[basis]
        cutpoints = np.unique(np.quantile(x, [.25, .5, .75]))
        bins = np.searchsorted(cutpoints, x, side='right')
        for group in sorted(set(bins)):
            use = bins == group
            lo, hi = ci_mean(delta[use], rng)
            grouped.append(dict(length_basis=basis, quartile=int(group + 1),
                                min_words=int(x[use].min()), max_words=int(x[use].max()), n=int(use.sum()),
                                txt_mean=float(cols['txt_score'][use].mean()),
                                yaml_mean=float(cols['yaml_score'][use].mean()),
                                difference_mean=float(delta[use].mean()), difference_ci_low=lo, difference_ci_high=hi,
                                txt_sd=float(cols['txt_score'][use].std(ddof=1)) if use.sum()>1 else None,
                                yaml_sd=float(cols['yaml_score'][use].std(ddof=1)) if use.sum()>1 else None))
    write_csv(output / 'comparison_by_length.csv', grouped)
    lines += ['', 'COMPARISON BY LENGTH (YAML minus TXT)']
    for r in grouped:
        lines.append(f"{r['length_basis']} Q{r['quartile']} ({r['min_words']}–{r['max_words']} words): N={r['n']}, TXT={r['txt_mean']:.6f}, YAML={r['yaml_mean']:.6f}, difference={r['difference_mean']:+.6f}, CI=[{r['difference_ci_low']:+.6f}, {r['difference_ci_high']:+.6f}]")
    correlations = []
    for xkey, ykey in [('txt_words', 'txt_score'),
                       ('txt_words', 'yaml_minus_txt'),
                       ('yaml_words_with_keys', 'yaml_score'),
                       ('yaml_words_with_keys', 'yaml_minus_txt'),
                       ('yaml_with_keys_to_txt_words', 'yaml_minus_txt')]:
        pearson, spearman = correlation(cols[xkey], cols[ykey])
        correlations.append(dict(length=xkey, outcome=ykey, n=len(rows), pearson_r=pearson, spearman_rho=spearman))
    write_csv(output / 'length_correlations.csv', correlations)
    lines += ['', 'LENGTH ASSOCIATIONS (descriptive; no causal adjustment)']
    for r in correlations:
        lines.append(f"{r['length']} vs {r['outcome']}: Pearson r={format_correlation(r['pearson_r'])}, Spearman rho={format_correlation(r['spearman_rho'])}")
    lines += complexity_analysis(output, rows, cols, rng, ci_mean, correlation)
    lines += ['', 'LIMITATIONS',
              'TXT and YAML scores average different reference fields and can use different interview questions.',
              'Length is observational and can reflect repetition, extraction detail, schema size or persona content.',
              'The TXT length range is restricted by the original near-mean source selection.',
              'Latest failed/missing results are excluded, even when older successful results exist.',
              'These comparisons do not isolate a causal effect of format or length.']
    (output / 'length_analysis.txt').write_text('\n'.join(lines) + '\n')
    (output / 'snapshot.json').write_text(json.dumps(dict(snapshot_utc=snapshot, paired_n=len(rows),
          failed=[dict(persona=r.persona, mode=r.mode, error=r.error, path=str(r.path)) for r in runs if r.overall is None],
          missing={m: sorted(set(range(1,501))-{r.persona for r in runs if r.mode==m}) for m in ['txt','yaml']},
          mismatched=mismatched, yaml_reference_source_mismatch=changed_yaml), indent=2))
    plot_lengths(output, cols, grouped)
    print('\n'.join(lines))
    print(f'\nSaved analysis: {output}')


def plot_lengths(output, cols, groups):
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    colors = ['#377EB8', '#159875']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
    for ax, basis, title in zip(axes, ['txt_words', 'yaml_words_with_keys'], ['TXT description length', 'YAML length including keys']):
        selected = [r for r in groups if r['length_basis'] == basis]
        labels = [f"Q{r['quartile']}\n{r['min_words']}–{r['max_words']}\nn={r['n']}" for r in selected]
        ax.axhline(0, color='gray', lw=1)
        y = np.array([r['difference_mean'] for r in selected])
        bounds = np.array([[r['difference_ci_low'], r['difference_ci_high']] for r in selected])
        ax.errorbar(range(len(y)), y, yerr=np.maximum(0, np.array([y-bounds[:,0], bounds[:,1]-y])), fmt='o', capsize=5, color=colors[1])
        ax.set(xticks=range(len(y)), xticklabels=labels, title=title, ylabel='Mean score difference (YAML − TXT)', xlabel='Word-count quartile')
    fig.suptitle(f'Paired comparison by length · N={len(cols["txt_score"])} · 95% bootstrap intervals')
    fig.savefig(output / '03_comparison_by_length.png', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
    for ax, mode, basis, color in zip(axes, ['txt','yaml'], ['txt_words','yaml_words_with_keys'], colors):
        x,y = cols[basis],cols[f'{mode}_score']
        ax.scatter(x,y,s=14,alpha=.35,color=color)
        if len(x) > 1 and np.ptp(x) > 0:
            fit = np.polyfit(x,y,1)
            grid = np.linspace(x.min(),x.max(),100)
            ax.plot(grid,np.polyval(fit,grid),color='black',lw=1.5,label='Linear descriptive fit')
        r,rho=correlation(x,y)
        ax.set(xlabel=basis.replace('_', ' '), ylabel='Overall score', ylim=(-.02,1.02), title=f'{mode.upper()}: score vs own length\nr={format_correlation(r)}, ρ={format_correlation(rho)}')
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc='lower right')
    fig.suptitle('Scores by length · same paired personas')
    fig.savefig(output / '04_scores_by_length.png', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12,4.5), layout='constrained')
    axes[0].hist([cols['txt_words'],cols['yaml_words_with_keys']], bins=24,label=['TXT','YAML including keys'],color=colors,alpha=.65)
    axes[0].set(xlabel='Words',ylabel='Number of personas',title='Length distributions')
    axes[0].legend()
    x,y=cols['yaml_with_keys_to_txt_words'],cols['yaml_minus_txt']
    axes[1].scatter(x,y,s=14,alpha=.4,color=colors[1])
    axes[1].axhline(0,color='gray',lw=1)
    axes[1].axvline(1,color='gray',lw=1,linestyle='--')
    axes[1].set(xlabel='YAML words including keys / TXT words',ylabel='Score difference (YAML − TXT)',title='Relative length vs paired difference')
    fig.savefig(output / '05_lengths_and_relative_length.png',dpi=180)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir',type=Path,default=HERE/'outputs'/'personas')
    parser.add_argument('--source-root',type=Path,default=HERE.parent/'Persona_Ontology_Build')
    parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args()
    output=args.output_dir or HERE/'outputs'/'analysis'/('lengths_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    with tempfile.TemporaryDirectory(prefix='persona-length-plots-') as cache:
        os.environ.setdefault('MPLCONFIGDIR',cache)
        os.environ.setdefault('XDG_CACHE_HOME',cache)
        analyze(output.resolve(),args.source_root.resolve(),args.results_dir.resolve())


if __name__=='__main__':
    main()
