"""Post-hoc diagnostics only: no retraining, routing or modification of inputs.
Dependencies: pandas, numpy, matplotlib, PyYAML, pyarrow (for parquet).
Run from project root, or set --project-root explicitly.
"""
from __future__ import annotations
import argparse
import json
import textwrap
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import yaml

TITLE_SIZE = 13
LABEL_SIZE = 11
TICK_SIZE = 10
LEGEND_SIZE = 10


def read_table(path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    return pd.read_parquet(p) if p.suffix.lower() == '.parquet' else pd.read_csv(p)


def require(frame, cols, label):
    missing = set(cols) - set(frame.columns)
    if missing:
        raise ValueError(f'{label}: missing {sorted(missing)}; available: {frame.columns.tolist()}')


def token(x):
    if pd.isna(x) or str(x).strip() == '':
        return None
    s = str(x).strip()
    try:
        f = float(s)
        if np.isfinite(f) and f.is_integer():
            return str(int(f))
    except ValueError:
        pass
    return s


def save_csv(frame, path):
    frame.to_csv(path, index=False, encoding='utf-8-sig')


def save_fig(fig, base, dpi):
    fig.tight_layout()
    fig.savefig(str(base) + '.png', dpi=dpi, bbox_inches='tight')
    fig.savefig(str(base) + '.pdf', bbox_inches='tight')
    plt.close(fig)


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=TITLE_SIZE, fontweight='bold', pad=10)
    ax.set_xlabel(xlabel, fontsize=LABEL_SIZE)
    ax.set_ylabel(ylabel, fontsize=LABEL_SIZE)
    ax.tick_params(labelsize=TICK_SIZE)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=.18)
    ax.set_axisbelow(True)


def spatial(pred, target, out, dpi):
    require(pred, ['origin_zone_id', target, 'lightgbm'], 'Prediction table')
    f = pred.copy()
    f['origin_zone_id'] = f['origin_zone_id'].map(token)
    for c in [target, 'lightgbm']:
        f[c] = pd.to_numeric(f[c], errors='coerce')
    good = f['origin_zone_id'].notna() & np.isfinite(f[target]) & np.isfinite(f['lightgbm'])
    audit = {'input_prediction_rows': len(f), 'invalid_prediction_rows': int((~good).sum())}
    f = f[good].copy()
    if f.empty:
        raise ValueError('No valid prediction rows.')
    if (f[[target, 'lightgbm']] < 0).any().any():
        raise ValueError('Negative demand or prediction encountered.')
    f['residual'] = f['lightgbm'] - f[target]
    f['abs_error'] = f.residual.abs()
    f['squared_error'] = f.residual ** 2
    z = f.groupby('origin_zone_id', as_index=False).agg(
        n_cells=(target, 'size'), observed_mean=(target, 'mean'),
        predicted_mean=('lightgbm', 'mean'), mean_bias=('residual', 'mean'),
        cell_mae=('abs_error', 'mean'), cell_mse=('squared_error', 'mean'))
    z['cell_rmse'] = np.sqrt(z.pop('cell_mse'))
    z['observed_rank'] = z.observed_mean.rank(ascending=False, method='min')
    z['predicted_rank'] = z.predicted_mean.rank(ascending=False, method='min')
    z = z.sort_values('observed_mean', ascending=False)
    save_csv(z, out / 'Table_A_spatial_errors_by_zone.csv')
    # Correlations of zonal means are descriptive, distinct from cell-level metrics.
    a, b = z.observed_mean, z.predicted_mean
    corr_ok = len(z) > 1 and a.nunique() > 1 and b.nunique() > 1
    audit.update({'zones': len(z), 'cell_mae': float(f.abs_error.mean()),
                  'cell_rmse': float(np.sqrt(f.squared_error.mean())),
                  'zonal_mean_pearson': float(a.corr(b)) if corr_ok else None,
                  'zonal_mean_spearman': float(a.rank().corr(b.rank())) if corr_ok else None,
                  'scope': 'Held-out observations in existing zones; no spatial holdout or unseen-zone validation.'})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.3))
    axes[0].scatter(a, b, s=28, alpha=.8, color='#245c81')
    bound = max(float(a.max()), float(b.max()), 1e-9) * 1.05
    axes[0].plot([0, bound], [0, bound], '--', color='.5', lw=1)
    style(axes[0], '(a) Held-out mean demand by zone', 'Observed mean demand rate', 'Predicted mean demand rate')
    # Every zone shown; thinning affects tick labels only.
    zz = z.reset_index(drop=True)
    axes[1].bar(np.arange(len(zz)), zz.mean_bias, color=np.where(zz.mean_bias >= 0, '#d77f28', '#245c81'))
    step = max(1, int(np.ceil(len(zz) / 18)))
    ticks = np.arange(0, len(zz), step)
    axes[1].set_xticks(ticks, zz.origin_zone_id.iloc[ticks], rotation=60, ha='right')
    axes[1].axhline(0, color='.4', lw=.8)
    style(axes[1], '(b) Zone-level bias', 'Origin TAZ (ordered by observed mean)', 'Mean prediction minus observation')
    save_fig(fig, out / 'Figure_A_spatial_diagnostics', dpi)
    return audit


def load_zone_names(path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f'TAZ lookup not found: {p}. Set --taz-lookup to the Excel used by Figure 5.1.3.')
    frame = pd.read_excel(p)
    require(frame, ['TAZ_1270', 'NameEN'], 'TAZ lookup')
    frame['_key'] = frame['TAZ_1270'].map(token)
    frame['_name'] = frame['NameEN'].fillna('').astype(str).str.strip()
    valid = frame[frame['_key'].notna() & frame['_name'].ne('')]
    conflicts = valid.groupby('_key')['_name'].nunique()
    if (conflicts > 1).any():
        raise ValueError(f'Conflicting English names for TAZ IDs: {conflicts[conflicts > 1].index.tolist()}')
    return valid.drop_duplicates('_key').set_index('_key')['_name'].to_dict()


def joint(real, syn, cols, name, out, top, dpi, zone_names=None):
    for f, lab in [(real, 'Survey'), (syn, 'Synthetic')]:
        require(f, cols, lab)
    rr = real[cols].apply(lambda s: s.map(token))
    ss = syn[cols].apply(lambda s: s.map(token))
    rvalid, svalid = rr.notna().all(axis=1), ss.notna().all(axis=1)
    r, s = rr[rvalid], ss[svalid]
    if r.empty or s.empty:
        raise ValueError(f'{name}: no complete pairs in one dataset.')
    rc = r.groupby(cols).size().rename('survey_count')
    sc = s.groupby(cols).size().rename('synthetic_count')
    dist = pd.concat([rc, sc], axis=1).fillna(0)
    dist[['survey_count', 'synthetic_count']] = dist[['survey_count', 'synthetic_count']].astype(int)
    p, q = dist.survey_count.to_numpy() / len(r), dist.synthetic_count.to_numpy() / len(s)
    m = (p + q) / 2
    def kl(x):
        keep = x > 0
        return float(np.sum(x[keep] * np.log2(x[keep] / m[keep])))
    jsd, tv = .5 * (kl(p) + kl(q)), .5 * float(np.abs(p - q).sum())
    dist['survey_share'], dist['synthetic_share'] = p, q
    dist['difference_pp'] = (q - p) * 100
    dist = dist.reset_index().sort_values('survey_share', ascending=False)
    # Keep original ID columns for statistics; names are display-only.
    zone_names = zone_names or {}
    for col in cols:
        if col in ('origin_zone_id', 'destination_zone_id'):
            dist[col.replace('_id', '_name')] = dist[col].map(zone_names).fillna('')
    save_csv(dist, out / f'Joint_{name}_full_distribution.csv')
    chosen = dist.head(top).copy()
    other = dist.iloc[top:][['survey_share', 'synthetic_share']].sum()
    missing_names = set()
    def display_value(row, col):
        value = str(row[col])
        if col in ('origin_zone_id', 'destination_zone_id'):
            if value not in zone_names:
                missing_names.add(value)
            return zone_names.get(value, f'TAZ {value}')
        return value
    labels = []
    for _, row in chosen.iterrows():
        values = [display_value(row, c) for c in cols]
        if name == 'OD':
            origin = textwrap.fill(values[0], width=34, break_long_words=False, break_on_hyphens=False)
            destination = textwrap.fill(values[1], width=34, break_long_words=False, break_on_hyphens=False)
            labels.append(origin + '\n→ ' + destination)
        else:
            labels.append(textwrap.fill(' → '.join(values), width=44, break_long_words=False, break_on_hyphens=False))
    if missing_names:
        warnings.warn(f'{name}: missing English names for {sorted(missing_names)}; keeping TAZ IDs in labels.')
    rp, sp = chosen.survey_share.tolist(), chosen.synthetic_share.tolist()
    if len(dist) > top:
        labels.append('Other pairs'); rp.append(other.survey_share); sp.append(other.synthetic_share)
    row_height = max(.42, max(len(x.splitlines()) for x in labels) * .18)
    fig, ax = plt.subplots(figsize=(13, max(5.5, len(labels) * row_height + 1.7)))
    y = np.arange(len(labels))
    ax.barh(y - .18, np.asarray(rp)*100, height=.35, label='Held-out survey', color='#245c81')
    ax.barh(y + .18, np.asarray(sp)*100, height=.35, label='Synthetic requests', color='#d77f28')
    ax.set_yticks(y, labels); ax.invert_yaxis()
    style(ax, f'Joint distribution: {name.replace("_", " ")}', 'Share of complete pairs (%)', '')
    ax.legend(frameon=False, fontsize=LEGEND_SIZE)
    save_fig(fig, out / f'Figure_joint_{name}', dpi)
    return {'joint_distribution': name, 'variables': ' × '.join(cols),
            'survey_complete_pairs': len(r), 'synthetic_complete_pairs': len(s),
            'survey_missing_pairs': int((~rvalid).sum()), 'synthetic_missing_pairs': int((~svalid).sum()),
            'union_observed_pairs': len(dist), 'js_divergence_base2': jsd,
            'total_variation_distance': tv,
            'survey_mass_on_pairs_absent_from_synthetic': float(p[q == 0].sum()),
            'synthetic_mass_on_pairs_absent_from_survey': float(q[p == 0].sum())}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', default='configs/base.yaml')
    ap.add_argument('--project-root', default='.')
    ap.add_argument('--prediction-input')
    ap.add_argument('--survey-input')
    ap.add_argument('--candidate-dir')
    ap.add_argument('--taz-lookup', default='data/raw/Jerusalem_TAZ_Accessibility.xlsx',
                    help='Excel lookup containing TAZ_1270 and NameEN, as used in Figure 5.1.3.')
    ap.add_argument('--output-dir', default='outputs/paper_results/chapter5_1_model/additional_validation')
    ap.add_argument('--top-pairs', type=int, default=10,
                    help='Number of survey-ranked combinations displayed in each joint-distribution figure (default: 10); all remaining combinations are grouped as Other pairs.')
    ap.add_argument('--dpi', type=int, default=600)
    ap.add_argument('--day-code', type=int)
    ap.add_argument('--time-bin', type=int)
    args = ap.parse_args()
    if args.top_pairs < 1 or args.dpi < 1:
        ap.error('--top-pairs and --dpi must be positive.')
    root = Path(args.project_root).resolve()
    def path(x):
        p = Path(x); return p if p.is_absolute() else root / p
    cfg = yaml.safe_load(path(args.config).read_text(encoding='utf-8-sig'))
    paths, scenario = cfg['paths'], cfg['scenario']
    if scenario.get('gap_share_override') is not None:
        raise ValueError('Use a natural-demand config with gap_share_override: null, not quota-controlled scenarios.')
    zone_names = load_zone_names(path(args.taz_lookup))
    out = path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    day = args.day_code if args.day_code is not None else int(scenario['day_of_week_code'])
    minute = args.time_bin if args.time_bin is not None else int(scenario['departure_bin_minute'])
    prediction_path = path(args.prediction_input or str(Path(paths['metrics_dir']) / 'lightgbm_test_predictions.parquet'))
    survey_path = path(args.survey_input or paths['trips_test_routed'])
    candidate_dir = path(args.candidate_dir or paths['forecast_dir'])
    pred = read_table(prediction_path)
    pred_audit = spatial(pred, cfg['zone_panel']['target_column'], out, args.dpi)
    survey = read_table(survey_path)
    require(survey, ['survey_day_of_week_code', 'estimated_departure_bin'], 'Survey matching')
    matched = (pd.to_numeric(survey.survey_day_of_week_code, errors='coerce').eq(day)
               & pd.to_numeric(survey.estimated_departure_bin, errors='coerce').eq(minute))
    survey_n = len(survey); survey = survey[matched].copy()
    if survey.empty:
        raise ValueError(f'No held-out requests match day={day}, departure bin={minute}. Do not silently substitute all-day data.')
    files = sorted(candidate_dir.glob('forecast_scenario_*.parquet'))
    if not files:
        raise FileNotFoundError(f'No forecast_scenario_*.parquet in {candidate_dir}')
    frames = []
    for p in files:
        f = read_table(p)
        require(f, ['departure_bin'], p.name)
        if not pd.to_numeric(f.departure_bin, errors='coerce').eq(minute).all():
            raise ValueError(f'{p.name}: departure bins do not match {minute}.')
        if 'request_id' in f and f.request_id.duplicated().any():
            raise ValueError(f'Duplicate request IDs within {p.name}')
        f['_source_file'] = p.name
        frames.append(f)
    syn = pd.concat(frames, ignore_index=True)
    specs = [('origin_zone_id', 'destination_zone_id', 'OD'),
             ('destination_zone_id', 'destination_activity_type', 'destination_activity')]
    results = [joint(survey, syn, [a,b], name, out, args.top_pairs, args.dpi, zone_names=zone_names) for a,b,name in specs]
    # Optional population-spatial check; never silently substitute a different definition.
    if 'is_gap' in survey and 'is_gap' in syn and 'is_low_income' in survey and 'is_low_income' in syn:
        results.append(joint(survey, syn, ['is_gap','is_low_income'], 'gap_income', out, args.top_pairs, args.dpi))
    save_csv(pd.DataFrame(results), out / 'Table_A_joint_distribution_validation.csv')
    audit = {'prediction_input': str(prediction_path), 'survey_input': str(survey_path),
             'taz_lookup': str(path(args.taz_lookup)), 'candidate_files': [str(p) for p in files], 'matched_day_code': day, 'matched_departure_bin': minute,
             'survey_rows_before_matching': survey_n, 'survey_rows_after_matching': len(survey),
             'synthetic_rows': len(syn), 'spatial_diagnostics': pred_audit,
             'notes': ['JSD is divergence with base-2 logarithms, not square-root JS distance.',
                       'All complete joint cells on union support enter statistics; figures show top survey pairs plus Other.',
                       'Sparse samples and unreported pairs can inflate discrepancies. No significance or equivalence claim is made.',
                       'Pooled synthetic rows are descriptive, not independent observations for inference.',
                       'Spatial diagnostics do not implement spatial cross-validation or rule out circularity.',
                       'Config cannot prove provenance of pre-existing candidate files; verify they are natural unscreened pools.']}
    (out / 'validation_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(pd.DataFrame(results).to_string(index=False))
    print(f'Outputs: {out}')

if __name__ == '__main__':
    main()
