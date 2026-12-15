"""Run SAIR-HDP, its three ablations, or rebuild the recorded result tables."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import shutil
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from sair_hdp import (
    ExperimentSplit, append_csv, build_split, compute_metrics, default_config,
    discover_projects, load_project, run_sair_hdp, select_threshold, software_system,
)


ABLATIONS = {
    'No target head samples': {'classifier_training': 'source_only'},
    'No ensemble aggregation': {'classifier_type': 'single_extra_tree'},
    'Logistic boundary': {'classifier_type': 'logistic', 'logistic_c': 1.0},
}
DIAGNOSTICS = {'No source head samples': {'classifier_training': 'target_only'}}
METHODS = ('SAIR-HDP', *ABLATIONS, *DIAGNOSTICS)


def method_overrides(method):
    return ABLATIONS.get(method, DIAGNOSTICS.get(method, {}))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def mask_labels(target, allowed):
    labels = np.zeros(len(target.y), dtype=np.int64)
    labels[allowed] = target.y[allowed]
    return replace(target, y=labels)


def calibration_splits(target, outer, seed):
    counts = np.bincount(target.y[outer.labeled_idx], minlength=2)
    folds = int(min(5, counts.min()))
    if folds < 2:
        raise ValueError('Full-pipeline calibration needs two labels in each class')
    splitter = StratifiedKFold(folds, shuffle=True, random_state=seed + 907)
    for number, (fit, held) in enumerate(splitter.split(outer.labeled_idx, target.y[outer.labeled_idx])):
        fit, held = outer.labeled_idx[fit], outer.labeled_idx[held]
        evidence, internal = train_test_split(fit, test_size=.3, random_state=seed + 17,
                                              stratify=target.y[fit])
        yield number, ExperimentSplit(fit, evidence, internal, held)


def fit_predict(projects, target, cfg, split, method):
    hidden = mask_labels(target, split.labeled_idx)
    permitted = [hidden if p.key == target.key else p for p in projects]
    predictions = []
    # Mask first, then pass the same masked object through the whole pipeline.
    row, sources, anchors = run_sair_hdp(permitted, hidden, cfg, split=split,
                                       prediction_sink=predictions)
    return row, sources, anchors, pd.DataFrame(predictions)


def run_case(projects, target, seed, method, outer, directory):
    cfg = replace(default_config(seed), method_name=method, exclude_same_system=True,
                  **method_overrides(method))
    parts, logs = [], []
    for number, split in calibration_splits(target, outer, seed):
        _, sources, anchors, prediction = fit_predict(projects, target, cfg, split, method)
        # Labels return only after scoring, for calibration and the saved audit trail.
        prediction['label'] = target.y[prediction['index'].to_numpy(dtype=int)]
        prediction['fold'] = number
        parts.append(prediction[['index', 'probability', 'label', 'fold']])
        logs.append({'fold': number, 'fit_idx': split.labeled_idx.tolist(),
                     'evidence_idx': split.train_idx.tolist(), 'internal_idx': split.val_idx.tolist(),
                     'held_idx': split.test_idx.tolist(), 'sources': sources, 'anchors': anchors})
    calibration = pd.concat(parts, ignore_index=True)
    if calibration['index'].duplicated().any() or set(calibration['index']) != set(outer.labeled_idx):
        raise AssertionError('Calibration must cover every labeled observation exactly once')
    threshold = float(np.clip(cfg.threshold_scale * select_threshold(
        calibration.label.to_numpy(), calibration.probability.to_numpy(), cfg.threshold_metric), 0, 1))
    _, sources, anchors, prediction = fit_predict(projects, target, cfg, outer, method)
    prediction['label'] = target.y[prediction['index'].to_numpy(dtype=int)]
    prediction['crossfit_prediction'] = (prediction.probability >= threshold).astype(int)
    row = {'method': method, 'calibration': 'pipeline_crossfit', 'target': target.key,
           'system': software_system(target.name), 'group': target.group, 'seed': seed,
           'label_budget': .2, 'source_scope': 'system', 'threshold': threshold,
           'folds': len(logs), 'n_test': len(prediction), 'n_labeled': len(outer.labeled_idx)}
    row.update(compute_metrics(prediction.label, prediction.crossfit_prediction, prediction.probability))
    directory.mkdir(parents=True, exist_ok=True)
    prediction[['index', 'probability', 'label', 'crossfit_prediction']].to_csv(
        directory / 'test_predictions.csv', index=False)
    calibration.to_csv(directory / 'calibration_predictions.csv', index=False)
    write_json(directory / 'folds.json', logs)
    write_json(directory / 'final_fit.json', {'sources': sources, 'anchors': anchors,
               'evidence_idx': outer.train_idx.tolist(), 'fit_idx': outer.labeled_idx.tolist(),
               'test_idx': outer.test_idx.tolist()})
    return row


METRICS = ['auc', 'g_mean', 'f1', 'precision', 'recall', 'pf']
COMPONENTS = [*ABLATIONS, *DIAGNOSTICS]


def summarize(raw):
    if not raw.calibration.eq('pipeline_crossfit').all():
        raise ValueError('Reports accept pipeline_crossfit records only')
    if raw.duplicated(['method', 'target', 'seed']).any():
        raise ValueError('Duplicate target/seed/method records')
    versions = raw.groupby(['method', 'target', 'system', 'group'], sort=True)[METRICS].mean().reset_index()
    systems = versions.groupby(['method', 'system'], sort=True)[METRICS].mean().reset_index()
    macro = systems.groupby('method', sort=True)[METRICS].mean().reset_index()
    return versions, systems, macro


def component_intervals(raw):
    rows = []
    full = raw[raw.method == 'SAIR-HDP']
    for method in COMPONENTS:
        other = raw[raw.method == method]
        if other.empty or full.empty:
            continue
        keys = ['target', 'seed', 'system']
        if set(full[keys].itertuples(index=False, name=None)) != set(other[keys].itertuples(index=False, name=None)):
            raise ValueError('Component intervals need the same targets and seeds for both methods')
        paired = full.merge(other, on=keys, suffixes=('_full', '_control'), validate='one_to_one')
        # The reference run has three seeds per release. Average the paired values
        # at system level before sampling systems, never individual observations.
        systems = paired.groupby('system', sort=True).mean(numeric_only=True)
        # Table S15 uses a separate bootstrap stream for the single-tree run.
        bootstrap_seed = 20261211 if method == 'No ensemble aggregation' else 20261208
        rng = np.random.default_rng(bootstrap_seed)
        for metric in METRICS:
            a, b = (systems[metric + suffix].to_numpy() for suffix in ['_full', '_control'])
            delta = a - b
            samples = rng.integers(len(delta), size=(10000, len(delta)))
            low, high = np.quantile(delta[samples].mean(axis=1), [.025, .975])
            rows.append(dict(control=method, metric=metric, cases=len(paired),
                versions=paired.target.nunique(), systems=len(systems), full_mean=float(a.mean()),
                control_mean=float(b.mean()), delta=float(delta.mean()), ci_low=float(low), ci_high=float(high)))
    return pd.DataFrame(rows)


def write_reports(raw, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    versions, systems, macro = summarize(raw)
    versions.to_csv(output / 'summary_by_version.csv', index=False)
    systems.to_csv(output / 'summary_by_system.csv', index=False)
    macro.to_csv(output / 'summary_system_macro.csv', index=False)
    intervals = component_intervals(raw)
    if not intervals.empty:
        intervals.to_csv(output / 'component_intervals.csv', index=False)




ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_verified_projects(data_root):
    inventory = pd.read_csv(ROOT / 'data/manifest.csv').set_index('project')
    discovered = discover_projects(data_root)
    keys = {p['group'] + '/' + p['name'] for p in discovered}
    if keys != set(inventory.index) or len(discovered) != len(inventory):
        raise ValueError('Expected all 40 source projects. See data/manifest.csv for the file list.')
    projects = []
    for item in discovered:
        key = item['group'] + '/' + item['name']
        if sha(Path(item['path'])) != inventory.loc[key, 'sha256']:
            raise ValueError('Dataset hash differs from the reference: ' + key)
        projects.append(load_project(item))
    return projects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-only', type=Path, metavar='RESULTS',
                        help='Rebuild tables from this result directory without training.')
    parser.add_argument('--suite', choices=['model', 'ablation'], default='model')
    parser.add_argument('--methods', nargs='+', choices=METHODS, help='Override the suite method list.')
    parser.add_argument('--targets', nargs='+', help='Target keys such as AEEEM/EQ; sources remain the full pool.')
    parser.add_argument('--seeds', nargs='+', type=int, default=[11, 29, 42])
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data')
    parser.add_argument('--output', type=Path, help='New or resumable directory; default runs/model or runs/ablation.')
    args = parser.parse_args()
    if args.report_only is not None:
        if args.output is None:
            parser.error('--report-only requires a separate --output directory')
        source = args.report_only.resolve()
        destination = args.output.resolve()
        reference = (ROOT / 'results').resolve()
        if destination == ROOT or destination == source or destination == reference or reference in destination.parents:
            parser.error('Save rebuilt reports outside results/ and the input directory')
        write_reports(pd.read_csv(source / 'raw_results.csv', float_precision='round_trip'), destination)
        print('Reports:', destination)
        return
    methods = args.methods or (['SAIR-HDP', *ABLATIONS] if args.suite == 'ablation' else ['SAIR-HDP'])
    if len(set(args.seeds)) != len(args.seeds) or len(set(methods)) != len(methods):
        parser.error('Seeds and methods must not repeat')
    output = (args.output or ROOT / 'runs' / args.suite).resolve()
    reference = (ROOT / 'results').resolve()
    if output == ROOT or output == reference or reference in output.parents:
        parser.error('Save new runs outside results/ so the recorded evidence stays intact')
    projects = load_verified_projects(args.data_root)
    targets = [p for p in projects if args.targets is None or p.key in args.targets]
    if not targets or args.targets and set(args.targets) != {p.key for p in targets}:
        parser.error('Unknown or empty target list')
    manifest = dict(
        targets=[p.key for p in targets], seeds=args.seeds, methods=methods,
        configurations={name: asdict(replace(default_config(), method_name=name,
            exclude_same_system=True, **method_overrides(name))) for name in methods},
        code={p.name: sha(p) for p in sorted(ROOT.glob('*.py'))},
        data={p.key: sha(p.path) for p in projects},
        environment=dict(python=platform.python_version(), packages={name: importlib.metadata.version(name)
            for name in ['numpy', 'pandas', 'scipy', 'scikit-learn', 'imbalanced-learn']}),
        calibration='pipeline_crossfit', label_budget=.2, source_scope='system',
        protocol='Whole-pipeline cross-fitting; target test labels masked; transductive feature profiles')
    path = output / 'manifest.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != manifest:
        raise ValueError('Code, data, environment or settings changed. Choose another output directory.')
    if output.exists() and any(output.iterdir()) and not path.exists():
        raise ValueError('Output is not empty and has no run manifest. Choose another directory.')
    write_json(path, manifest)
    snapshot = output / 'source_snapshot'
    snapshot.mkdir(exist_ok=True)
    for source in ROOT.glob('*.py'):
        if not (snapshot / source.name).exists():
            shutil.copy2(source, snapshot / source.name)
    raw_path = output / 'raw_results.csv'
    done = set()
    if raw_path.exists():
        raw = pd.read_csv(raw_path)
        if raw.duplicated(['target', 'seed', 'method']).any():
            raise ValueError('Duplicate case records in raw_results.csv')
        done = set(raw[['target', 'seed', 'method']].itertuples(index=False, name=None))
    expected = {(p.key, seed, method) for p in targets for seed in args.seeds for method in methods}
    if not done <= expected:
        raise ValueError('Saved cases do not belong to this run manifest')
    for target in targets:
        for seed in args.seeds:
            for method in methods:
                leaf = output / 'cases' / target.key.replace('/', '__') / str(seed) / method.replace(' ', '_')
                if (target.key, seed, method) in done:
                    if not all((leaf / name).is_file() for name in [
                            'test_predictions.csv', 'calibration_predictions.csv', 'folds.json', 'final_fit.json']):
                        raise ValueError('A recorded case has missing artifacts: ' + str(leaf))
                    print('[skip]', target.key, seed, method, flush=True)
                    continue
                print('[run]', target.key, seed, method, flush=True)
                started = time.perf_counter()
                try:
                    split = build_split(target.y, seed)
                    row = run_case(projects, target, seed, method, split, leaf)
                    append_csv(raw_path, dict(row, elapsed_seconds=time.perf_counter() - started))
                    done.add((target.key, seed, method))
                except Exception as exc:
                    # A failure stays visible and can be retried on the next invocation.
                    append_csv(output / 'failures.csv', dict(target=target.key, seed=seed, method=method, reason=repr(exc)))
                    write_json(output / 'completion.json', dict(expected=len(expected), successful=len(done), complete=False))
                    raise
    write_reports(pd.read_csv(raw_path, float_precision='round_trip'), output)
    write_json(output / 'completion.json', dict(expected=len(expected), successful=len(done), complete=done == expected))
    print('Completed:', len(done), 'cases at', output)


if __name__ == '__main__':
    main()
