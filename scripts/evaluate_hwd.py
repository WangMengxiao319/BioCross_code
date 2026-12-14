"""HWD paired evaluation: selectable 10s window (default 5–15s), training-amplitude adaptation, no ECG time-shift correction.

Run from the repository root:
    python scripts/evaluate_hwd.py
    python scripts/evaluate_hwd.py --start 10  # 10–20s
    python scripts/evaluate_hwd.py --root data/hwd/对照-4人 --output-dir output/hwd/evaluation

Defaults: all male, age 25, reference ECG 500 Hz. ECG exports are DOCX files
containing JSON ecgData. No earlier evaluation outputs or external disk are
needed. To rebuild the frozen training amplitude profile only:
    python scripts/evaluate_hwd.py --build-profile-from /path/to/II_Pleth_ABP

Reference ECG is sampled at CSV t_s[0] + window time, with ECG sample zero
as acquisition time zero. No additional offset is estimated or applied.
Waveform errors use independent z scores because reference amplitude units
are unknown.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile

os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'biocross_matplotlib'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import neurokit2 as nk
import numpy as np
from scipy.signal import resample, resample_poly
import torch
import yaml

from infer_cross_modal import load_single_sample, infer_other_modality, plot_sample
from model.BioCross import TripleVAE_cmeta3_fft
from utils.phenotype import calculate_heart_rate
from utils.rppg_adapter import DEFAULT_PROFILE

DEFAULT_START, DURATION, SAMPLES = 5., 10., 512
MODEL_FS = SAMPLES / DURATION


def formatted(value):
    return 'N/A' if value is None else f'{value:.4f}'


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_ecg(path):
    namespace = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    with zipfile.ZipFile(path) as archive:
        root = ET.fromstring(archive.read('word/document.xml'))
    text = '\n'.join(''.join(t.text or '' for t in p.findall('.//w:t', namespace))
                     for p in root.findall('.//w:p', namespace))
    payload = json.loads(text)
    if payload.get('code') != 0:
        raise ValueError(f'ECG export failed: {path}')
    # Parse every value strictly; malformed exports must not be silently truncated.
    signal = np.array([float(value) for value in payload['ecgData'].strip().rstrip(',').split(',')])
    if len(signal) < 4 or not np.isfinite(signal).all() or np.std(signal) <= 0:
        raise ValueError(f'Invalid reference ECG: {path}')
    return signal


def zscore(signal):
    signal = np.asarray(signal)
    if not np.isfinite(signal).all() or signal.std() <= 0:
        raise ValueError('Signal must be finite and nonconstant.')
    return (signal - signal.mean()) / signal.std()


def detect_hr(signal, fs, modality):
    try:
        return calculate_heart_rate(signal, fs, modality)
    except (ValueError, IndexError) as exc:
        return {'error': str(exc)}


def build_profile(directory, profile_path):
    """Restore original intra/seed42 split; fit only training PPG, verify saved test export."""
    data = np.load(directory / 'merged_data.npy', mmap_mode='r')
    if data.ndim != 3 or data.shape[1:] != (3, 624):
        raise ValueError('Expected original merged_data shape (N,3,624).')
    indices = np.random.RandomState(42).permutation(len(data))
    train_end, val_end = int(.8 * len(data)), int(.9 * len(data))
    expected = np.load(directory / 'Test_data.npy', mmap_mode='r')
    observed = resample(data[indices[val_end:]], SAMPLES, axis=-1).astype(np.float32)
    difference = float(np.max(abs(observed[:, :2] - expected[:, :2])))
    if difference > 1e-5:
        raise ValueError(f'Split does not reproduce saved ECG/PPG test data: max difference={difference}')
    train = resample(data[indices[:train_end], 1], SAMPLES, axis=-1).astype(np.float32)
    if not np.isfinite(train).all() or np.any(train.std(1) <= 0):
        raise ValueError('Training PPG contains invalid windows.')
    profile = {'version': 2, 'source_file': str(directory / 'merged_data.npy'),
               'source_sha256': file_hash(directory / 'merged_data.npy'), 'source_split': 'train',
               'training_data_available': True, 'n_source_windows': len(train),
               'channel': 'PPG (index 1)', 'duration_s': DURATION, 'num_samples': SAMPLES,
               'target_mean': float(np.median(train.mean(1))), 'target_std': float(np.median(train.std(1))),
               'target_q01': float(np.median(np.quantile(train, .01, axis=1))),
               'target_q99': float(np.median(np.quantile(train, .99, axis=1))),
               'split': {'method': 'intra', 'seed': 42, 'train_ratio': .8, 'val_ratio': .1, 'test_ratio': .1,
                         'n_train': train_end, 'n_val': val_end - train_end, 'n_test': len(indices) - val_end},
               'saved_test_ecg_ppg_max_abs_diff': difference,
               'preprocessing': 'No PPG window normalization or extra filtering; resample 624->512, float32.',
               'training_loader_path': 'main:Dt.py load_data_fold_meta + random_split',
               'provenance': 'Training-only amplitude statistics; reconstructed split verified against saved test ECG/PPG.'}
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(profile_path, profile)
    print(f'Saved training amplitude profile: {profile_path} ({len(train)} windows)')


def choose_font():
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ('PingFang HK', 'PingFang SC', 'Noto Sans CJK SC', 'Microsoft YaHei', 'SimHei'):
        if name in available:
            plt.rcParams['font.family'] = name
            return True
    return False


def summarize(rows):
    def errors(key):
        a = np.array([r[key] for r in rows if r[key] is not None])
        return {'n': len(a), 'mae_bpm': float(abs(a).mean()) if len(a) else None,
                'rmse_bpm': float(np.sqrt(np.mean(a * a))) if len(a) else None,
                'bias_bpm': float(a.mean()) if len(a) else None,
                'max_absolute_error_bpm': float(abs(a).max()) if len(a) else None,
                'within_5_bpm': int(np.sum(abs(a) <= 5))}
    return {'n_records': len(rows), 'model_hr': errors('model_hr_error_bpm'),
            'input_rppg_hr': errors('ppg_hr_error_bpm'),
            'mean_ecg_pearson_r': float(np.mean([r['ecg_pearson_r'] for r in rows])) if rows else None,
            'mean_ecg_zscore_rmse': float(np.mean([r['ecg_zscore_rmse'] for r in rows])) if rows else None}


def plot_overview(path, rows, signals, chinese_font):
    start = rows[0]['start_s']
    end = start + DURATION
    people = list(dict.fromkeys(r['person'] for r in rows))
    grouped = {p: [r for r in rows if r['person'] == p] for p in people}
    nrows = max(map(len, grouped.values()))
    fig = plt.figure(figsize=(6.5 * len(people), 5 * nrows))
    grid = fig.add_gridspec(nrows, len(people), left=.035, right=.992, bottom=.060, top=.915,
                            wspace=.15, hspace=.28)
    for col, person in enumerate(people):
        for index, row in enumerate(grouped[person]):
            cell = grid[index, col].subgridspec(2, 1, height_ratios=[.7, 1.35], hspace=.1)
            axp = fig.add_subplot(cell[0]); axe = fig.add_subplot(cell[1], sharex=axp)
            time, ppg, original, generated = signals[row['record_path']]
            axp.plot(time, ppg, color='#287fa4', lw=1.15)
            axe.plot(time, original, color='#263747', lw=1.05)
            axe.plot(time, generated, color='#dd7437', lw=1.05, alpha=.9)
            display_person = person if chinese_font else f'Participant {col + 1}'
            tag = ' [D]' if row['duplicate_ecg_of'] else ''
            axp.set_title(f'{display_person} | {row["record"]}{tag}\n'
                          f'HR ref {row["reference_hr_bpm"]:.1f} / model {row["model_hr_bpm"]:.1f} / '
                          f'rPPG {row["ppg_hr_bpm"]:.1f}' if all(row[k] is not None for k in (
                              'reference_hr_bpm', 'model_hr_bpm', 'ppg_hr_bpm'))
                          else f'{display_person} | {row["record"]}{tag}\nHR detection failed; see results.json',
                          fontsize=10, loc='left', pad=7)
            axp.set_ylabel('PPG', fontsize=9)
            axe.set_ylabel('ECG\nz-score', fontsize=9)
            axe.set_xlabel(f'Time (s) | r={row["ecg_pearson_r"]:.2f}', fontsize=9)
            for ax in (axp, axe):
                ax.set_xlim(start, end); ax.set_xticks(np.linspace(start, end, 6))
                ax.tick_params(labelsize=8); ax.grid(alpha=.16)
                ax.spines[['top', 'right']].set_visible(False)
            axp.tick_params(labelbottom=False)
    metrics = summarize(rows)
    fig.suptitle(f'All {len(rows)} records | fixed {start:g}-{end:g}s | training-amplitude rPPG adaptation', fontsize=22, y=.985)
    fig.text(.5, .96, f"Model HR MAE {formatted(metrics['model_hr']['mae_bpm'])} bpm | "
             f"rPPG HR MAE {formatted(metrics['input_rppg_hr']['mae_bpm'])} bpm", ha='center', fontsize=15)
    fig.legend(handles=[Line2D([0], [0], color=c, lw=2, label=label) for c, label in (
        ('#287fa4', 'Input rPPG (upper)'), ('#263747', 'Reference ECG (lower)'),
        ('#dd7437', 'Generated ECG (lower)'))], loc='upper center', bbox_to_anchor=(.5, .95),
        ncol=3, frameon=False, fontsize=12)
    fig.text(.5, .014, 'No ECG time-shift correction. [D] duplicate reference. ECG amplitudes use z scores.',
             ha='center', fontsize=11)
    fig.savefig(path.with_suffix('.png'), dpi=200)
    fig.savefig(path.with_suffix('.svg'))
    plt.close(fig)


def evaluate_record(path, args, model, rng, reference_seen):
    record, person = path.parent.name, path.parent.parent.name.rsplit('-', 1)[0]
    relative = str(path.parent.relative_to(args.root))
    docs = [p for p in path.parent.glob('*.docx') if not p.name.startswith('~$')]
    if len(docs) != 1:
        raise ValueError(f'Expected one ECG DOCX, found {len(docs)}')
    raw = read_ecg(docs[0]); digest = hashlib.sha256(raw.tobytes()).hexdigest()
    duplicate = reference_seen.get(digest)
    clean = nk.ecg_clean(zscore(raw), sampling_rate=args.ecg_fs)
    reference_hr = calculate_heart_rate(clean, args.ecg_fs, 'ECG')
    ecg_peaks = np.asarray(reference_hr['peak_indices']) / args.ecg_fs
    wave = np.genfromtxt(path, delimiter=',', names=True)
    opts = argparse.Namespace(data_dir='data', task='hwd', record=str(path.parent.resolve()),
        age_range=(26., 91.), known_modality='PPG', start=args.start, duration=DURATION,
        ppg_column='filtered', ppg_normalization='reference_quantile',
        ppg_reference_profile=str(args.profile), meta=None,
        age=args.age, gender=args.gender, sample_index=0, target_modality='ECG')
    x, meta, _ = load_single_sample(opts, SAMPLES)
    torch.set_rng_state(rng)
    _, _, prediction = infer_other_modality(model, x, meta, torch.device('cpu'), 'PPG', None, 'ECG')
    ppg_hr = detect_hr(x[0, 0].numpy(), MODEL_FS, 'PPG')
    model_hr = detect_hr(prediction[0, 0], MODEL_FS, 'ECG')
    time = args.start + np.arange(SAMPLES) / MODEL_FS
    query = float(wave['t_s'][0]) + time
    if query[0] < 0 or query[-1] > (len(clean) - 1) / args.ecg_fs:
        raise ValueError(f'Reference does not cover the complete {args.start:g}-{args.start + DURATION:g}s window.')
    # Match prior implementation exactly at the confirmed ECG 500 Hz.
    from fractions import Fraction
    ratio = Fraction(MODEL_FS / args.ecg_fs).limit_denominator(100000)
    reference = resample_poly(clean, ratio.numerator, ratio.denominator)
    original = np.interp(query, np.arange(len(reference)) / MODEL_FS, reference)
    original_z, predicted_z = zscore(original), zscore(prediction[0, 0])
    selected = ecg_peaks[(ecg_peaks >= query[0]) & (ecg_peaks <= query[-1])]
    if len(selected) < 2:
        raise ValueError('Insufficient reference R peaks in evaluation window.')
    original_hr = {'bpm': float(60 / np.mean(np.diff(selected))), 'n_peaks': len(selected),
                   'peak_indices': np.rint((selected - query[0]) * MODEL_FS).astype(int).tolist()}
    row = {'person': person, 'record': record, 'record_path': relative, 'start_s': args.start,
           'end_s': args.start + DURATION, 'age': args.age, 'model_age': float(meta[0, 2] * 65 + 26),
           'gender': args.gender, 'reference_hr_bpm': original_hr['bpm'],
           'model_hr_bpm': model_hr.get('bpm'), 'ppg_hr_bpm': ppg_hr.get('bpm'),
           'model_hr_error_bpm': model_hr['bpm'] - original_hr['bpm'] if 'bpm' in model_hr else None,
           'ppg_hr_error_bpm': ppg_hr['bpm'] - original_hr['bpm'] if 'bpm' in ppg_hr else None,
           'ecg_pearson_r': float(np.corrcoef(original_z, predicted_z)[0, 1]),
           'ecg_zscore_rmse': float(np.sqrt(np.mean((original_z - predicted_z) ** 2))),
           'input_mean': float(x.mean()), 'input_std': float(x.std(unbiased=False)),
           'input_peak_to_peak': float(np.ptp(x.numpy())),
           'reference_window_start_s': float(query[0]),
           'duplicate_ecg_of': duplicate, 'reference_ecg_sha256': digest}
    folder = args.output_dir / 'records' / relative
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / 'generated_ecg.npy', prediction)
    np.savez(folder / 'waveforms.npz',time_s=time, input_ppg=x.numpy(), reference_ecg=original,
             reference_ecg_zscore=original_z, generated_ecg_zscore=predicted_z,
             reference_ecg_raw_full=raw, reference_ecg_fs_hz=args.ecg_fs,
             reference_time_s=query, reference_r_peak_times_s=ecg_peaks)
    sources = {'ppg': ppg_hr, 'reconstructed_ecg': model_hr, 'original_ecg': original_hr}
    hearts = {'sources': sources, 'reference': 'original_ecg', 'difference_vs_reference_bpm':
              {k: v['bpm'] - original_hr['bpm'] for k, v in sources.items() if 'bpm' in v}}
    write_json(folder / 'stats.json', {'metrics': row,
               'heart_rates': hearts, 'metadata': meta.tolist(), 'ecg_source': str(docs[0])})
    plot_sample(x, original_z[None, None, :], predicted_z[None, None, :], 'PPG', DURATION,
                str(folder / 'comparison.png'), target_modality='ECG', heart_rates=hearts,
                sample_info=f'{record} | window {args.start:g}-{args.start + DURATION:g}s | ECG z-score | no time-shift correction')
    reference_seen.setdefault(digest, relative)
    return row, (time, x[0, 0].numpy(), original_z, predicted_z)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=Path('data/hwd/对照-4人'))
    parser.add_argument('--output-dir', type=Path, help='Default output/hwd/evaluation; non-default windows get a window suffix')
    parser.add_argument('--start', type=float, default=DEFAULT_START,
                        help='Window start relative to first CSV waveform, in seconds (default 5); duration is always 10s')
    parser.add_argument('--age', type=float, default=25.)
    parser.add_argument('--gender', type=int, choices=(0, 1), default=1)
    parser.add_argument('--ecg-fs', type=float, default=500.)
    parser.add_argument('--config', type=Path, default=Path('config/TriplemetaVAE3.yaml'))
    parser.add_argument('--checkpoint', type=Path, default=Path('checkpoints/II_Pleth_ABP/model.pth'))
    parser.add_argument('--profile', type=Path, default=DEFAULT_PROFILE)
    parser.add_argument('--build-profile-from', type=Path, help='Rebuild training amplitude profile only, then exit')
    args = parser.parse_args(argv)
    if args.build_profile_from:
        build_profile(args.build_profile_from, args.profile)
        return 0
    if not np.isfinite(args.age) or args.age < 0 or not np.isfinite(args.ecg_fs) or args.ecg_fs <= 100:
        parser.error('Require finite age >=0 and reference ECG sampling rate >100 Hz.')
    if not np.isfinite(args.start) or args.start < 0:
        parser.error('--start must be finite and >=0.')
    if args.output_dir is None:
        suffix = '' if args.start == DEFAULT_START else f'_{args.start:g}_{args.start + DURATION:g}s'
        args.output_dir = Path(f'output/hwd/evaluation{suffix}')
    paths = sorted(p for p in args.root.rglob('wave_30hz.csv') if not any(part.startswith('.') for part in p.parts))
    if not paths:
        parser.error(f'No wave_30hz.csv found under {args.root}')
    profile = json.loads(args.profile.read_text())
    if profile.get('source_split') != 'train':
        parser.error('Evaluation requires a training-only amplitude reference profile.')
    config = yaml.safe_load(args.config.read_text())
    if config['resample']['num_samples'] != SAMPLES:
        parser.error('Current evaluation expects the deployed 10s/512-point model.')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    chinese_font = choose_font()
    plt.rcParams['axes.unicode_minus'] = False
    torch.set_num_threads(4); torch.manual_seed(42)
    cfg = config['model']; device = torch.device('cpu')
    model = TripleVAE_cmeta3_fft(device=device, z_dim=cfg['z_dim'], latent_dim_conv=cfg['latent_dim_conv'],
        latent_dim_lstm=cfg['latent_dim_lstm'], in_channels=1, out_channels=1, out_features=SAMPLES,
        merge=cfg['merge'], fixed=cfg['fixed']).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    rng = torch.get_rng_state().clone()
    rows, failures, signals, seen = [], [], {}, {}
    for path in paths:
        try:
            row, waveforms = evaluate_record(path, args, model, rng, seen)
            rows.append(row); signals[row['record_path']] = waveforms
            print(f'{row["record_path"]}: model HR error={row["model_hr_error_bpm"]}', flush=True)
        except (ValueError, KeyError, IndexError, OSError, zipfile.BadZipFile) as exc:
            failures.append({'record_path': str(path.parent), 'error': str(exc)})
            print(f'FAILED {path.parent}: {exc}', flush=True)
    write_json(args.output_dir / 'failures.json', failures)
    if not rows:
        return 1
    write_csv(args.output_dir / 'results.csv', rows)
    write_json(args.output_dir / 'results.json', rows)
    people = list(dict.fromkeys(r['person'] for r in rows))
    summary = {'n_discovered': len(paths), 'n_succeeded': len(rows), 'n_failed': len(failures),
        'all_records': summarize(rows),
        'excluding_duplicate_ecg_record': summarize([r for r in rows if not r['duplicate_ecg_of']]),
        'by_person': {p: summarize([r for r in rows if r['person'] == p]) for p in people},
        'settings': {'window_s': [args.start, args.start + DURATION], 'ecg_fs_hz': args.ecg_fs,
                     'age': args.age, 'gender': args.gender, 'seed': 42, 'device': 'cpu',
                     'normalization': 'reference_quantile', 'reference_profile': profile,
                     'ecg_time_shift_correction': False,
                     'reference_time_origin': 'ECG sample zero = acquisition zero; sample at CSV t_s[0] + window time',
                     'checkpoint_sha256': file_hash(args.checkpoint), 'config': config},
        'notes': [f'One fixed {args.start:g}-{args.start + DURATION:g}s window per record; no quality or model-error-based selection.',
                  'No ECG time-shift correction. Reference is sampled at CSV t_s[0] + window time.',
                  'Generated ECG is never shifted to fit reference ECG.',
                  'Reference ECG amplitude is uncalibrated; waveform errors use independent z scores, not mV.',
                  'Repeated records from the same participant are not independent participants.',
                  'Amplitude mapping was compared on these participants; new-subject validation remains necessary.',
                  'No measured BP is provided; this evaluation generates and evaluates ECG only.']}
    write_json(args.output_dir / 'summary.json', summary)
    plot_overview(args.output_dir / f'all_records_{args.start:g}_{args.start + DURATION:g}s', rows, signals, chinese_font)
    m = summary['all_records']['model_hr']; p = summary['all_records']['input_rppg_hr']
    clean = summary['excluding_duplicate_ecg_record']['model_hr']
    report = (f'HWD evaluation: {len(rows)}/{len(paths)} records, {len(people)} participants\n'
              f'Fixed window {args.start:g}-{args.start + DURATION:g}s; training-quantile amplitude adaptation; no ECG time-shift correction.\n'
              f"Model HR MAE={formatted(m['mae_bpm'])}, RMSE={formatted(m['rmse_bpm'])}, bias={formatted(m['bias_bpm'])} bpm\n"
              f"Input rPPG HR MAE={formatted(p['mae_bpm'])} bpm\n"
              f'Excluding duplicate references: N={clean["n"]}, model HR MAE={clean["mae_bpm"]} bpm\n'
              f'Mean ECG r={summary["all_records"]["mean_ecg_pearson_r"]:.4f}\n\n'
              + '\n'.join(summary['notes']) + '\n')
    (args.output_dir / 'report.txt').write_text(report, encoding='utf8')
    print(report)
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
