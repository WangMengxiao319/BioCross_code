"""Amplitude adaptation for camera rPPG; never uses ECG targets or changes beat times."""
import json
from pathlib import Path
import numpy as np

DEFAULT_PROFILE = Path(__file__).resolve().parents[1] / 'config/rppg_reference_profile.json'


def normalize_rppg(signal, method='reference_quantile', profile_path=None):
    """Map resampled rPPG to legacy range or a frozen source-PPG amplitude profile.

    reference_quantile: positive affine map matching source median 1%/99% values.
    No clipping/nonlinear morphology synthesis, phase shift, or time stretching.
    """
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim != 1 or not np.isfinite(signal).all() or np.ptp(signal) <= 1e-10:
        raise ValueError('rPPG adaptation requires a finite, nonconstant one-dimensional signal.')
    if method == 'minmax':
        return (signal-signal.min())/np.ptp(signal)
    with Path(profile_path or DEFAULT_PROFILE).open(encoding='utf8') as handle:
        profile = json.load(handle)
    values = [profile[key] for key in ('target_mean', 'target_std', 'target_q01', 'target_q99')]
    if not np.isfinite(values).all() or profile['target_std'] <= 0 or profile['target_q99'] <= profile['target_q01']:
        raise ValueError('Reference profile must have finite values, positive std and increasing quantiles.')
    if method == 'reference_quantile':
        low, high = np.quantile(signal,[.01,.99])
        if high-low <= 1e-10:
            raise ValueError('rPPG robust amplitude range is degenerate.')
        return (signal-low)/(high-low)*(profile['target_q99']-profile['target_q01'])+profile['target_q01']
    raise ValueError(f'Unknown rPPG normalization: {method}')
