import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat

SRATE = 500
WINDOW = 500                    # samples per window (1 s)
STEP = 125                      # samples between windows (0.25 s)
LAG = WINDOW // STEP            # windows per window length
N_CHANNELS = 129
SCREEN = (800., 600.)
BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]   # Hz; the FFT of a 500-sample window has 1 Hz bins
MAX_GAP = 1.5 * STEP / SRATE    # larger gaps between windows break a contiguous stream


@dataclass
class Recording:
    name: str
    subject: str
    time: np.ndarray            # [n] window end (s)
    summary: np.ndarray         # [n, 6 * 129] mean, std, four sub-window means per channel
    bandpower: np.ndarray       # [n, 5 * 129] log band power per channel
    pos: np.ndarray             # [n, 2] gaze at window end (px)
    change: np.ndarray          # [n, 2] pos minus the gaze one window earlier (NaN if that sample is invalid)
    raw: np.ndarray | None = None   # [n, 129, 125] block-averaged to 125 Hz


def load_mat(path):
    """One synchronised EEGEyeNet file -> (eeg [129, T], left-eye gaze [T, 2] in px)."""
    d = loadmat(path, simplify_cells=True)['sEEG']
    labels = [c['labels'] for c in d['chanlocs']]
    assert float(d['srate']) == SRATE
    eeg = [i for i, l in enumerate(labels) if re.fullmatch(r'E\d+', l) or l == 'Cz']
    assert len(eeg) == N_CHANNELS
    return d['data'][eeg].astype(np.float32), d['data'][[labels.index('L-GAZE-X'), labels.index('L-GAZE-Y')]].T


def summary_features(w):
    return np.r_[w.mean(1), w.std(1), *[a.mean(1) for a in np.array_split(w, 4, axis=1)]]


def band_power(w):
    power = np.abs(np.fft.rfft(w * np.hanning(w.shape[1]), axis=1)) ** 2
    return np.log(np.concatenate([power[:, a:b].mean(1) for a, b in BANDS]) + 1e-6)


def window_recording(eeg, gaze, name='rec', subject='s', keep_raw=False):
    """Drop windows whose end gaze is non-finite or off-screen, with <90% valid gaze samples, or with non-finite EEG."""
    with np.errstate(invalid='ignore'):
        valid = np.isfinite(gaze).all(1) & (gaze >= 0).all(1) & (gaze <= SCREEN).all(1)
    rows = []
    for end in range(WINDOW, eeg.shape[1], STEP):
        w = eeg[:, end - WINDOW + 1:end + 1]
        if not valid[end] or valid[end - WINDOW + 1:end + 1].mean() < .9 or not np.isfinite(w).all():
            continue
        change = gaze[end] - gaze[end - WINDOW] if valid[end - WINDOW] else [np.nan, np.nan]
        raw = w.reshape(N_CHANNELS, -1, 4).mean(2) if keep_raw else None
        rows.append((end / SRATE, summary_features(w), band_power(w), gaze[end], change, raw))
    time, summary, bandpower, pos, change, raw = zip(*rows) if rows else [[]] * 6
    arr = lambda x, d, t=float: np.asarray(x, t).reshape(len(time), *d)
    return Recording(name, subject, arr(time, ()), arr(summary, (-1,), np.float32), arr(bandpower, (-1,), np.float32),
                     arr(pos, (2,)), arr(change, (2,)), arr(raw, (N_CHANNELS, -1), np.float32) if keep_raw else None)


def load_dataset(root, keep_raw=False):
    """Load every `*_EEG.mat` below `root`; the parent folder name is the subject."""
    paths = sorted(Path(root).rglob('*_EEG.mat'))
    if not paths:
        raise FileNotFoundError(f'no *_EEG.mat files under {root}')
    return [window_recording(*load_mat(p), name=p.stem, subject=p.parent.name.upper(), keep_raw=keep_raw) for p in paths]


def split_subjects(recs, fractions=(.6, .2, .2), seed=0):
    """Random train/val/test split by subject."""
    subjects = sorted({r.subject for r in recs})
    order = np.random.default_rng(seed).permutation(len(subjects))
    a = max(1, round(fractions[0] * len(subjects)))
    b = a + max(1, round(fractions[1] * len(subjects)))
    parts = [{subjects[i] for i in ix} for ix in (order[:a], order[a:b], order[b:])]
    if not all(parts):
        raise ValueError(f'{len(subjects)} subjects are too few for a train/val/test split')
    return tuple([r for r in recs if r.subject in p] for p in parts)


def segments(time):
    """Slices of contiguous windows."""
    b = np.r_[0, np.flatnonzero(np.diff(time) > MAX_GAP) + 1, len(time)]
    return [slice(a, c) for a, c in zip(b[:-1], b[1:])]
