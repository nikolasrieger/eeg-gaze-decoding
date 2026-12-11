import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from eeggaze.data import load_dataset, split_subjects
from eeggaze.experiment import fit_decoder, predict_recordings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--out', default='results/trajectory.pdf')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--seconds', type=float, default=60.)
    args = ap.parse_args()
    train, val, test = split_subjects(load_dataset(args.data_root, keep_raw=True), seed=args.seed)
    rec = max(test, key=lambda r: len(r.time))
    preds = {name: predict_recordings(fit_decoder(name, train, val, 'change', args.seed), name, [rec])[0] for name in ('cnn', 'bayes')}
    n = np.searchsorted(rec.time, rec.time[0] + args.seconds)
    fig, axes = plt.subplots(2, 1, figsize=(6, 4), sharex=True)
    for c, ax in enumerate(axes):
        ax.plot(rec.time[:n], rec.change[:n, c], 'k', lw=1, label='ground truth')
        for name, label in (('cnn', 'CNN'), ('bayes', 'Bayesian decoder')):
            ax.plot(rec.time[:n], preds[name][:n, c], lw=1, label=label)
        ax.set_ylabel(f'change {"xy"[c]} (px)')
    axes[0].legend(ncol=3, fontsize=7)
    axes[1].set_xlabel('time (s)')
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.out)


if __name__ == '__main__':
    main()
