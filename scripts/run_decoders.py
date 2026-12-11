import argparse

import numpy as np

from eeggaze.data import load_dataset, split_subjects
from eeggaze.experiment import MODELS, evaluate, fit_decoder, predict_recordings
from eeggaze.kalman import filter_stream


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--target', choices=['change', 'position'], default='change')
    ap.add_argument('--models', nargs='+', default=list(MODELS), choices=MODELS)
    ap.add_argument('--kalman', action='store_true', help='also run the Kalman filter on the decoder outputs (change target)')
    ap.add_argument('--kalman-r', type=float, default=.1)
    ap.add_argument('--kalman-q', type=float, default=1000.)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    if args.kalman and args.target != 'change':
        ap.error('--kalman applies to the change target')
    target = {'change': 'change', 'position': 'pos'}[args.target]

    recs = load_dataset(args.data_root, keep_raw='cnn' in args.models)
    train, val, test = split_subjects(recs, seed=args.seed)
    print(f'recordings train/val/test: {len(train)}/{len(val)}/{len(test)}; windows: {sum(len(r.time) for r in test)} test')
    prior = np.concatenate([r.pos for r in train]).mean(0)
    for name in args.models:
        model = fit_decoder(name, train, val, target, seed=args.seed)
        preds = predict_recordings(model, name, test)
        line = f'{name:8s} MED({args.target}) = {evaluate(test, preds, target):7.1f} px'
        if args.kalman and name != 'mean':
            kf = [filter_stream(p, r.time, R=args.kalman_r, q=args.kalman_q, p0=prior) for p, r in zip(preds, test)]
            line += f'   with Kalman = {evaluate(test, kf, target):7.1f} px'
        print(line, flush=True)


if __name__ == '__main__':
    main()
