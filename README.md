# Decoding Eye Gaze from Continuous EEG

Code for *Decoding Eye Gaze from Continuous EEG Signals*: continuous 2D gaze decoding on [EEGEyeNet](https://osf.io/ktv7m/) with
mean / ridge / random-forest baselines, a Bayesian cluster decoder, a CNN, Kalman tracking, and PPO and Dyna-style RL agents.

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

### Data

1. Download the continuous, synchronised **dots** recordings of EEGEyeNet from the [OSF project](https://osf.io/ktv7m/)
   (500 Hz, 129 EEG channels, left-eye gaze in pixels on an 800 x 600 display).
2. Arrange them as `<root>/<subject>/<subject>_DOTS<n>_EEG.mat`, e.g. `data/dots/synchronised_min/EP10/EP10_DOTS1_EEG.mat`.
   Every `*_EEG.mat` below the root is loaded; the parent folder name is the subject.

## Usage

```bash
ROOT=data/dots/synchronised_min
python scripts/run_decoders.py --data-root $ROOT --target change --kalman   # all decoders, with and without Kalman
python scripts/run_decoders.py --data-root $ROOT --target position --models ridge forest bayes
python scripts/run_rl.py --data-root $ROOT --agent ppo                       # 1000 iterations x 4096 steps
python scripts/run_rl.py --data-root $ROOT --agent dyna                      # 200 iterations x 4096 steps
python scripts/plot_trajectory.py --data-root $ROOT --out results/trajectory.pdf
```

Recordings are split by subject into train / validation / test (about 60/20/20, controlled by `--seed`), so at least three
subjects are needed. The metric is the mean Euclidean distance (px) between predicted and true gaze change (position minus
the position one second earlier) or gaze position.

## Results

- Predicting gaze change is much easier than predicting absolute position for every model.
- The CNN is best on change, followed by the Bayesian decoder.
- Kalman tracking changes the error by at most about 2 px, because windows overlap and decoder errors are correlated in time.
- PPO beats Dyna and the simple baselines, but not the random forest or CNN.
