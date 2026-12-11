import numpy as np

from .baselines import ForestDecoder, MeanBaseline, RidgeDecoder
from .bayes import BayesianDecoder
from .cnn import CNNDecoder
from .metrics import med

MODELS = ('mean', 'ridge', 'forest', 'bayes', 'cnn')
KIND = {'bayes': 'bandpower', 'cnn': 'raw'}      # all other models use the summary features


def features(rec, kind):
    return np.hstack([rec.summary, rec.bandpower]) if kind == 'bandpower' else getattr(rec, kind)


def stack(recs, name, target):
    x = np.concatenate([features(r, KIND.get(name, 'summary')) for r in recs])
    y = np.concatenate([getattr(r, target) for r in recs])
    m = np.isfinite(y).all(1)
    return x[m], y[m]


def fit_decoder(name, train, val, target, seed=0):
    """Fit on the windows of `train` that have a target; `val` is used by the CNN for epoch selection."""
    x, y = stack(train, name, target)
    if name == 'cnn':
        return CNNDecoder(seed=seed).fit(x, y, *stack(val, name, target))
    make = {'mean': MeanBaseline, 'ridge': RidgeDecoder, 'forest': lambda: ForestDecoder(seed=seed), 'bayes': lambda: BayesianDecoder(seed=seed)}
    return make[name]().fit(x, y)


def predict_recordings(model, name, recs):
    """Predictions for all windows of each recording, including those without a target."""
    return [model.predict(features(r, KIND.get(name, 'summary'))) for r in recs]


def evaluate(recs, preds, target):
    return med(np.concatenate([getattr(r, target) for r in recs]), np.concatenate(preds))
