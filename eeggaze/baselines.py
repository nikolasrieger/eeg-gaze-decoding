import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class MeanBaseline:
    def fit(self, x, y):
        self.mean = np.asarray(y).mean(0)
        return self

    def predict(self, x):
        return np.tile(self.mean, (len(x), 1))


class _Sklearn:
    def fit(self, x, y):
        self.model.fit(x, y)
        return self

    def predict(self, x):
        return self.model.predict(x)


class RidgeDecoder(_Sklearn):
    def __init__(self, alpha=1e4):
        self.model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))


class ForestDecoder(_Sklearn):
    def __init__(self, n_trees=100, max_depth=12, min_samples_leaf=5, seed=0):
        self.model = RandomForestRegressor(n_trees, max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=seed, n_jobs=-1)
