import numpy as np
from sklearn.cluster import KMeans
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


class BayesianDecoder:
    def __init__(self, n_clusters=32, tau=1.0, n_components=64, seed=0):
        self.k, self.tau, self.n_components, self.seed = n_clusters, tau, n_components, seed

    def _embed(self, x):
        return self.pca.transform(self.scaler.transform(x))

    def fit(self, x, y):
        self.scaler = StandardScaler().fit(x)
        self.pca = PCA(min(self.n_components, *x.shape), random_state=self.seed).fit(self.scaler.transform(x))
        z = self._embed(x)
        ids, labels = np.unique(KMeans(self.k, n_init=5, random_state=self.seed).fit_predict(y), return_inverse=True)
        self.centroids = np.array([y[labels == c].mean(0) for c in range(len(ids))])
        self.mu = np.array([z[labels == c].mean(0) for c in range(len(ids))])
        self.log_prior = np.log(np.bincount(labels) / len(labels))
        cov = LedoitWolf().fit(z - self.mu[labels]).covariance_
        self.precision = np.linalg.inv(cov + 1e-8 * np.eye(len(cov)))
        return self

    def posterior(self, x):
        d = self._embed(x)[:, None] - self.mu[None]
        a = self.log_prior + self.tau * -.5 * np.einsum('nkd,de,nke->nk', d, self.precision, d)
        p = np.exp(a - a.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)

    def predict(self, x):
        return self.posterior(x) @ self.centroids
