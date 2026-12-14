"""Steps 4-5 - Segmentation: k-means and a Bernoulli mixture (latent class) model on 0/1 behaviour.

Both use survey weights. k is chosen on fit (silhouette for k-means, BIC for the mixture),
on stability under resampling (adjusted Rand index), and on whether segments are big enough
to act on.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

from src import config


def kmeans(X, w, k, seed=config.RANDOM_STATE):
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X, sample_weight=w)


class BernoulliMixture:
    """Latent class model for binary data, fitted by EM with survey weights.

    P(x) = sum_k pi_k * prod_j theta_kj^x_j (1 - theta_kj)^(1 - x_j)
    """

    def __init__(self, k, n_init=4, max_iter=300, tol=1e-6, seed=config.RANDOM_STATE):
        self.k, self.n_init, self.max_iter, self.tol, self.seed = k, n_init, max_iter, tol, seed

    def _log_resp(self, X):
        t = np.clip(self.theta, 1e-6, 1 - 1e-6)
        ll = X @ np.log(t).T + (1 - X) @ np.log(1 - t).T + np.log(self.pi)
        m = ll.max(axis=1, keepdims=True)
        lse = m + np.log(np.exp(ll - m).sum(axis=1, keepdims=True))
        return ll - lse, lse.ravel()

    def fit(self, X, w):
        X, w = np.asarray(X, float), np.asarray(w, float)
        w = w / w.mean()
        rng = np.random.default_rng(self.seed)
        best = -np.inf
        for _ in range(self.n_init):
            start = kmeans(X, w, self.k, seed=int(rng.integers(1e6))).labels_
            r = np.eye(self.k)[start] * 0.9 + 0.1 / self.k
            prev = -np.inf
            for _ in range(self.max_iter):
                rw = r * w[:, None]
                nk = rw.sum(axis=0) + 1e-9
                self.pi = nk / nk.sum()
                self.theta = (rw.T @ X + 1) / (nk[:, None] + 2)      # Beta(1,1) prior keeps it off 0 and 1
                lr, lse = self._log_resp(X)
                r = np.exp(lr)
                ll = float((w * lse).sum())
                if ll - prev < self.tol * abs(ll):
                    break
                prev = ll
            if ll > best:
                best, keep = ll, (self.pi.copy(), self.theta.copy())
        self.pi, self.theta = keep
        self.loglik = best
        n, d = X.shape
        self.bic = -2 * best + (self.k - 1 + self.k * d) * np.log(n)
        return self

    def predict_proba(self, X):
        return np.exp(self._log_resp(np.asarray(X, float))[0])

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)


def stability(fit_predict, X, w, reps=config.BOOTSTRAPS, seed=0) -> float:
    """Mean adjusted Rand index between the full-data segments and segments from bootstrap refits."""
    rng = np.random.default_rng(seed)
    ref = fit_predict(X, w, None)
    scores = []
    for _ in range(reps):
        idx = rng.integers(0, len(X), len(X))
        lab = fit_predict(X[idx], w[idx], X)
        scores.append(adjusted_rand_score(ref, lab))
    return float(np.mean(scores))


def compare_k(X, w, ks=config.K_RANGE, sample=6000, reps=config.BOOTSTRAPS) -> dict:
    rng = np.random.default_rng(config.RANDOM_STATE)
    sil_idx = rng.choice(len(X), min(sample, len(X)), replace=False)
    out = {}
    for k in ks:
        km = kmeans(X, w, k)
        bm = BernoulliMixture(k).fit(X, w)
        km_fp = lambda Xb, wb, Xall, k=k: (lambda m: m.predict(X if Xall is None else Xall))(kmeans(Xb, wb, k, seed=1))
        bm_fp = lambda Xb, wb, Xall, k=k: (lambda m: m.predict(X if Xall is None else Xall))(BernoulliMixture(k, n_init=2).fit(Xb, wb))
        lab_b = bm.predict(X)
        share = np.bincount(lab_b, weights=w, minlength=k) / w.sum()
        out[k] = {
            "kmeans_silhouette": float(silhouette_score(X[sil_idx], km.labels_[sil_idx], metric="hamming")),
            "kmeans_stability_ari": stability(km_fp, X, w, reps),
            "mixture_bic": float(bm.bic),
            "mixture_silhouette": float(silhouette_score(X[sil_idx], lab_b[sil_idx], metric="hamming")),
            "mixture_stability_ari": stability(bm_fp, X, w, reps),
            "mixture_smallest_segment_share": float(share.min()),
            "mixture_mean_max_posterior": float(bm.predict_proba(X).max(axis=1).mean()),
        }
    return out
