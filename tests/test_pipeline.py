import numpy as np

from src import data, personas, segment


def _two_groups(n=400, seed=0):
    """Two clear groups of yes/no answers."""
    rng = np.random.default_rng(seed)
    a = (rng.random((n, 6)) < [0.9, 0.9, 0.9, 0.1, 0.1, 0.1]).astype(float)
    b = (rng.random((n, 6)) < [0.1, 0.1, 0.1, 0.9, 0.9, 0.9]).astype(float)
    return np.vstack([a, b]), np.r_[np.zeros(n), np.ones(n)]


def test_mixture_recovers_two_groups():
    X, truth = _two_groups()
    m = segment.BernoulliMixture(2, n_init=2).fit(X, np.ones(len(X)))
    lab = m.predict(X)
    agree = max((lab == truth).mean(), (lab != truth).mean())
    assert agree > 0.97
    assert np.allclose(m.predict_proba(X).sum(axis=1), 1)
    assert np.isclose(m.pi.sum(), 1)


def test_more_segments_lower_bic_on_two_group_data_stops():
    X, _ = _two_groups()
    w = np.ones(len(X))
    b1 = segment.BernoulliMixture(1, n_init=1).fit(X, w).bic
    b2 = segment.BernoulliMixture(2, n_init=2).fit(X, w).bic
    assert b2 < b1


def test_weights_shift_segment_shares():
    X, truth = _two_groups()
    w = np.where(truth == 0, 3.0, 1.0)
    m = segment.BernoulliMixture(2, n_init=2).fit(X, w)
    assert np.isclose(sorted(m.pi)[1], 0.75, atol=0.03)


def test_naming_is_by_behaviour_not_position():
    f = {n: i for i, n in enumerate(data.FEATURES)}
    theta = np.full((5, len(data.FEATURES)), 0.3)
    theta[2, [f["NSSF"], f["Saves for old age"]]] = 0.9                      # salaried
    theta[0, f["Mobile money"]] = 0.2                                        # offline
    theta[0, f["Informal loan (shop, friends, moneylender)"]] = 0.1
    theta[4, [f["Smartphone"], f["Has defaulted on a loan"], f["Hustler Fund"]]] = 0.9   # stretched borrower
    theta[1, f["Smartphone"]] = 0.9                                          # digital saver
    theta[1, f["Has defaulted on a loan"]] = 0.0
    names = personas.name_segments(theta)
    assert names == ["Offline and left out", "Debt-free digital saver", "Salaried planner",
                     "Community borrower", "Stretched digital borrower"]
    assert sorted(names) == sorted(personas.NAMES)
