"""T0.4: common PCA / Linear Probe / CCA / UMAP utilities, shared by Exp1/Exp3/Exp5.

Sanity check (roadmap exit criterion): probes must show chance-level performance
on random hidden states -- this is the negative control run at the bottom of
this file under `if __name__ == "__main__"`.
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.cross_decomposition import CCA


def pca_time_direction(hidden_states: np.ndarray, n_components: int = 10):
    """hidden_states: (n_samples, d_model). Returns fitted PCA + explained variance ratios."""
    pca = PCA(n_components=n_components)
    pca.fit(hidden_states)
    return pca, pca.explained_variance_ratio_


def linear_probe_accuracy(hidden_states: np.ndarray, labels: np.ndarray, cv: int = 5, seed: int = 0):
    """Binary/categorical probe (e.g. future vs past). Returns mean CV accuracy vs. chance level."""
    clf = LogisticRegression(max_iter=1000, random_state=seed)
    scores = cross_val_score(clf, hidden_states, labels, cv=cv)
    n_classes = len(np.unique(labels))
    chance = 1.0 / n_classes
    return {"mean_accuracy": float(scores.mean()), "std": float(scores.std()), "chance_level": chance, "folds": scores.tolist()}


def year_regression(hidden_states: np.ndarray, years: np.ndarray, test_size: float = 0.2, seed: int = 0):
    """Exp3: Hidden -> Year regression. Returns R^2, MAE, and the fitted model."""
    X_train, X_test, y_train, y_test = train_test_split(hidden_states, years, test_size=test_size, random_state=seed)
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    r2 = model.score(X_test, y_test)
    mae = float(np.mean(np.abs(preds - y_test)))
    return {"r2": float(r2), "mae": mae, "model": model, "n_test": len(y_test)}


def cca_alignment(hidden_a: np.ndarray, hidden_b: np.ndarray, n_components: int = 5):
    """CCA between two representation sets (e.g. Dataset A vs Dataset C activations)."""
    cca = CCA(n_components=n_components)
    a_c, b_c = cca.fit_transform(hidden_a, hidden_b)
    correlations = [np.corrcoef(a_c[:, i], b_c[:, i])[0, 1] for i in range(n_components)]
    return {"correlations": correlations, "model": cca}


def temporal_entropy(proba: np.ndarray) -> np.ndarray:
    """H_time = H(p(year|h)) per-sample Shannon entropy of a softmax year-classifier output.
    proba: (n_samples, n_year_bins). Returns (n_samples,) entropy in nats.
    """
    eps = 1e-12
    p = np.clip(proba, eps, 1.0)
    return -np.sum(p * np.log(p), axis=1)


def _negative_control_sanity_check():
    """T0.4 exit criterion: probes on pure noise must sit at chance level."""
    rng = np.random.default_rng(0)
    n, d = 400, 64
    hidden = rng.normal(size=(n, d))
    labels = rng.integers(0, 2, size=n)  # uncorrelated with hidden by construction
    years = rng.uniform(1900, 2025, size=n)

    probe_result = linear_probe_accuracy(hidden, labels)
    reg_result = year_regression(hidden, years)

    print("Negative control (random hidden states):")
    print(f"  linear probe accuracy: {probe_result['mean_accuracy']:.3f} (chance={probe_result['chance_level']:.3f})")
    print(f"  year regression R^2:   {reg_result['r2']:.3f} (expect ~0 or negative)")

    assert abs(probe_result["mean_accuracy"] - probe_result["chance_level"]) < 0.15, (
        "probe accuracy deviates too far from chance on random data -- check for leakage"
    )
    assert reg_result["r2"] < 0.15, "regression R^2 too high on random data -- check for leakage"
    print("PASS: probes are at chance level on synthetic noise (no leakage detected)")


if __name__ == "__main__":
    _negative_control_sanity_check()
