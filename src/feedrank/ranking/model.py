"""Ranker training, persistence, and the load-time safety checks.

An artifact bundles the model with the exact :class:`FeatureParams` it was
trained under and the hash of the feature spec. Serving refuses to load a model
whose hash does not match the code it is running (see
:func:`RankerArtifact.load`). Without that check, a feature edit that nobody
retrains against degrades silently: the service keeps returning plausible
scores computed from a vector the model never saw.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from feedrank.features.contract import (
    CATEGORICAL_FEATURES,
    FEATURE_ORDER,
    FEATURE_SPEC_VERSION,
    FeatureParams,
    spec_hash,
)

log = logging.getLogger(__name__)

CATEGORICAL_INDICES = [FEATURE_ORDER.index(c) for c in CATEGORICAL_FEATURES]


def _logit(p: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


@dataclass
class RankerArtifact:
    """A trained ranker plus everything needed to reproduce its input."""

    kind: str                       # "lightgbm" | "dcnv2"
    model: Any
    params: FeatureParams
    feature_order: tuple[str, ...]
    spec: str
    category_vocab: dict[str, int]
    subcategory_vocab: dict[str, int]
    metrics: dict[str, Any]
    calibration: dict[str, Any]
    # Platt scaling fitted on a held-out slice: {"a": float, "b": float}.
    # None means the raw model output is already taken as a probability.
    calibrator: dict[str, float] | None = None

    # -- inference ----------------------------------------------------------

    def predict_raw(self, X: np.ndarray) -> np.ndarray:
        """The model's own output, before any calibration."""
        X = np.ascontiguousarray(X, dtype=np.float32)
        if X.shape[1] != len(self.feature_order):
            raise ValueError(
                f"expected {len(self.feature_order)} features, got {X.shape[1]}"
            )
        if self.kind == "lightgbm":
            return np.asarray(self.model.predict(X), dtype=np.float64)
        if self.kind == "dcnv2":
            import torch

            self.model.eval()
            with torch.no_grad():
                out = self.model(torch.from_numpy(X)).squeeze(-1)
                return torch.sigmoid(out).numpy().astype(np.float64)
        raise ValueError(f"unknown ranker kind {self.kind!r}")

    def apply_calibration(self, raw: np.ndarray) -> np.ndarray:
        """Map raw scores to calibrated probabilities.

        Monotone, so it cannot change the ranking or any rank metric. It only
        makes the number usable as a probability -- which is what a downstream
        threshold, blend, or pacing rule needs.
        """
        if not self.calibrator:
            return raw
        a = float(self.calibrator["a"])
        b = float(self.calibrator["b"])
        return 1.0 / (1.0 + np.exp(-(a * _logit(np.asarray(raw, dtype=np.float64)) + b)))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Calibrated click probability per row. X must be in ``feature_order``."""
        return self.apply_calibration(self.predict_raw(X))

    # -- persistence --------------------------------------------------------

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        meta = {
            "kind": self.kind,
            "feature_spec_version": FEATURE_SPEC_VERSION,
            "spec_hash": self.spec,
            "feature_order": list(self.feature_order),
            "feature_params": json.loads(self.params.to_json()),
            "category_vocab": self.category_vocab,
            "subcategory_vocab": self.subcategory_vocab,
            "metrics": self.metrics,
            "calibration": self.calibration,
            "calibrator": self.calibrator,
        }
        (directory / "ranker_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if self.kind == "lightgbm":
            self.model.save_model(str(directory / "ranker_lgbm.txt"))
        else:
            import torch

            torch.save(
                {"state_dict": self.model.state_dict(), "config": self.model.config},
                directory / "ranker_dcnv2.pt",
            )

    @classmethod
    def load(cls, directory: Path, *, strict: bool = True) -> "RankerArtifact":
        directory = Path(directory)
        meta = json.loads((directory / "ranker_meta.json").read_text(encoding="utf-8"))
        params = FeatureParams(**meta["feature_params"])

        expected = spec_hash(params)
        if meta["spec_hash"] != expected:
            msg = (
                f"feature spec mismatch: artifact was trained against "
                f"{meta['spec_hash']}, this code computes {expected}. The "
                f"feature definitions changed since training -- retrain before serving."
            )
            if strict:
                raise RuntimeError(msg)
            log.warning(msg)

        kind = meta["kind"]
        if kind == "lightgbm":
            import lightgbm as lgb

            model = lgb.Booster(model_file=str(directory / "ranker_lgbm.txt"))
        else:
            import torch

            blob = torch.load(directory / "ranker_dcnv2.pt", map_location="cpu", weights_only=False)
            model = DCNv2(**blob["config"])
            model.load_state_dict(blob["state_dict"])
            model.eval()

        return cls(
            kind=kind,
            model=model,
            params=params,
            feature_order=tuple(meta["feature_order"]),
            spec=meta["spec_hash"],
            category_vocab=meta["category_vocab"],
            subcategory_vocab=meta["subcategory_vocab"],
            metrics=meta["metrics"],
            calibration=meta["calibration"],
            calibrator=meta.get("calibrator"),
        )


def load_ranker(directory: Path, *, strict: bool = True) -> RankerArtifact:
    return RankerArtifact.load(directory, strict=strict)


def fit_platt(raw_scores: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Fit ``sigmoid(a * logit(p) + b)`` on a held-out slice.

    Must be fitted on data the model did not train on. Fitting on training
    predictions produces a calibrator tuned to the model's overconfidence on
    rows it has memorised, which is not the overconfidence it exhibits in
    production.

    Two parameters only, deliberately: isotonic regression fits the calibration
    slice better but needs far more data to avoid overfitting its own steps,
    and on a slice this size that trade goes the wrong way.
    """
    from sklearn.linear_model import LogisticRegression

    x = _logit(np.asarray(raw_scores, dtype=np.float64)).reshape(-1, 1)
    y = np.asarray(labels, dtype=np.int32)
    if len(np.unique(y)) < 2:
        raise ValueError("calibration slice contains a single class")
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr.fit(x, y)
    return {"a": float(lr.coef_[0][0]), "b": float(lr.intercept_[0])}


# ---------------------------------------------------------------------------
# LightGBM
# ---------------------------------------------------------------------------

def _train_lightgbm(X, y, X_dev, y_dev, cfg, seed: int):
    import lightgbm as lgb

    train_set = lgb.Dataset(X, label=y, categorical_feature=CATEGORICAL_INDICES, free_raw_data=False)
    dev_set = lgb.Dataset(
        X_dev, label=y_dev, categorical_feature=CATEGORICAL_INDICES, reference=train_set,
        free_raw_data=False,
    )
    params = {
        "objective": "binary",
        "metric": ["auc", "binary_logloss"],
        "learning_rate": cfg.learning_rate,
        "num_leaves": cfg.num_leaves,
        "min_child_samples": cfg.min_child_samples,
        "bagging_fraction": cfg.subsample,
        "bagging_freq": 1,
        "feature_fraction": cfg.colsample_bytree,
        "verbose": -1,
        "seed": seed,
        "num_threads": 0,
    }
    booster = lgb.train(
        params,
        train_set,
        num_boost_round=cfg.n_estimators,
        valid_sets=[dev_set],
        valid_names=["dev"],
        callbacks=[
            lgb.early_stopping(cfg.early_stopping_rounds, verbose=False),
            lgb.log_evaluation(period=100),
        ],
    )
    return booster


# ---------------------------------------------------------------------------
# DCNv2
# ---------------------------------------------------------------------------

class DCNv2:
    """Deep & Cross Network v2 over the dense feature vector.

    Defined lazily as a plain class wrapper so that importing this module does
    not require torch; the real ``nn.Module`` is constructed on first use.
    """

    def __new__(cls, *args, **kwargs):
        return _build_dcnv2(*args, **kwargs)


def _build_dcnv2(n_features: int, cross_layers: int = 3, hidden: tuple[int, ...] = (256, 128),
                 dropout: float = 0.1):
    import torch
    from torch import nn

    class _CrossNetV2(nn.Module):
        """Low-rank-free DCNv2 cross layers: x_{l+1} = x_0 * (W x_l + b) + x_l.

        The elementwise product with ``x_0`` is what gives an explicit degree-l
        feature interaction after l layers -- the reason to use this over a
        plain MLP on tabular ranking features, where the useful signal is
        largely in products like (category affinity x item freshness).
        """

        def __init__(self, dim: int, depth: int):
            super().__init__()
            self.layers = nn.ModuleList(nn.Linear(dim, dim) for _ in range(depth))

        def forward(self, x0):
            x = x0
            for layer in self.layers:
                x = x0 * layer(x) + x
            return x

    class _DCNv2(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = {
                "n_features": n_features,
                "cross_layers": cross_layers,
                "hidden": tuple(hidden),
                "dropout": dropout,
            }
            self.norm = nn.BatchNorm1d(n_features)
            self.cross = _CrossNetV2(n_features, cross_layers)
            deep: list[nn.Module] = []
            prev = n_features
            for h in hidden:
                deep += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
                prev = h
            self.deep = nn.Sequential(*deep)
            # Parallel structure: cross and deep towers are concatenated.
            self.head = nn.Linear(n_features + prev, 1)

        def forward(self, x):
            x = self.norm(x)
            return self.head(torch.cat([self.cross(x), self.deep(x)], dim=1))

    return _DCNv2()


def _train_dcnv2(X, y, X_dev, y_dev, cfg, seed: int):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    from feedrank.ranking.metrics import _auc

    torch.manual_seed(seed)

    # Standardise on train statistics only; dev must not inform the scaler.
    mu = X.mean(axis=0, keepdims=True)
    sigma = X.std(axis=0, keepdims=True)
    sigma[sigma < 1e-6] = 1.0

    def prep(a):
        return torch.from_numpy(((a - mu) / sigma).astype(np.float32))

    model = _build_dcnv2(
        X.shape[1], cfg.dcn_cross_layers, tuple(cfg.dcn_hidden), cfg.dcn_dropout
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.dcn_lr, weight_decay=1e-5)
    # Feed data is heavily imbalanced; weight positives so the gradient is not
    # dominated by the ~96% of rows that are non-clicks.
    pos_weight = torch.tensor([(len(y) - y.sum()) / max(y.sum(), 1)], dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    loader = DataLoader(
        TensorDataset(prep(X), torch.from_numpy(y.astype(np.float32))),
        batch_size=cfg.dcn_batch_size,
        shuffle=True,
        drop_last=True,
    )
    Xd = prep(X_dev)

    best_auc, best_state = -1.0, None
    for epoch in range(cfg.dcn_epochs):
        model.train()
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb).squeeze(-1), yb)
            loss.backward()
            opt.step()
            total += float(loss) * len(xb)
        model.eval()
        with torch.no_grad():
            dev_scores = torch.sigmoid(model(Xd).squeeze(-1)).numpy()
        auc = _auc(y_dev.astype(np.float64), dev_scores.astype(np.float64))
        log.info("epoch %d loss %.5f dev pooled-AUC %.4f", epoch + 1, total / max(1, len(y)), auc)
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    # Fold the scaler into the model so `predict` takes raw contract features
    # and serving needs no separate preprocessing step to keep in sync.
    with torch.no_grad():
        model.norm.running_mean.copy_(torch.from_numpy(mu.ravel().astype(np.float32)))
        model.norm.running_var.copy_(torch.from_numpy((sigma.ravel() ** 2).astype(np.float32)))
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def train_ranker(
    data,
    *,
    cfg,
    params: FeatureParams,
    category_vocab: dict[str, int],
    subcategory_vocab: dict[str, int],
    seed: int = 17,
    kind: str | None = None,
) -> RankerArtifact:
    kind = kind or cfg.model
    X, y = data.X_train, data.y_train
    X_dev, y_dev = data.X_dev, data.y_dev
    log.info("training %s on %d rows (%d features)", kind, len(X), X.shape[1])

    if kind == "lightgbm":
        model = _train_lightgbm(X, y, X_dev, y_dev, cfg, seed)
    elif kind == "dcnv2":
        model = _train_dcnv2(X, y, X_dev, y_dev, cfg, seed)
    else:
        raise ValueError(f"unknown ranker kind {kind!r}")

    return RankerArtifact(
        kind=kind,
        model=model,
        params=params,
        feature_order=FEATURE_ORDER,
        spec=spec_hash(params),
        category_vocab=category_vocab,
        subcategory_vocab=subcategory_vocab,
        metrics={},
        calibration={},
    )
