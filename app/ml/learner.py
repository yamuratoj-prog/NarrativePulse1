"""AuthorStyleLearner: онлайн-обучение предпочтений автора с защитой от деградации."""
from __future__ import annotations

import copy
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

from app.domain.entities import ISSUE_TYPES, FeedbackAction
from app.domain.metrics import clamp
from app.domain.rules import DEFAULT_THRESHOLDS, THRESHOLD_BOUNDS
from app.ml.features import FEATURE_NAMES, N_FEATURES, text_style_vector

POSITIVE_ACTIONS = {FeedbackAction.ACCEPTED.value, FeedbackAction.EDITED.value}


@dataclass
class LearnerConfig:
    min_samples_for_model: int = 12   # до этого порога вклад модели в ранжирование мал
    holdout_every: int = 5            # каждый 5-й пример уходит в отложенный буфер
    min_holdout: int = 8              # минимум примеров для работы защиты от деградации
    tolerance: float = 0.05           # допустимый рост log-loss на holdout
    replay_size: int = 32             # размер реплей-батча из памяти
    alpha: float = 1e-3               # L2-регуляризация SGD
    prior_strength: float = 20.0      # n0 в блендинге prior/модель
    max_blend: float = 0.85
    threshold_lr: float = 0.04
    profile_ema: float = 0.25
    keep_versions: int = 20
    memory_cap: int = 2000
    holdout_cap: int = 200
    seed: int = 0


@dataclass
class FeedbackSample:
    x: list[float]
    action: str
    issue_type: str
    trigger: float
    original_text: str | None = None
    edited_text: str | None = None

    @property
    def label(self) -> int:
        return 1 if self.action in POSITIVE_ACTIONS else 0

    @property
    def weight(self) -> float:
        return 0.7 if self.action == FeedbackAction.EDITED.value else 1.0


@dataclass
class UpdateReport:
    version: int
    applied: bool
    reason: str
    target: str  # train | holdout
    n_train: int
    n_holdout: int
    loss_before: float | None = None
    loss_after: float | None = None
    acc_after: float | None = None
    thresholds: dict[str, float] = field(default_factory=dict)


def _evaluate(scaler: StandardScaler, clf: SGDClassifier, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    if len(y) == 0:
        return {"logloss": float("nan"), "acc": float("nan"), "brier": float("nan"), "n": 0.0}
    if not hasattr(clf, "coef_"):
        p = np.full(len(y), 0.5)
    else:
        p = clf.predict_proba(scaler.transform(x))[:, 1]
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "logloss": float(log_loss(y, p, labels=[0, 1])),
        "acc": float(((p >= 0.5) == (y == 1)).mean()),
        "brier": float(np.mean((p - y) ** 2)),
        "n": float(len(y)),
    }


class AuthorStyleLearner:
    def __init__(self, author_id: str = "default", config: LearnerConfig | None = None) -> None:
        self.author_id = author_id
        self.cfg = config or LearnerConfig()
        self._rng = np.random.default_rng(self.cfg.seed)
        self._reset_state()

    # ---------- состояние ----------
    def _new_clf(self) -> SGDClassifier:
        return SGDClassifier(loss="log_loss", penalty="l2", alpha=self.cfg.alpha, random_state=self.cfg.seed,
                             learning_rate="constant", eta0=0.05)

    def _reset_state(self) -> None:
        self.scaler = StandardScaler()
        self.clf = self._new_clf()
        self.calibrator: LogisticRegression | None = None
        self.train_x: deque[list[float]] = deque(maxlen=self.cfg.memory_cap)
        self.train_y: deque[int] = deque(maxlen=self.cfg.memory_cap)
        self.hold_x: deque[list[float]] = deque(maxlen=self.cfg.holdout_cap)
        self.hold_y: deque[int] = deque(maxlen=self.cfg.holdout_cap)
        self.thresholds: dict[str, float] = dict(DEFAULT_THRESHOLDS)
        self.type_stats: dict[str, dict[str, int]] = {t: {"accepted": 0, "rejected": 0, "edited": 0} for t in ISSUE_TYPES}
        self.profile: dict[str, float] = {"n_edits": 0.0}
        self.n_seen = 0
        self.version = 0
        self.rejected_updates = 0
        self.rollbacks = 0
        self.history: list[dict[str, Any]] = []

    def to_state(self) -> dict[str, Any]:
        return {
            "author_id": self.author_id, "cfg": self.cfg, "scaler": self.scaler, "clf": self.clf,
            "calibrator": self.calibrator, "train_x": list(self.train_x), "train_y": list(self.train_y),
            "hold_x": list(self.hold_x), "hold_y": list(self.hold_y), "thresholds": self.thresholds,
            "type_stats": self.type_stats, "profile": self.profile, "n_seen": self.n_seen,
            "version": self.version, "rejected_updates": self.rejected_updates, "rollbacks": self.rollbacks,
            "history": self.history,
        }

    def load_state(self, s: dict[str, Any]) -> None:
        self.scaler, self.clf, self.calibrator = s["scaler"], s["clf"], s["calibrator"]
        self.train_x = deque(s["train_x"], maxlen=self.cfg.memory_cap)
        self.train_y = deque(s["train_y"], maxlen=self.cfg.memory_cap)
        self.hold_x = deque(s["hold_x"], maxlen=self.cfg.holdout_cap)
        self.hold_y = deque(s["hold_y"], maxlen=self.cfg.holdout_cap)
        self.thresholds, self.type_stats, self.profile = s["thresholds"], s["type_stats"], s["profile"]
        self.n_seen, self.version = s["n_seen"], s["version"]
        self.rejected_updates, self.rollbacks, self.history = s["rejected_updates"], s["rollbacks"], s["history"]

    # ---------- предсказание ----------
    @property
    def is_fitted(self) -> bool:
        return hasattr(self.clf, "coef_") and len(self.train_y) >= 2

    def predict_proba(self, x: list[list[float]] | np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=float).reshape(-1, N_FEATURES)
        if not self.is_fitted:
            return np.full(len(arr), 0.5)
        z = self.scaler.transform(arr)
        if self.calibrator is not None:
            return self.calibrator.predict_proba(self.clf.decision_function(z).reshape(-1, 1))[:, 1]
        return self.clf.predict_proba(z)[:, 1]

    def blend_weight(self) -> float:
        n = len(self.train_y)
        if n < self.cfg.min_samples_for_model:
            return 0.0
        return min(self.cfg.max_blend, n / (n + self.cfg.prior_strength))

    def priority(self, trigger: float, p_accept: float) -> float:
        """Приоритет = смесь базовой силы срабатывания (prior) и персонализированной вероятности принятия."""
        w = self.blend_weight()
        return float(w * p_accept + (1 - w) * trigger)

    # ---------- обучение ----------
    def update(self, sample: FeedbackSample) -> UpdateReport:
        self.n_seen += 1
        self._update_thresholds(sample)
        self._update_profile(sample)
        y = sample.label
        if self.n_seen % self.cfg.holdout_every == 0:
            self.hold_x.append(sample.x)
            self.hold_y.append(y)
            m = self._holdout_metrics()
            self._record(m)
            return self._report(True, "holdout: пример отложен для валидации", "holdout", m)

        x_new = np.asarray([sample.x], dtype=float)
        self.train_x.append(sample.x)
        self.train_y.append(y)
        scaler_c = copy.deepcopy(self.scaler)
        clf_c = copy.deepcopy(self.clf)
        scaler_c.partial_fit(x_new)
        mem_x, mem_y = np.asarray(self.train_x, dtype=float), np.asarray(self.train_y)
        k = min(self.cfg.replay_size, len(mem_y) - 1)
        idx = self._rng.choice(len(mem_y) - 1, size=k, replace=False) if k > 0 else np.array([], dtype=int)
        bx = np.vstack([x_new, mem_x[idx]]) if k > 0 else x_new
        by = np.concatenate([[y], mem_y[idx]])
        bw = np.concatenate([[sample.weight], np.ones(len(idx))])
        clf_c.partial_fit(scaler_c.transform(bx), by, classes=[0, 1], sample_weight=bw)

        hx, hy = np.asarray(self.hold_x, dtype=float), np.asarray(self.hold_y)
        before = _evaluate(self.scaler, self.clf, hx, hy) if len(hy) else None
        after = _evaluate(scaler_c, clf_c, hx, hy) if len(hy) else None
        guard_on = len(hy) >= self.cfg.min_holdout and before is not None and after is not None
        if guard_on and after["logloss"] > before["logloss"] * (1 + self.cfg.tolerance) + 1e-9:
            self.rejected_updates += 1
            m = before
            self._record(m)
            rep = self._report(False, "откат: обновление ухудшило log-loss на holdout", "train", m)
            rep.loss_before, rep.loss_after = before["logloss"], after["logloss"]
            return rep

        self.scaler, self.clf = scaler_c, clf_c
        self.version += 1
        self._fit_calibrator()
        m = _evaluate(self.scaler, self.clf, hx, hy) if len(hy) else {"logloss": float("nan"), "acc": float("nan")}
        self._record(m)
        rep = self._report(True, "обновление принято", "train", m)
        if before is not None:
            rep.loss_before = before["logloss"]
        la = m.get("logloss")
        rep.loss_after = None if la is None or np.isnan(la) else float(la)
        return rep

    def _fit_calibrator(self) -> None:
        hy = np.asarray(self.hold_y)
        if len(hy) < 20 or len(set(hy.tolist())) < 2 or not hasattr(self.clf, "coef_"):
            return
        d = self.clf.decision_function(self.scaler.transform(np.asarray(self.hold_x, dtype=float)))
        self.calibrator = LogisticRegression(C=1.0).fit(d.reshape(-1, 1), hy)

    def _holdout_metrics(self) -> dict[str, float]:
        return _evaluate(self.scaler, self.clf, np.asarray(self.hold_x, dtype=float), np.asarray(self.hold_y))

    def _record(self, m: dict[str, float]) -> None:
        self.history.append({"n_seen": self.n_seen, "version": self.version,
                             "logloss": None if np.isnan(m.get("logloss", float("nan"))) else round(m["logloss"], 4),
                             "acc": None if np.isnan(m.get("acc", float("nan"))) else round(m["acc"], 4)})
        self.history = self.history[-300:]

    def _report(self, applied: bool, reason: str, target: str, m: dict[str, float]) -> UpdateReport:
        la = m.get("logloss")
        return UpdateReport(version=self.version, applied=applied, reason=reason, target=target,
                            n_train=len(self.train_y), n_holdout=len(self.hold_y),
                            loss_after=None if la is None or np.isnan(la) else la,
                            acc_after=None if np.isnan(m.get("acc", float("nan"))) else m.get("acc"),
                            thresholds=dict(self.thresholds))

    # ---------- адаптивные пороги и профиль стиля ----------
    def _update_thresholds(self, s: FeedbackSample) -> None:
        st = self.type_stats.setdefault(s.issue_type, {"accepted": 0, "rejected": 0, "edited": 0})
        st[s.action] = st.get(s.action, 0) + 1
        lo, hi = THRESHOLD_BOUNDS
        lr = self.cfg.threshold_lr
        cur = self.thresholds.get(s.issue_type, DEFAULT_THRESHOLDS.get(s.issue_type, 0.35))
        if s.label == 0:
            cur += lr * max(0.3, s.trigger)
        else:
            cur -= lr * max(0.3, 1.0 - s.trigger)
        self.thresholds[s.issue_type] = float(clamp(cur, lo, hi))

    def _update_profile(self, s: FeedbackSample) -> None:
        if s.action != FeedbackAction.EDITED.value or not s.edited_text or not s.original_text:
            return
        a, b = text_style_vector(s.original_text), text_style_vector(s.edited_text)
        ema = self.cfg.profile_ema
        for k in ("mean_sent", "short_ratio", "action", "mattr", "dialogue"):
            delta = b[k] - a[k]
            self.profile[f"shift_{k}"] = (1 - ema) * self.profile.get(f"shift_{k}", 0.0) + ema * delta
            self.profile[f"preferred_{k}"] = (1 - ema) * self.profile.get(f"preferred_{k}", b[k]) + ema * b[k]
        self.profile["n_edits"] = self.profile.get("n_edits", 0.0) + 1

    # ---------- версии ----------
    def save(self, directory: str | Path) -> Path:
        d = Path(directory) / self.author_id
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"v{self.version}_{self.n_seen}.joblib"
        joblib.dump(self.to_state(), path)
        joblib.dump(self.to_state(), d / "current.joblib")
        files = sorted(d.glob("v*_*.joblib"), key=lambda p: p.stat().st_mtime)
        for old in files[: -self.cfg.keep_versions]:
            old.unlink(missing_ok=True)
        return path

    def load(self, directory: str | Path) -> bool:
        p = Path(directory) / self.author_id / "current.joblib"
        if not p.exists():
            return False
        self.load_state(joblib.load(p))
        return True

    def rollback_to(self, path: str | Path) -> None:
        state = joblib.load(path)
        rollbacks = self.rollbacks + 1
        self.load_state(state)
        self.rollbacks = rollbacks
        self.history.append({"n_seen": self.n_seen, "version": self.version, "logloss": None, "acc": None,
                             "note": f"rollback {time.strftime('%H:%M:%S')}"})

    # ---------- диагностика ----------
    def diagnostics(self) -> dict[str, Any]:
        top: list[dict[str, float | str]] = []
        if hasattr(self.clf, "coef_"):
            coef = self.clf.coef_[0]
            for i in np.argsort(-np.abs(coef))[:8]:
                top.append({"feature": FEATURE_NAMES[i], "weight": round(float(coef[i]), 4)})
        rates = {}
        for t, st in self.type_stats.items():
            n = sum(st.values())
            rates[t] = {"n": n, "accept_rate": round((st["accepted"] + st["edited"]) / n, 3) if n else None, **st}
        m = self._holdout_metrics() if len(self.hold_y) else {}
        return {
            "author_id": self.author_id, "version": self.version, "n_seen": self.n_seen,
            "n_train": len(self.train_y), "n_holdout": len(self.hold_y), "blend_weight": round(self.blend_weight(), 3),
            "calibrated": self.calibrator is not None, "rejected_updates": self.rejected_updates,
            "rollbacks": self.rollbacks, "thresholds": {k: round(v, 3) for k, v in self.thresholds.items()},
            "type_stats": rates, "profile": {k: round(v, 3) for k, v in self.profile.items()},
            "holdout_metrics": {k: (None if np.isnan(v) else round(v, 4)) for k, v in m.items()},
            "top_features": top, "history": self.history[-120:],
        }
