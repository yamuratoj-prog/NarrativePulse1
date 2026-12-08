"""Сравнение «до обучения» (базовые правила) и «после обучения под автора»."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from app.domain.rules import detect_candidates, segment_text
from app.ml.features import build_profile, issue_vector
from app.ml.learner import AuthorStyleLearner, FeedbackSample
from app.ml.seed_data import SimulatedAuthor, generate_document


@dataclass
class LabeledIssue:
    x: list[float]
    trigger: float
    issue_type: str
    action: str


def collect_labeled(seed_start: int, n_docs: int, author: SimulatedAuthor,
                    thresholds: dict[str, float] | None = None) -> list[LabeledIssue]:
    out: list[LabeledIssue] = []
    for s in range(seed_start, seed_start + n_docs):
        profile = build_profile(segment_text(generate_document(s)))
        for c in detect_candidates(profile, thresholds):
            x = issue_vector(profile, c.segment_index, c.type, c.trigger)
            act = author.decide(c.type, c.trigger, profile.seg_metrics[c.segment_index])
            out.append(LabeledIssue(x, c.trigger, c.type, act))
    return out


def precision_at_k(scores: np.ndarray, y: np.ndarray, k: int) -> float:
    if len(y) == 0:
        return 0.0
    idx = np.argsort(-scores)[:k]
    return float(y[idx].mean())


def compare_on(learner: AuthorStyleLearner, eval_items: list[LabeledIssue], k: int = 10) -> dict[str, Any]:
    """Базовые правила (ранжирование по trigger) против персонализированного приоритета."""
    if not eval_items:
        return {"n_eval": 0}
    y = np.array([1 if i.action == "accepted" else 0 for i in eval_items])
    trig = np.array([i.trigger for i in eval_items])
    p = learner.predict_proba([i.x for i in eval_items])
    prio = np.array([learner.priority(t, pp) for t, pp in zip(trig, p)])
    both = len(set(y.tolist())) == 2
    return {
        "n_eval": int(len(y)), "accept_rate": float(y.mean()), "k": k,
        "baseline_auc": float(roc_auc_score(y, trig)) if both else None,
        "learned_auc": float(roc_auc_score(y, prio)) if both else None,
        "baseline_precision_at_k": precision_at_k(trig, y, k),
        "learned_precision_at_k": precision_at_k(prio, y, k),
    }


def simulate_training(learner: AuthorStyleLearner, n_docs: int = 12, seed: int = 100,
                      author: SimulatedAuthor | None = None) -> int:
    """Прогрев: симулированный автор оценивает замечания, модель дообучается. Возвращает число примеров."""
    author = author or SimulatedAuthor()
    n = 0
    for item in collect_labeled(seed, n_docs, author, learner.thresholds):
        learner.update(FeedbackSample(x=item.x, action=item.action, issue_type=item.issue_type, trigger=item.trigger))
        n += 1
    return n


def type_breakdown(items: list[LabeledIssue]) -> dict[str, Any]:
    """Доля принятых замечаний и средний триггер по типам (pandas)."""
    if not items:
        return {}
    df = pd.DataFrame({"type": [i.issue_type for i in items], "trigger": [i.trigger for i in items],
                       "accepted": [1.0 if i.action == "accepted" else 0.0 for i in items]})
    g = df.groupby("type").agg(n=("accepted", "size"), accept_rate=("accepted", "mean"), mean_trigger=("trigger", "mean"))
    return {k: {kk: round(float(vv), 3) for kk, vv in row.items()} for k, row in g.round(3).iterrows()}


def run_experiment(train_docs: int = 20, eval_docs: int = 10, seed: int = 1000) -> dict[str, Any]:
    """Полный офлайн-эксперимент: baseline vs learner на отложенных документах."""
    author = SimulatedAuthor(seed=7)
    learner = AuthorStyleLearner("experiment")
    eval_items = collect_labeled(seed + 5000, eval_docs, SimulatedAuthor(seed=8))
    before = compare_on(learner, eval_items)
    n = simulate_training(learner, train_docs, seed, author)
    after = compare_on(learner, eval_items)
    return {"trained_on": n, "before": before, "after": after, "per_type": type_breakdown(eval_items),
            "model": learner.diagnostics()}
