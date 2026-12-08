"""Тесты цикла обучения на фидбэке, персонализации и защиты от деградации."""
from __future__ import annotations

import tempfile

import numpy as np

from app.ml.baseline import collect_labeled, compare_on, simulate_training
from app.ml.features import N_FEATURES
from app.ml.learner import AuthorStyleLearner, FeedbackSample, LearnerConfig
from app.ml.seed_data import SimulatedAuthor


def _sample(rng: np.random.Generator, label: int | None = None, issue_type: str = "pacing_drop",
            trigger: float = 0.5) -> FeedbackSample:
    x = rng.normal(size=N_FEATURES)
    y = int(x[0] > 0) if label is None else label
    return FeedbackSample(x=x.tolist(), action="accepted" if y else "rejected", issue_type=issue_type, trigger=trigger)


def test_learning_improves_ranking_over_baseline_rules() -> None:
    learner = AuthorStyleLearner("t")
    eval_items = collect_labeled(5000, 8, SimulatedAuthor(seed=8))
    n = simulate_training(learner, n_docs=20, seed=1000)
    assert n > 50
    res = compare_on(learner, eval_items)
    assert res["learned_auc"] > res["baseline_auc"] + 0.05
    assert res["learned_precision_at_k"] >= res["baseline_precision_at_k"]
    assert learner.version > 0 and learner.blend_weight() > 0.5


def test_thresholds_adapt_to_accept_and_reject() -> None:
    learner = AuthorStyleLearner("t")
    rng = np.random.default_rng(0)
    base = dict(learner.thresholds)
    for _ in range(8):
        learner.update(_sample(rng, 0, "lexical_stagnation", 0.5))
        learner.update(_sample(rng, 1, "long_exposition", 0.5))
    assert learner.thresholds["lexical_stagnation"] > base["lexical_stagnation"]
    assert learner.thresholds["long_exposition"] < base["long_exposition"]
    assert learner.diagnostics()["type_stats"]["lexical_stagnation"]["accept_rate"] == 0.0


def test_priority_is_prior_before_training_and_blended_after() -> None:
    learner = AuthorStyleLearner("t")
    assert learner.priority(0.6, 0.5) == 0.6
    rng = np.random.default_rng(1)
    for _ in range(60):
        learner.update(_sample(rng))
    assert 0 < learner.blend_weight() <= learner.cfg.max_blend
    assert learner.priority(0.1, 0.9) > 0.1


def test_degradation_guard_rolls_back_bad_updates() -> None:
    # tolerance < 0 требует улучшения на holdout; почти любое обновление отклоняется
    learner = AuthorStyleLearner("t", LearnerConfig(tolerance=-0.99, min_holdout=4))
    rng = np.random.default_rng(2)
    for _ in range(30):
        learner.update(_sample(rng))
    version_before = learner.version
    rejected_before = learner.rejected_updates
    reports = [learner.update(_sample(rng)) for _ in range(20)]
    train_reports = [r for r in reports if r.target == "train"]
    assert train_reports and all(not r.applied for r in train_reports)
    assert learner.version == version_before
    assert learner.rejected_updates == rejected_before + len(train_reports)


def test_guard_inactive_until_holdout_is_big_enough_and_model_learns() -> None:
    learner = AuthorStyleLearner("t")
    rng = np.random.default_rng(3)
    for _ in range(150):
        learner.update(_sample(rng))
    test = [_sample(rng) for _ in range(200)]
    p = learner.predict_proba([s.x for s in test])
    acc = float(((p >= 0.5) == np.array([s.label == 1 for s in test])).mean())
    assert acc > 0.75 and learner.version > 10


def test_save_load_and_rollback_restore_predictions() -> None:
    rng = np.random.default_rng(4)
    probe = [_sample(rng).x for _ in range(5)]
    with tempfile.TemporaryDirectory() as d:
        learner = AuthorStyleLearner("anna")
        for _ in range(40):
            learner.update(_sample(rng))
        path = learner.save(d)
        saved_version, saved_p = learner.version, learner.predict_proba(probe)
        for _ in range(40):
            learner.update(_sample(rng, label=0))  # дрейф вкуса автора
        assert not np.allclose(learner.predict_proba(probe), saved_p)
        learner.rollback_to(path)
        assert learner.version == saved_version and learner.rollbacks == 1
        assert np.allclose(learner.predict_proba(probe), saved_p)
        fresh = AuthorStyleLearner("anna")
        assert fresh.load(d) and np.allclose(fresh.predict_proba(probe), saved_p)


def test_edit_feedback_updates_style_profile() -> None:
    learner = AuthorStyleLearner("t")
    rng = np.random.default_rng(5)
    s = _sample(rng, 1)
    s.action = "edited"
    s.original_text = "Это очень длинное и тягучее предложение, которое тянется и тянется без конца и края, не давая вздохнуть."
    s.edited_text = "Он остановился. Вдохнул. Пошёл дальше."
    learner.update(s)
    d = learner.diagnostics()
    assert d["profile"]["n_edits"] == 1.0 and d["profile"]["shift_mean_sent"] < 0
