"""Тесты ритма, напряжения, связности и сегментации."""
from __future__ import annotations

import random

import numpy as np

from app.domain import metrics as M
from app.domain.rules import detect_candidates, segment_text
from app.ml.features import FEATURE_NAMES, N_FEATURES, build_profile, issue_vector
from app.ml.seed_data import generate_document, generate_scene


def test_split_sentences_and_lengths() -> None:
    text = "Он вошёл. Она обернулась и закричала! Что ты здесь делаешь?"
    assert len(M.split_sentences(text)) == 3
    assert M.sentence_lengths(text) == [2, 4, 4]


def test_rhythm_cv_zero_for_uniform_sentences() -> None:
    r = M.rhythm_stats("Он шёл домой. Она ждала дома. Они пили чай.")
    assert r["cv"] == 0.0 and r["mean"] == 3.0


def test_mattr_and_repetition_detect_stagnation() -> None:
    stale = M.tokenize("дождь шёл дождь шёл дождь шёл " * 20)
    rich = ["".join(chr(97 + (i // 26 ** k) % 26) for k in range(4)) + "ка" for i in range(120)]
    assert M.mattr(stale) < 0.2 < M.mattr(rich)
    assert M.repetition_index(stale) > M.repetition_index(rich)


def test_entropy_bounds() -> None:
    assert M.shannon_entropy(["a", "b", "c", "d"]) == 2.0
    assert M.shannon_entropy(["a"] * 10) == 0.0
    assert M.style_entropy(np.array([1.0, 1.0, 1.0])) == 0.0
    assert M.style_entropy(np.linspace(0, 1, 60)) > 0.95


def test_adjacent_cohesion_identical_and_orthogonal() -> None:
    m = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    c = M.adjacent_cohesion(m)
    assert c[0] == 1.0 and abs(c[1] - 1.0) < 1e-9 and abs(c[2]) < 1e-9


def test_tension_curve_is_bounded_and_ranks_action_higher() -> None:
    raw = {"action": np.array([0.1, 0.3, 0.1]), "short_ratio": np.array([0.0, 0.8, 0.0]),
           "punct": np.array([0.0, 1.5, 0.1]), "mean_sent": np.array([25.0, 4.0, 22.0]),
           "dialogue": np.array([0.0, 0.5, 0.0])}
    t = M.tension_curve(raw, smooth=1)
    assert ((t >= 0) & (t <= 1)).all() and t[1] > t[0] and t[1] > t[2]


def test_action_scene_has_higher_tension_than_exposition() -> None:
    r = random.Random(1)
    text = "\n\n".join([generate_scene("exposition", r), generate_scene("action", r), generate_scene("exposition", r)])
    segs = segment_text(text, min_words=5)
    assert len(segs) == 3
    prof = build_profile(segs)
    assert prof.tension[1] > prof.tension[0] and prof.tension[1] > prof.tension[2]


def test_segmentation_by_headings_and_separators() -> None:
    by_heading = segment_text("СЦЕНА 1. Порт\n\nТекст один.\n\nСЦЕНА 2. Мост\n\nТекст два.")
    assert [s.title for s in by_heading] == ["СЦЕНА 1. Порт", "СЦЕНА 2. Мост"]
    by_sep = segment_text("Первый кусок.\n\n***\n\nВторой кусок.")
    assert len(by_sep) == 2


def test_feature_vector_shape_and_names() -> None:
    assert N_FEATURES == len(FEATURE_NAMES) >= 45
    prof = build_profile(segment_text(generate_document(2)))
    v = issue_vector(prof, 0, "pacing_drop", 0.5)
    assert len(v) == N_FEATURES and np.isfinite(v).all()


def test_detectors_cover_multiple_issue_types() -> None:
    kinds: set[str] = set()
    for seed in range(10):
        kinds |= {c.type for c in detect_candidates(build_profile(segment_text(generate_document(seed))))}
    assert len(kinds) >= 5
    assert all(0.0 <= c.trigger <= 1.0 for c in detect_candidates(build_profile(segment_text(generate_document(1)))))


def test_higher_thresholds_reduce_candidates() -> None:
    prof = build_profile(segment_text(generate_document(4)))
    loose = detect_candidates(prof, {t: 0.2 for t in M_TYPES})
    strict = detect_candidates(prof, {t: 0.8 for t in M_TYPES})
    assert len(strict) < len(loose)


M_TYPES = ["pacing_drop", "long_exposition", "broken_arc", "lexical_stagnation", "abrupt_cut", "monotone_rhythm"]
