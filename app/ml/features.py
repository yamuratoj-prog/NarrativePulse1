"""Векторизация сегментов и 20+ структурно-стилистических признаков."""
from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer

from app.domain import metrics as M
from app.domain.entities import ISSUE_TYPES, Segment
from app.domain.rules import DocProfile, Motif

EMB_DIM = 16
_HASH_DIM = 4096

STRUCT_FEATURES = [
    "words", "n_sent", "n_paragraphs", "mean_sent", "cv", "max_sent", "short_ratio", "long_ratio",
    "action", "dialogue", "exclam", "question", "ellipsis", "mattr", "repetition", "entropy",
    "tension", "tension_delta", "tension_prev_mean", "cohesion_prev", "cohesion_next",
    "position", "rel_length", "motif_density",
]
FEATURE_NAMES: list[str] = (
    STRUCT_FEATURES + ["trigger"] + [f"type_{t}" for t in ISSUE_TYPES] + [f"emb_{i}" for i in range(EMB_DIM)]
)
N_FEATURES = len(FEATURE_NAMES)


def _content_tokens(text: str) -> list[str]:
    return [t for t in M.tokenize(text) if t not in M.STOP]


_hasher = HashingVectorizer(n_features=_HASH_DIM, analyzer=_content_tokens, alternate_sign=False, norm=None)
_proj = np.random.default_rng(17).normal(0.0, 1.0 / np.sqrt(EMB_DIM), size=(_HASH_DIM, EMB_DIM))


def embed_texts(texts: list[str]) -> np.ndarray:
    """Детерминированные эмбеддинги: hashing TF -> sublinear -> фиксированная случайная проекция (EMB_DIM)."""
    if not texts:
        return np.zeros((0, EMB_DIM))
    x = _hasher.transform(texts)
    x.data = np.log1p(x.data)
    emb = np.asarray(x @ _proj)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    return emb / np.where(norms > 1e-12, norms, 1.0)


def _semantic_matrix(texts: list[str]) -> np.ndarray:
    """TF-IDF -> (при достаточном размере) SVD; для оценки связности соседних сегментов."""
    try:
        tfidf = TfidfVectorizer(analyzer=_content_tokens, sublinear_tf=True)
        x = tfidf.fit_transform(texts)
    except ValueError:
        return np.zeros((len(texts), 1))
    n, v = x.shape
    k = min(8, n - 1, v - 1)
    if n >= 4 and k >= 2:
        return TruncatedSVD(n_components=k, random_state=0).fit_transform(x)
    return x.toarray()


def _find_motifs(token_lists: list[list[str]], top_k: int = 15) -> list[Motif]:
    n = len(token_lists)
    total: Counter[str] = Counter()
    df: Counter[str] = Counter()
    for toks in token_lists:
        c = Counter(t for t in toks if t not in M.STOP and len(t) >= 4)
        total.update(c)
        df.update(c.keys())
    scored: list[tuple[float, str]] = []
    for term, cnt in total.items():
        d = df[term]
        if cnt < 3 or d < 2 or (n >= 4 and d > 0.7 * n):
            continue
        scored.append((cnt * float(np.log((n + 1) / d)), term))
    scored.sort(reverse=True)
    motifs = []
    for s, term in scored[:top_k]:
        segs = [i for i, toks in enumerate(token_lists) if term in toks]
        motifs.append(Motif(term=term, segments=segs, strength=float(s)))
    return motifs


def build_profile(segments: list[Segment]) -> DocProfile:
    """Считает метрики по сегментам, кривую напряжения, связность, эмбеддинги и мотивы."""
    texts = [s.text for s in segments]
    token_lists = [M.tokenize(t) for t in texts]
    rows: list[dict[str, float]] = []
    for s, toks in zip(segments, token_lists):
        r = M.rhythm_stats(s.text)
        p = M.punctuation_intensity(s.text)
        rows.append({
            "words": float(len(toks)), "n_sent": r["n_sent"], "n_paragraphs": float(len(s.paragraphs)),
            "mean_sent": r["mean"], "cv": r["cv"], "max_sent": r["max"],
            "short_ratio": r["short_ratio"], "long_ratio": r["long_ratio"],
            "action": M.action_density(s.text), "dialogue": M.dialogue_ratio(s.text),
            "exclam": p["exclam"], "question": p["question"], "ellipsis": p["ellipsis"],
            "mattr": M.mattr(toks), "repetition": M.repetition_index(toks), "entropy": M.shannon_entropy(toks),
        })
    n = len(rows)
    if n == 0:
        return DocProfile([], np.zeros(0), np.zeros(0), np.zeros((0, EMB_DIM)))
    raw = {
        "action": np.array([r["action"] for r in rows]),
        "short_ratio": np.array([r["short_ratio"] for r in rows]),
        "punct": np.array([r["exclam"] + r["question"] + r["ellipsis"] for r in rows]),
        "mean_sent": np.array([r["mean_sent"] for r in rows]),
        "dialogue": np.array([r["dialogue"] for r in rows]),
    }
    tension = M.tension_curve(raw, smooth=3 if n >= 6 else 1) if n >= 2 else np.array([0.5])
    sem = _semantic_matrix(texts)
    cohesion = M.adjacent_cohesion(sem)
    motifs = _find_motifs(token_lists)
    motif_terms = {m.term for m in motifs}
    med_w = max(float(np.median([r["words"] for r in rows])), 1.0)
    for i, r in enumerate(rows):
        r["tension"] = float(tension[i])
        r["tension_delta"] = float(tension[i] - tension[i - 1]) if i else 0.0
        r["tension_prev_mean"] = float(tension[max(0, i - 3):i].mean()) if i else float(tension[0])
        r["cohesion_prev"] = float(cohesion[i])
        r["cohesion_next"] = float(cohesion[i + 1]) if i + 1 < n else 1.0
        r["position"] = i / (n - 1) if n > 1 else 0.0
        r["rel_length"] = r["words"] / med_w
        r["motif_density"] = M.safe_div(sum(t in motif_terms for t in token_lists[i]), len(token_lists[i]))
    return DocProfile(rows, tension, cohesion, embed_texts(texts), motifs)


def issue_vector(profile: DocProfile, segment_index: int, issue_type: str, trigger: float) -> list[float]:
    """Вектор признаков кандидата замечания: структура сегмента + тип + триггер + эмбеддинг."""
    m = profile.seg_metrics[segment_index]
    vec = [float(m[k]) for k in STRUCT_FEATURES]
    vec.append(float(trigger))
    vec.extend(1.0 if issue_type == t else 0.0 for t in ISSUE_TYPES)
    vec.extend(float(x) for x in profile.embeddings[segment_index])
    return vec


def text_style_vector(text: str) -> dict[str, float]:
    """Компактный стилевой профиль произвольного текста (для анализа правок автора)."""
    toks = M.tokenize(text)
    r = M.rhythm_stats(text)
    return {
        "mean_sent": r["mean"], "cv": r["cv"], "short_ratio": r["short_ratio"],
        "action": M.action_density(text), "mattr": M.mattr(toks), "words": float(len(toks)),
        "dialogue": M.dialogue_ratio(text),
    }
