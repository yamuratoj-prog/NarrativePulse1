"""Чистые математические функции ритма, напряжения, связности и энтропии стиля."""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

_SENT_SPLIT = re.compile(r"(?<=[.!?…])[\"»”)]*\s+|\n+")
_WORD = re.compile(r"[A-Za-zА-Яа-яЁё]+(?:[-'][A-Za-zА-Яа-яЁё]+)*")
_DIALOGUE = re.compile(r"^\s*[—–\-]\s|[«\"“].+?[»\"”]")

RU_STOP = set(
    "и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только ее мне было вот от меня "
    "еще нет о из ему теперь когда даже ну вдруг ли если уже или ни быть был него до вас нибудь опять уж вам ведь "
    "там потом себя ничего ей может они тут где есть надо ней для мы тебя их чем была сам чтоб без будто чего раз "
    "тоже себе под будет ж тогда кто этот того потому этого какой совсем ним здесь этом один почти мой тем чтобы "
    "нее сейчас были куда зачем всех никогда можно при наконец два об другой хоть после над больше тот через эти "
    "нас про всего них какая много разве три эту моя впрочем хорошо свою этой перед иногда лучше чуть том нельзя "
    "такой им более всегда конечно всю между".split()
)
EN_STOP = set(
    "the a an and or but if of at by for with about to from in on is are was were be been it its he she they we you i "
    "his her their our my your this that these those as not no so do does did have has had will would can could "
    "there then than what which who whom when where why how all any each more most other some such only own same "
    "too very just into out up down over under again further once here".split()
)
STOP = RU_STOP | EN_STOP

_RU_VERB_SUFFIX = (
    "ть", "ться", "тся", "ал", "ала", "али", "ало", "ил", "ила", "или", "ило", "ул", "ула", "ули",
    "ет", "ут", "ют", "ит", "ят", "ёт", "ёл", "ела", "ели", "ется", "ются", "ится", "ятся", "ешь", "ишь",
)
_RU_NOT_VERB = {"ответ", "свет", "цвет", "след", "привет", "билет", "бред", "обед", "завет", "минет",
                "много", "мало", "эти", "дело", "тело", "село", "окно", "число", "ночь", "лет", "нет"}
_EN_IRREG = set(
    "run ran go went come came take took make made give gave see saw look turn open close grab throw fall fell "
    "stand stood sit sat walk walked rush strike struck hit shout cry fight fought break broke move jump pull push "
    "leave left reach hold held step slam".split()
)


def tokenize(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text) if s and s.strip()]


def is_verb(word: str) -> bool:
    w = word.lower()
    if w in _EN_IRREG:
        return True
    if w.isascii():
        return len(w) > 3 and (w.endswith("ed") or w.endswith("ing")) and w not in STOP
    return len(w) >= 4 and w not in _RU_NOT_VERB and w.endswith(_RU_VERB_SUFFIX)


def sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def safe_div(a: float, b: float, default: float = 0.0) -> float:
    return a / b if b else default


# ---------- ритм ----------
def sentence_lengths(text: str) -> list[int]:
    return [len(tokenize(s)) for s in split_sentences(text) if tokenize(s)]


def rhythm_stats(text: str) -> dict[str, float]:
    lens = sentence_lengths(text)
    if not lens:
        return {"n_sent": 0, "mean": 0.0, "std": 0.0, "cv": 0.0, "max": 0.0, "short_ratio": 0.0, "long_ratio": 0.0}
    arr = np.asarray(lens, dtype=float)
    mean = float(arr.mean())
    std = float(arr.std())
    return {
        "n_sent": float(len(arr)),
        "mean": mean,
        "std": std,
        "cv": safe_div(std, mean),
        "max": float(arr.max()),
        "short_ratio": float((arr <= 5).mean()),
        "long_ratio": float((arr >= 25).mean()),
    }


def action_density(text: str) -> float:
    toks = tokenize(text)
    return safe_div(sum(is_verb(t) for t in toks), len(toks))


def dialogue_ratio(text: str) -> float:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return safe_div(sum(bool(_DIALOGUE.search(ln)) for ln in lines), len(lines))


def punctuation_intensity(text: str) -> dict[str, float]:
    n = max(len(split_sentences(text)), 1)
    return {
        "exclam": text.count("!") / n,
        "question": text.count("?") / n,
        "ellipsis": (text.count("…") + text.count("...")) / n,
    }


# ---------- лексика ----------
def mattr(tokens: list[str], window: int = 50) -> float:
    """Moving-Average Type-Token Ratio: устойчивое к длине лексическое разнообразие."""
    if not tokens:
        return 1.0
    if len(tokens) <= window:
        return len(set(tokens)) / len(tokens)
    counts: Counter[str] = Counter(tokens[:window])
    ratios = [len(counts) / window]
    for i in range(window, len(tokens)):
        counts[tokens[i]] += 1
        old = tokens[i - window]
        counts[old] -= 1
        if counts[old] == 0:
            del counts[old]
        ratios.append(len(counts) / window)
    return float(np.mean(ratios))


def repetition_index(tokens: list[str]) -> float:
    """Доля повторов среди значимых слов (1 - уникальные/все) с учётом близких повторов."""
    content = [t for t in tokens if t not in STOP and len(t) > 3]
    if len(content) < 5:
        return 0.0
    base = 1.0 - len(set(content)) / len(content)
    near = sum(1 for i, t in enumerate(content) if t in content[max(0, i - 8):i])
    return float(min(1.0, 0.5 * base + 0.5 * near / len(content)))


def shannon_entropy(tokens: list[str]) -> float:
    """Энтропия распределения слов (бит) - мера «разнообразия голоса» текста."""
    if not tokens:
        return 0.0
    c = Counter(tokens)
    n = sum(c.values())
    return float(-sum((v / n) * math.log2(v / n) for v in c.values()))


def style_entropy(values: np.ndarray, bins: int = 6) -> float:
    """Нормированная энтропия гистограммы признака (0 - монотонно, 1 - разнообразно)."""
    if len(values) < 2:
        return 0.0
    hist, _ = np.histogram(values, bins=bins)
    p = hist[hist > 0] / hist.sum()
    return float(-(p * np.log2(p)).sum() / math.log2(bins))


# ---------- напряжение и связность ----------
def zscore(x: np.ndarray) -> np.ndarray:
    std = x.std()
    return (x - x.mean()) / std if std > 1e-9 else np.zeros_like(x)


def tension_curve(raw: dict[str, np.ndarray], smooth: int = 3) -> np.ndarray:
    """Кривая напряжения 0..1 из набора сегментных признаков (z-оценки внутри документа)."""
    score = (
        0.35 * zscore(raw["action"])
        + 0.20 * zscore(raw["short_ratio"])
        + 0.20 * zscore(raw["punct"])
        - 0.20 * zscore(raw["mean_sent"])
        + 0.15 * zscore(raw["dialogue"])
    )
    curve = np.asarray(sigmoid(1.4 * score), dtype=float)
    return moving_average(curve, smooth)


def moving_average(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(x) < 3:
        return x.copy()
    pad = k // 2
    xp = np.pad(x, pad, mode="edge")
    return np.convolve(xp, np.ones(k) / k, mode="valid")[: len(x)]


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb)) if na > 1e-12 and nb > 1e-12 else 0.0


def adjacent_cohesion(matrix: np.ndarray) -> np.ndarray:
    """cohesion[i] = сходство сегмента i с предыдущим (для i=0 - 1.0)."""
    n = matrix.shape[0]
    out = np.ones(n)
    for i in range(1, n):
        out[i] = cosine(matrix[i - 1], matrix[i])
    return out


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return float(max(lo, min(hi, x)))
