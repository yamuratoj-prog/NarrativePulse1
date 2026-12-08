"""Базовые драматургические эвристики, сегментация и генераторы объяснений."""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from app.domain.entities import DiagnosticIssue, IssueType, Segment
from app.domain.metrics import clamp

DEFAULT_THRESHOLDS: dict[str, float] = {t.value: 0.35 for t in IssueType}
THRESHOLD_BOUNDS = (0.15, 0.80)


# ---------- сегментация ----------
_HEADING = re.compile(
    r"^\s*(?:(?:INT|EXT|INT\./EXT|ИНТ|НАТ)\.|СЦЕНА\b|SCENE\b|ГЛАВА\b|CHAPTER\b|#{1,3}\s).*$", re.I
)
_SEPARATOR = re.compile(r"^\s*(?:\*\s*\*\s*\*|-{3,}|={3,}|\*{3,})\s*$")


def segment_text(text: str, min_words: int = 70) -> list[Segment]:
    """Делит текст на сцены: по заголовкам, разделителям или группировкой абзацев."""
    lines = text.replace("\r\n", "\n").split("\n")
    if any(_HEADING.match(ln) for ln in lines):
        chunks: list[tuple[str, list[str]]] = []
        cur_title, cur = "Вступление", []
        for ln in lines:
            if _HEADING.match(ln):
                if "".join(cur).strip():
                    chunks.append((cur_title, cur))
                cur_title, cur = ln.strip().lstrip("# ").strip(), []
            else:
                cur.append(ln)
        if "".join(cur).strip():
            chunks.append((cur_title, cur))
        parts = [(t, "\n".join(c).strip()) for t, c in chunks]
    elif any(_SEPARATOR.match(ln) for ln in lines):
        blocks: list[list[str]] = [[]]
        for ln in lines:
            if _SEPARATOR.match(ln):
                blocks.append([])
            else:
                blocks[-1].append(ln)
        parts = [(f"Сцена {i + 1}", "\n".join(b).strip()) for i, b in enumerate(x for x in blocks if "".join(x).strip())]
    else:
        paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        parts, buf, words = [], [], 0
        for p in paras:
            buf.append(p)
            words += len(p.split())
            if words >= min_words:
                parts.append((f"Сегмент {len(parts) + 1}", "\n\n".join(buf)))
                buf, words = [], 0
        if buf:
            if parts and words < min_words // 2:
                t, prev = parts[-1]
                parts[-1] = (t, prev + "\n\n" + "\n\n".join(buf))
            else:
                parts.append((f"Сегмент {len(parts) + 1}", "\n\n".join(buf)))
    segments = []
    for i, (title, body) in enumerate(p for p in parts if p[1].strip()):
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n|\n", body) if p.strip()]
        segments.append(Segment(index=i, title=title or f"Сегмент {i + 1}", text=body, paragraphs=paragraphs))
    return segments


# ---------- профиль документа ----------
@dataclass
class Motif:
    term: str
    segments: list[int]
    strength: float


@dataclass
class DocProfile:
    seg_metrics: list[dict[str, float]]
    tension: np.ndarray
    cohesion: np.ndarray
    embeddings: np.ndarray
    motifs: list[Motif] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.seg_metrics)


# ---------- детекторы (возвращают trigger 0..1 и доказательства) ----------
def _prev_mean(t: np.ndarray, i: int, k: int = 3) -> float:
    return float(t[max(0, i - k):i].mean()) if i > 0 else float(t[0])


def detect_candidates(profile: DocProfile, thresholds: dict[str, float] | None = None) -> list[DiagnosticIssue]:
    """Генерирует кандидатов замечаний. Порог каждого типа адаптируется под автора."""
    thr = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    n, t, coh = profile.n, profile.tension, profile.cohesion
    if n == 0:
        return []
    words = np.array([m["words"] for m in profile.seg_metrics])
    med_w = max(float(np.median(words)), 1.0)
    out: list[DiagnosticIssue] = []

    def add(i: int, typ: IssueType, trig: float, ev: dict[str, float]) -> None:
        if trig >= thr[typ.value]:
            out.append(DiagnosticIssue(segment_index=i, type=typ.value, trigger=round(trig, 4), evidence=ev))

    for i, m in enumerate(profile.seg_metrics):
        if i >= 1:
            prev = _prev_mean(t, i)
            drop = prev - float(t[i])
            if drop > 0.03:
                trig = clamp(1.6 * drop + 0.5 * max(0.0, 0.45 - float(t[i])))
                add(i, IssueType.PACING_DROP, trig, {"tension": float(t[i]), "prev_tension": prev, "drop": drop})
            drop1 = float(t[i - 1] - t[i])
            if drop1 >= 0.12:
                trig = clamp(0.5 * clamp(drop1 / 0.4) + 0.5 * clamp((0.25 - float(coh[i])) / 0.25))
                add(i, IssueType.ABRUPT_CUT, trig,
                    {"drop": drop1, "cohesion": float(coh[i]), "tension": float(t[i])})
        pos = i / (n - 1) if n > 1 else 0.0
        if pos <= 0.45:
            len_ratio = m["words"] / med_w
            trig = (0.4 * clamp(len_ratio - 1.0) + 0.3 * clamp((m["mean_sent"] - 14) / 12)
                    + 0.3 * clamp((0.5 - float(t[i])) / 0.5))
            add(i, IssueType.LONG_EXPOSITION, trig,
                {"len_ratio": len_ratio, "mean_sent": m["mean_sent"], "tension": float(t[i])})
        if m["words"] >= 40:
            trig = 0.6 * clamp((0.75 - m["mattr"]) / 0.25) + 0.4 * clamp(m["repetition"] / 0.4)
            add(i, IssueType.LEXICAL_STAGNATION, trig, {"mattr": m["mattr"], "repetition": m["repetition"]})
        if m["n_sent"] >= 5:
            trig = clamp((0.55 - m["cv"]) / 0.35) * clamp(m["n_sent"] / 8)
            add(i, IssueType.MONOTONE_RHYTHM, trig, {"cv": m["cv"], "mean_sent": m["mean_sent"]})

    if n >= 5:
        for mo in profile.motifs:
            if len(mo.segments) < 3:
                continue
            last = max(mo.segments)
            gap = (n - 1 - last) / (n - 1)
            if gap >= 0.3:
                trig = clamp(1.2 * gap * min(1.0, len(mo.segments) / 4))
                issue = DiagnosticIssue(segment_index=last, type=IssueType.BROKEN_ARC.value, trigger=round(trig, 4),
                                        evidence={"gap": gap, "mentions": float(len(mo.segments))})
                issue.message = mo.term  # временно: термин мотива, используется генератором объяснений
                if trig >= thr[IssueType.BROKEN_ARC.value]:
                    out.append(issue)
    return out


# ---------- генераторы объяснений ----------
class SuggestionGenerator(ABC):
    """Абстрактный интерфейс: по умолчанию шаблоны, опционально - внешняя LLM."""

    @abstractmethod
    def generate(self, issue: DiagnosticIssue, segment: Segment) -> tuple[str, str]:
        """Возвращает (объяснение, рекомендация)."""


class TemplateSuggestionGenerator(SuggestionGenerator):
    def generate(self, issue: DiagnosticIssue, segment: Segment) -> tuple[str, str]:
        e, name = issue.evidence, segment.title
        typ = issue.type
        if typ == "pacing_drop":
            return (f"В «{name}» напряжение упало до {e['tension']:.2f} при среднем {e['prev_tension']:.2f} в предыдущих "
                    f"сегментах (падение {e['drop']:.2f}).",
                    "Добавьте конфликт, ставку или внешнее событие; сократите описательные фрагменты. "
                    "Если пауза намеренна - отклоните: система запомнит ваш приём.")
        if typ == "long_exposition":
            return (f"«{name}» в начале текста в {e['len_ratio']:.1f} раза длиннее медианного сегмента, "
                    f"средняя длина предложения {e['mean_sent']:.0f} слов, напряжение {e['tension']:.2f}.",
                    "Разбейте экспозицию на порции и вплетите её в действие или диалог.")
        if typ == "broken_arc":
            return (f"Мотив «{issue.message}» встречается {e['mentions']:.0f} раз, но исчезает после этого сегмента "
                    f"(остаётся {e['gap'] * 100:.0f}% текста без упоминаний).",
                    "Верните мотив в финале или осознанно закройте линию.")
        if typ == "lexical_stagnation":
            return (f"В «{name}» лексическое разнообразие низкое (MATTR {e['mattr']:.2f}), индекс повторов {e['repetition']:.2f}.",
                    "Замените часть повторов синонимами, образами или местоимениями; сохраните, если повтор - ваш приём.")
        if typ == "abrupt_cut":
            return (f"Переход к «{name}»: напряжение упало на {e['drop']:.2f}, смысловая связность с предыдущим сегментом "
                    f"{e['cohesion']:.2f}.",
                    "Добавьте мостик - реплику, деталь или отголосок предыдущей сцены.")
        return (f"В «{name}» длина предложений почти не меняется (CV {e['cv']:.2f}, средняя {e['mean_sent']:.0f} слов).",
                "Чередуйте короткие и длинные предложения, чтобы вернуть дыхание текста.")


class LLMSuggestionGenerator(SuggestionGenerator):
    """Адаптер внешней LLM. complete(prompt) -> str; при сбое - откат на шаблоны."""

    def __init__(self, complete: Callable[[str], str], fallback: SuggestionGenerator | None = None) -> None:
        self._complete = complete
        self._fallback = fallback or TemplateSuggestionGenerator()

    def generate(self, issue: DiagnosticIssue, segment: Segment) -> tuple[str, str]:
        base_msg, base_sug = self._fallback.generate(issue, segment)
        prompt = (
            "Ты редактор, сохраняющий авторский голос. Не переписывай текст целиком.\n"
            f"Замечание: {issue.title}. Факты: {base_msg}\nФрагмент: {segment.text[:800]}\n"
            "Дай одну короткую точечную рекомендацию (до 2 предложений)."
        )
        try:
            answer = self._complete(prompt).strip()
            return (base_msg, answer) if answer else (base_msg, base_sug)
        except Exception:  # noqa: BLE001 - внешний адаптер не должен ронять анализ
            return base_msg, base_sug
