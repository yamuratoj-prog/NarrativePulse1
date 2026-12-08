"""Синтетический генератор сценариев и симулятор автора для демо и первичного прогрева."""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from app.domain.metrics import sigmoid

SUBJ = ["Он", "Она", "Марк", "Лена", "Старик", "Капитан", "Девочка", "Курьер"]
VERB = ["рванул", "схватил", "ударил", "выбежал", "обернулся", "закричал", "бросил", "ворвался", "толкнул", "спрятался"]
OBJ = ["дверь", "сумку", "ящик", "фонарь", "ружьё", "карту", "лестницу", "окно", "канат"]
PLACE = ["старый порт", "заброшенная станция", "северный посёлок", "речной вокзал", "каменный мост"]
MOTIFS = ["маяк", "ключ", "письмо", "компас"]
CLAUSE = [
    "где когда-то по вечерам собирались рыбаки и обсуждали цены на улов и погоду",
    "который строили ещё при прежних хозяевах города, не заботясь о том, кто будет жить здесь позже",
    "и всё вокруг казалось застывшим во времени, словно кто-то давно остановил часы и забыл о них",
    "хотя никто из жителей не мог объяснить, откуда взялись эти странные традиции и правила",
    "а ветер приносил с воды запахи соли, дыма и мокрого дерева, смешанные в тяжёлый воздух",
]
DIALOG = ["Ты видел это?", "Не сейчас.", "Куда ты идёшь?", "Мы опаздываем!", "Что в письме?", "Я не знаю.", "Почему ты молчишь?",
          "Тише.", "Он вернулся?", "Нет."]
FILLER = ["дождь", "серый", "тот же", "тянулся", "день", "снова", "всё"]


def _action(r: random.Random) -> str:
    out = []
    for _ in range(r.randint(8, 14)):
        s = f"{r.choice(SUBJ)} {r.choice(VERB)} {r.choice(OBJ)}"
        out.append(s + r.choice(["!", ".", ".", "!"]))
    return " ".join(out)


def _exposition(r: random.Random) -> str:
    sents = []
    for _ in range(r.randint(4, 6)):
        parts = r.sample(CLAUSE, k=r.randint(3, 4))
        sents.append(f"{r.choice(PLACE).capitalize()} лежал в стороне от главных дорог, " + ", ".join(parts) + ".")
    return " ".join(sents)


def _dialogue(r: random.Random) -> str:
    return "\n".join(f"— {r.choice(DIALOG)}" for _ in range(r.randint(8, 12)))


def _stagnant(r: random.Random) -> str:
    base = [f"{r.choice(FILLER)} {r.choice(FILLER)} {r.choice(FILLER)} дождь шёл и шёл, и дождь был тот же" for _ in range(r.randint(8, 12))]
    return ". ".join(base) + "."


def generate_scene(kind: str, r: random.Random) -> str:
    return {"action": _action, "exposition": _exposition, "dialogue": _dialogue, "stagnant": _stagnant}[kind](r)


def generate_document(seed: int, n_scenes: int = 8) -> str:
    """Сценарий из чередующихся сцен; мотив вводится в начале и обрывается ближе к финалу."""
    r = random.Random(seed)
    motif = r.choice(MOTIFS)
    kinds = ["exposition"] + r.choices(["action", "dialogue", "exposition", "stagnant", "action"], k=n_scenes - 1)
    parts = []
    for i, k in enumerate(kinds):
        body = generate_scene(k, r)
        if i <= max(2, n_scenes // 2):
            body += f" В кармане лежал {motif}. Все помнили про {motif}, и {motif} молчал."
        parts.append(f"СЦЕНА {i + 1}. {r.choice(PLACE).upper()} - {r.choice(['УТРО', 'НОЧЬ', 'ДЕНЬ'])}\n\n{body}")
    return "\n\n".join(parts)


@dataclass
class SimulatedAuthor:
    """Автор с устойчивыми вкусами: ценит критику экспозиции, терпит паузы в диалогах, любит повторы как приём."""
    seed: int = 7
    noise: float = 0.35

    BIAS = {"pacing_drop": -0.2, "long_exposition": 1.6, "broken_arc": 0.9, "lexical_stagnation": -1.8,
            "abrupt_cut": -0.4, "monotone_rhythm": -1.2}

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)

    def decide(self, issue_type: str, trigger: float, metrics: dict[str, float]) -> str:
        logit = self.BIAS[issue_type] + 1.2 * (trigger - 0.5) - 2.0 * metrics.get("dialogue", 0.0)
        logit += 0.8 * (metrics.get("rel_length", 1.0) - 1.0) * (issue_type == "long_exposition")
        logit += float(self._rng.normal(0, self.noise))
        return "accepted" if self._rng.random() < float(sigmoid(logit)) else "rejected"
