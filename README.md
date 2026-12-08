# NarrativePulse

Интеллектуальный редактор-собеседник: раскладывает текст или сценарий на сцены, строит **драматургический профиль**
(кривая напряжения, ритм, связность, мотивы, лексика), находит конкретные проблемы и **учится на ваших решениях**
(`Принять` / `Отклонить` / `Свой вариант правки`), не переписывая текст за автора.

Всё работает локально и детерминированно: без внешних API-ключей. LLM подключается опционально через интерфейс `SuggestionGenerator`.

## Быстрый старт

### Windows (PowerShell, Python 3.11+)

Выполняйте команды по порядку из корня проекта `narrative_pulse`:

```powershell
# 1. Создать и активировать виртуальное окружение
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Обновить pip и установить зависимости
python -m pip install --upgrade pip
pip install -r requirements.txt pytest httpx

# Если хотите поставить пакет в editable-режиме и setuptools ругается на лишние папки в корне
# (например, data или source), добавьте в pyproject.toml:
# [tool.setuptools.packages.find]
# include = ["app*"]
# После этого можно выполнить:
# pip install --no-build-isolation -e .

# 3. Запустить сервер (UI: http://localhost:8000 | OpenAPI: http://localhost:8000/docs)
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

В новом окне PowerShell (внутри той же папки и активированного `.venv`):

```powershell
.\.venv\Scripts\Activate.ps1

# Запуск тестов
pytest

# Офлайн-сравнение: базовые правила vs модель под автора
python -m app.ml.baseline
```

### Linux / macOS (Bash / Zsh, Python 3.11+)

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt pytest httpx

# Запуск сервера
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000

# Тесты и офлайн-эксперимент
pytest
python -m app.ml.baseline
```

### Docker (опционально)

```powershell
# SQLite (по умолчанию)
docker compose up --build

# PostgreSQL вместо SQLite (http://localhost:8001)
docker compose --profile postgres up --build db narrative-pulse-pg
```

Конфигурация через переменные окружения (`NP_*`) или `.env`: `NP_DATABASE_URL`, `NP_MODELS_DIR`, `NP_MIN_SEGMENT_WORDS`,
`NP_HOLDOUT_EVERY`, `NP_MIN_HOLDOUT`, `NP_TOLERANCE`, `NP_REPLAY_SIZE`, `NP_ALPHA`, `NP_PRIOR_STRENGTH`, `NP_THRESHOLD_LR`, `NP_SEED`.
Для PostgreSQL: `NP_DATABASE_URL=postgresql+asyncpg://user:pass@host:5432/db`.

В UI нажмите «Демо-текст» → «Прогрев (симулятор)» → решайте по карточкам и наблюдайте, как меняются пороги, приоритеты и метрики модели.

## Архитектура

```mermaid
flowchart LR
    UI[Web UI /] --> API
    subgraph API[FastAPI: app/api]
        D[routes_documents]
        F[routes_feedback]
        R[routes_reports]
    end
    D --> AS[AnalyzerService]
    F --> FS[FeedbackService]
    R --> RS[ReportService]
    AS --> DOM[domain: metrics + rules]
    AS --> FE[ml.features]
    AS --> L[AuthorStyleLearner]
    FS --> L
    L --> FILES[(joblib: версии модели)]
    AS --> REPO[(repositories)]
    FS --> REPO
    REPO --> DB[(SQLite / PostgreSQL)]
    RS --> MPL[matplotlib -> base64]
```

Слои: `domain` (чистая математика и эвристики, без фреймворков) → `ml` (признаки, обучение) → `services` (оркестрация) →
`storage` (ORM, репозитории, мигратор) → `api` (HTTP). Зависимости направлены только внутрь.

## ML-пайплайн

1. **Сегментация.** Заголовки (`СЦЕНА`, `INT.`, `ГЛАВА`, `#`), разделители (`***`, `---`) или группировка абзацев (~70 слов).
2. **Метрики сегмента** (`domain/metrics.py`): длины предложений (среднее, $CV = \sigma / \mu$, доля коротких/длинных), плотность действия
   (доля глаголов; суффиксная эвристика для русского и английского — это приближение, а не морфологический анализ),
   доля диалога, интенсивность пунктуации, **MATTR** (скользящее type-token ratio, окно 50), индекс повторов,
   энтропия Шеннона $H = -\sum p \cdot \log_2 p$.
3. **Кривая напряжения.**

   $$s = 0.35 \cdot z(\text{action}) + 0.20 \cdot z(\text{short}) + 0.20 \cdot z(\text{punct}) - 0.20 \cdot z(\text{mean\_sent}) + 0.15 \cdot z(\text{dialogue})$$

   $\text{tension} = \sigma(1.4 \cdot s)$, затем скользящее среднее ($z$-оценки считаются внутри документа, поэтому кривая относительная).
4. **Связность.** TF-IDF (sublinear) → TruncatedSVD (при $\ge 4$ сегментах) → косинус соседних сегментов.
5. **Мотивы.** Повторяющиеся значимые слова ($\text{count} \cdot \log((n+1)/\text{df})$), по которым ищутся оборванные арки.
6. **Кандидаты замечаний** (`domain/rules.py`): `pacing_drop`, `long_exposition`, `broken_arc`, `lexical_stagnation`,
   `abrupt_cut`, `monotone_rhythm`. Каждый детектор даёт $\text{trigger} \in [0, 1]$; замечание создаётся, если $\text{trigger} \ge \text{порог\_автора}[\text{тип}]$.
7. **Вектор признаков** (`ml/features.py`, 47 измерений): 24 структурных признака сегмента + trigger + one-hot типа + 16-мерный
   эмбеддинг (hashing-TF → фиксированная случайная проекция; детерминирован, не требует переобучения словаря).
8. **AuthorStyleLearner** (`ml/learner.py`):
   - `SGDClassifier(loss=log_loss, L2)` + `StandardScaler.partial_fit`; метка: Accepted/Edited = 1 (Edited с весом 0.7), Rejected = 0;
     каждое обновление — `partial_fit` на новом примере + реплей-батч из памяти (до 32 примеров).
   - **Приоритет** $= w \cdot p_{\text{accept}} + (1 - w) \cdot \text{trigger}$, где $w = \min(0.85, n / (n + 20))$ — пока данных мало, работают базовые правила.
   - **Калибровка:** Platt-масштабирование на отложенном буфере (при $\ge 20$ примерах и обоих классах).
   - **Адаптивные пороги:** отклонение повышает порог типа на $\text{lr} \cdot \max(0.3, \text{trigger})$, принятие снижает на $\text{lr} \cdot \max(0.3, 1 - \text{trigger})$; границы $0.15 \dots 0.80$.
   - **Профиль стиля:** по правкам автора считается EMA сдвигов (средняя длина предложения, доля коротких, плотность действия, MATTR).
   - **Защита от деградации:** каждый 5-й пример уходит в holdout и не обучает модель. Перед принятием обновления кандидат сравнивается
     с текущей моделью по log-loss на holdout; при ухудшении более чем на `tolerance` обновление отклоняется (откат). Принятые версии
     сохраняются в `joblib` (`data/models/<author>/v<N>_<k>.joblib`), доступен ручной откат к любой версии.
9. **Сравнение до/после** (`ml/baseline.py`): ранжирование по `trigger` (базовые правила) против персонализированного приоритета
   по AUC и Precision@k на новых документах.

Данные для демо и прогрева синтетические (`ml/seed_data.py`), «симулированный автор» имеет устойчивые вкусы.
Метрики из эксперимента показывают, что механизм обучения работает, но не заменяют оценку на реальных авторах.

## API (кратко)

| Метод | Путь | Назначение |
|---|---|---|
| POST | `/api/documents` | создать документ и проанализировать |
| POST | `/api/documents/demo` | синтетический сценарий |
| GET/DELETE | `/api/documents/{id}` | получить / удалить |
| POST | `/api/documents/{id}/analyze` | пересчитать текущей моделью автора |
| GET | `/api/documents/{id}/curve` | кривая напряжения, ритм, связность |
| POST | `/api/feedback` | `{issue_id, action: accepted\|rejected\|edited, edited_text?}` |
| GET | `/api/feedback/history/{author}` | журнал решений и снапшотов |
| POST | `/api/feedback/rollback` | откат модели к версии |
| POST | `/api/feedback/warmup` | прогрев на симулированном авторе |
| GET | `/api/reports/document/{id}/{html\|md\|json}` | экспорт отчёта |
| GET | `/api/reports/diagnostics/{author}` | состояние модели, пороги, важные признаки |
| GET | `/api/reports/experiment` | эксперимент baseline vs learner |

Ошибки: `{"error": {"code": 422, "message": "...", "details": [...]}}`.

## Миграции

Встроенный версионный мигратор (`storage/database.py`): таблица `schema_migrations`, миграции применяются при старте приложения.
Новая миграция — новая запись в `MIGRATIONS`.

## Подключение LLM

```python
from app.domain.rules import LLMSuggestionGenerator
gen = LLMSuggestionGenerator(complete=lambda prompt: my_llm_call(prompt))  # при ошибке — откат на шаблоны
```

Передайте `gen` в `AnalyzerService(..., generator=gen)`.

## Ограничения

- Определение глаголов эвристическое (суффиксы), точность ниже морфологического анализатора.
- Пороги и веса напряжения — стартовые значения; персонализация уточняет их, но не заменяет редакторское суждение.
- Модель обучается отдельно на каждого `author_id`; обмена между авторами нет.
