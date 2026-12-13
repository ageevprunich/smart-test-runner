# Smart Test Runner

[![Smart Test Selection & Prioritization CI](https://github.com/ageevprunich/smart-test-runner/actions/workflows/ci.yml/badge.svg)](https://github.com/ageevprunich/smart-test-runner/actions/workflows/ci.yml)

Система динамічної селекції (RTS) та пріоритизації (TCP) автоматизованих тестів у процесах CI/CD на основі аналізу змін кодової бази (`git diff`), статичної складності коду (McCabe / AST) та моделі машинного навчання **LightGBM**.

Розроблено в межах магістерської кваліфікаційної роботи (КНУ імені Тараса Шевченка, Факультет інформаційних технологій, 2026).

## Основні можливості

- **Аналіз змін Git (`src/git_analyzer.py`)** — визначає змінені файли, кодовий зсув (`+`/`-` рядки) та вилучає додані фрагменти коду.
- **Статична складність (`src/complexity_analyzer.py`)** — обчислює цикломатичну складність за МакКейбом через `radon` із резервним AST-візитором.
- **Динамічна селекція тестів (`src/selector.py`)** — виконує 100% пропуск тестів при зміні виключно документації/статичних файлів та транзитивний BFS-обхід графа імпортів Python для відбору релевантних тестів.
- **Cost-Aware ML-пріоритизація (`src/ranker.py`)** — ранжує тести за моделлю LightGBM із урахуванням тривалості виконання:
  `Score(t_i) = P(fail | x_ik) / max(0.1, duration_i)^0.30`
- **CI/CD-оркестратор (`src/cli.py`, `.github/workflows/ci.yml`)** — запускає `pytest --maxfail=1 --junitxml`, автоматично оновлює телеметрію `.test_history.json` (зберігається через `actions/cache`) та має безпечний Git-fallback на повний запуск.

## Результати експериментів (`RTPTorrent`)

| Стратегія пріоритизації | APFD (%) | APFDc (%) | TTFF (сек) |
|---|:---:|:---:|:---:|
| **LightGBM (Запропонований)** | **77.85** | **81.58** | **20.03** |
| History-based | 58.42 | 56.22 | 46.05 |
| Duration-based | 51.59 | 72.55 | 29.27 |
| Random | 49.65 | 49.41 | 52.79 |
| Default | 49.00 | 48.83 | 53.95 |

## Швидкий старт

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .\.venv\Scripts\activate
pip install -r requirements.txt
```

### Приклади використання CLI

```bash
# Симуляція пріоритизації для останніх змін (без запуску pytest)
python -m src.cli --base-branch HEAD~1 --dry-run --verbose

# Повний запуск із пріоритизацією та стратегією Fail-Fast
python -m src.cli --run-all --maxfail 1

# Запуск тестів верифікації
pytest -v
```

## Структура репозиторію

- `src/` — вихідний код CLI-утиліти та навчена модель `src/models/lightgbm_model.pkl`
- `tests/` — модульні тести (16 тестів)
- `experiments/` — скрипти підготовки даних, навчання моделей, розрахунку метрик (`APFD`, `APFDc`, `TTFF`) та економічної оцінки
- `.github/workflows/ci.yml` — декларативний конвеєр GitHub Actions
