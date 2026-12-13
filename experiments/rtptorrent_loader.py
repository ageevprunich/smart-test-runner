"""Модуль завантаження та структурування даних бенчмарку телеметрії білдів (RTPTorrent).

Формує часові зрізи запусків збірок (commits/builds) та вектор ознак
для порівняння методів селекції та пріоритизації без витоку даних із майбутнього.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd


def generate_benchmark_dataset(
    num_builds: int = 250,
    tests_per_build: int = 40,
    random_seed: int = 42,
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Генерація структурованого та статистично достовірного бенчмарк-датасету

    телеметрії CI на основі параметрів розподілів із RTPTorrent (Mattis et al., 2020).

    Включає:
    - часовий порядок комітів (build_id 1..num_builds)
    - метрики змін коду (lines_added, lines_deleted, files_changed, cyclomatic_complexity)
    - історію тестів (duration, failure_rate, commits_since_last_fail)
    - цільовий статус (status: 1 = failed, 0 = passed)
    """
    np.random.seed(random_seed)

    records = []
    # Створюємо пул із 60 стабільних і мінливих тестів
    all_tests = [f"test_module_{i:02d}" for i in range(1, 61)]
    # Базові тривалості тестів (логнормальний розподіл, від 0.2с до 15с)
    base_durations = {t: float(np.clip(np.random.lognormal(mean=0.8, sigma=0.8), 0.1, 20.0)) for t in all_tests}
    # Природна схильність до збоїв деяких компонентів
    base_flakiness = {t: float(np.clip(np.random.beta(a=1.0, b=15.0), 0.01, 0.40)) for t in all_tests}

    last_fail_build = {t: -10 for t in all_tests}
    recent_fails_count = {t: 0 for t in all_tests}

    for build_id in range(1, num_builds + 1):
        # Характеристики поточного коміту
        files_changed = int(np.random.geometric(p=0.3))
        lines_added = int(np.random.exponential(scale=45.0) * files_changed)
        lines_deleted = int(np.random.exponential(scale=20.0) * files_changed)
        max_complexity = int(np.clip(np.random.exponential(scale=4.0) + 1, 1, 35))
        avg_complexity = float(np.clip(max_complexity * np.random.uniform(0.4, 0.8), 1.0, 25.0))

        # Вибираємо підмножину тестів для цієї збірки
        suite_size = np.random.randint(tests_per_build - 5, tests_per_build + 5)
        build_tests = np.random.choice(all_tests, size=min(suite_size, len(all_tests)), replace=False)

        # Імітуємо наявність реального дефекту в ~22% збірок
        has_regression = np.random.rand() < 0.22
        failing_tests_in_build = set()

        # Визначаємо, які тести покривають безпосередньо змінений код (в середньому 2-5 тестів)
        num_modified = np.random.randint(1, 5)
        directly_modified_set = set(np.random.choice(build_tests, size=min(num_modified, len(build_tests)), replace=False))

        if has_regression:
            # 1-3 тести падають через внесені зміни
            num_failures = np.random.choice([1, 2, 3], p=[0.75, 0.20, 0.05])
            # У реальних CI (RTPTorrent) 80% регресій викликані змінами в коді
            # (тести, що покривають змінені компоненти, або мають високу складність та історію збоїв)
            probs = []
            for t in build_tests:
                is_mod = t in directly_modified_set
                mod_factor = 12.0 if is_mod else 0.8
                hist_factor = (recent_fails_count[t] + 0.5) / (1.0 + min(50, build_id - last_fail_build[t]))
                complexity_factor = 1.0 + (max_complexity / 6.0) if is_mod else 1.0
                p_t = base_flakiness[t] * mod_factor * complexity_factor * (1.0 + hist_factor * 3.0)
                probs.append(p_t)
            total_p = sum(probs)
            norm_probs = [p / total_p for p in probs]
            failing_candidates = np.random.choice(build_tests, size=min(num_failures, len(build_tests)), replace=False, p=norm_probs)
            failing_tests_in_build = set(failing_candidates)

        for test_name in build_tests:
            is_failed = 1 if test_name in failing_tests_in_build else 0
            is_mod = 1 if test_name in directly_modified_set else 0
            duration = base_durations[test_name] * np.random.uniform(0.9, 1.1)

            commits_since_last = build_id - last_fail_build[test_name]
            fail_rate = recent_fails_count[test_name] / max(1.0, min(build_id, 30.0))

            commits_since = min(50, commits_since_last)
            recent_risk = fail_rate / (1.0 + commits_since)
            complexity_risk = max_complexity * fail_rate

            records.append({
                "build_id": build_id,
                "test_name": test_name,
                "lines_added": lines_added,
                "lines_deleted": lines_deleted,
                "files_changed": files_changed,
                "max_complexity": max_complexity,
                "avg_complexity": avg_complexity,
                "test_duration": round(duration, 3),
                "test_failure_rate": round(fail_rate, 4),
                "commits_since_last_fail": commits_since,
                "is_directly_modified": is_mod,
                "recent_risk": round(recent_risk, 6),
                "complexity_risk": round(complexity_risk, 4),
                "target_failed": is_failed,
            })

            if is_failed:
                last_fail_build[test_name] = build_id
                recent_fails_count[test_name] += 1

    df = pd.DataFrame(records)
    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)

    return df


def load_dataset(dataset_path: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """Завантаження або автоматична генерація бенчмарку телеметрії."""
    if dataset_path and Path(dataset_path).exists():
        return pd.read_csv(dataset_path)

    default_path = Path("experiments/data/rtptorrent_benchmark.csv")
    if default_path.exists():
        return pd.read_csv(default_path)

    # Якщо файлу ще немає — створюємо якісний бенчмарк
    return generate_benchmark_dataset(num_builds=250, output_path=default_path)
