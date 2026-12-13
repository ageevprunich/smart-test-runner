"""Модуль ранжування тест-кейсів на основі моделі машинного навчання LightGBM.

Завантажує натреновану модель та виконує швидкий інференс черги запусків
за критерієм мінімізації часу до виявлення дефекту (Fail Fast) із урахуванням
тривалості виконання тестів (cost-aware scoring, alpha = 0.30).
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import joblib
import numpy as np
import pandas as pd

# Порядок ознак, очікуваний моделлю
FEATURE_NAMES = [
    "lines_added",
    "lines_deleted",
    "files_changed",
    "max_complexity",
    "avg_complexity",
    "test_duration",
    "test_failure_rate",
    "commits_since_last_fail",
    "is_directly_modified",
    "recent_risk",
    "complexity_risk",
]


class TestRanker:
    """Ранжувальник автоматизованих тестів на основі навченої моделі LightGBM."""

    __test__ = False  # Повідомляємо pytest, що це бізнес-клас, а не тестовий набір

    def __init__(self, model_path: Optional[Union[str, Path]] = None):
        self.model = None
        self.model_path = Path(model_path) if model_path else None
        if self.model_path and self.model_path.exists():
            self.load_model(self.model_path)

    def load_model(self, model_path: Union[str, Path]) -> bool:
        """Завантаження навченої моделі з диска (pkl або txt)."""
        path = Path(model_path)
        if not path.exists():
            return False
        try:
            self.model = joblib.load(path)
            self.model_path = path
            return True
        except Exception:
            return False

    def build_feature_vector(
        self,
        test_name: str,
        commit_features: Dict[str, Union[int, float]],
        test_history: Optional[Dict[str, Dict[str, float]]] = None,
        is_directly_modified: bool = False,
    ) -> List[float]:
        """Побудова числового вектора ознак для пари (коміт, тест-кейс)."""
        hist = (test_history or {}).get(test_name, {})

        fail_rate = float(hist.get("failure_rate", 0.05))
        commits_since = float(hist.get("commits_since_last_fail", 10.0))
        max_comp = float(commit_features.get("max_complexity", 1))

        recent_risk = fail_rate / (1.0 + commits_since)
        complexity_risk = max_comp * fail_rate

        return [
            float(commit_features.get("lines_added", 0)),
            float(commit_features.get("lines_deleted", 0)),
            float(commit_features.get("files_changed", 1)),
            max_comp,
            float(commit_features.get("avg_complexity", 1.0)),
            float(hist.get("duration", 1.0)),
            fail_rate,
            commits_since,
            1.0 if is_directly_modified else 0.0,
            recent_risk,
            complexity_risk,
        ]

    def rank_tests(
        self,
        test_names: List[str],
        commit_features: Dict[str, Union[int, float]],
        test_history: Optional[Dict[str, Dict[str, float]]] = None,
        directly_modified_tests: Optional[List[str]] = None,
        alpha: float = 0.30,
    ) -> List[Dict[str, Any]]:
        """Ранжування тестів за ймовірністю падіння та вартістю виконання (Fail Fast).

        Обчислює інтегральний бал за формулою:
            Score(t_i) = P(fail | x_ik) / max(0.1, duration_i)^alpha

        Повертає відсортований список словників:
        [
            {"test_name": ..., "priority_score": ..., "rank": ...},
            ...
        ]
        """
        if not test_names:
            return []

        modified_set = set(directly_modified_tests or [])
        features_matrix = []

        for t in test_names:
            is_mod = t in modified_set
            vec = self.build_feature_vector(t, commit_features, test_history, is_mod)
            features_matrix.append(vec)

        X_arr = np.array(features_matrix)
        X_df = pd.DataFrame(X_arr, columns=FEATURE_NAMES)
        durations = np.maximum(0.1, X_arr[:, 5])  # test_duration (index 5)

        if self.model is not None:
            try:
                # Якщо це класифікатор — беремо ймовірність класу 1 (fail)
                if hasattr(self.model, "predict_proba"):
                    raw_scores = self.model.predict_proba(X_df)[:, 1]
                else:
                    # Якщо це ранжувальник (LGBMRanker) — беремо сирий прогноз релевантності
                    raw_scores = self.model.predict(X_df)
                scores = raw_scores / np.power(durations, alpha) if alpha > 0 else raw_scores
            except Exception:
                # Евристичний fallback якщо модель не змогла виконати predict
                scores = self._heuristic_scores(X_arr)
        else:
            # Евристичний бейзлайн (якщо модель ще не натренована)
            scores = self._heuristic_scores(X_arr)

        # Сортуємо тести за спаданням бала ризику
        ranked_indices = np.argsort(-scores)
        results = []
        for rank, idx in enumerate(ranked_indices, start=1):
            results.append(
                {
                    "test_name": test_names[idx],
                    "priority_score": float(scores[idx]),
                    "rank": rank,
                }
            )

        return results

    def _heuristic_scores(self, X: np.ndarray) -> np.ndarray:
        """Евристична комбінація ознак (fallback до навчання моделі):

        вищий пріоритет тестам, які безпосередньо зачеплені змінами, нещодавно падали
        або мають підвищений ризик складності (complexity_risk).
        """
        failure_rate = X[:, 6]
        is_mod = X[:, 8]
        dist_fail = np.maximum(1.0, X[:, 7])
        complexity_risk = X[:, 10]
        scores = failure_rate * 2.0 + is_mod * 3.0 + (1.0 / dist_fail) + 0.05 * complexity_risk
        return scores
