"""Тести модуля ранжування та пріоритизації тестів TestRanker."""

import numpy as np
import pytest
from src.ranker import TestRanker


def test_ranker_heuristic_fallback():
    """Перевірка коректності ранжування на евристичному fallback без завантаженої моделі."""
    ranker = TestRanker(model_path=None)

    commit_features = {
        "lines_added": 120,
        "lines_deleted": 40,
        "files_changed": 3,
        "max_complexity": 14.0,
        "avg_complexity": 8.5,
    }

    test_history = {
        "test_auth": {"duration": 1.2, "failure_rate": 0.35, "commits_since_last_fail": 2},
        "test_pay": {"duration": 4.5, "failure_rate": 0.05, "commits_since_last_fail": 25},
        "test_ui": {"duration": 0.8, "failure_rate": 0.0, "commits_since_last_fail": 50},
    }

    all_tests = ["test_ui", "test_pay", "test_auth"]
    directly_modified = ["test_auth"]

    ranked = ranker.rank_tests(
        test_names=all_tests,
        commit_features=commit_features,
        test_history=test_history,
        directly_modified_tests=directly_modified,
    )

    assert len(ranked) == 3
    # Тест test_auth повинен бути першим через високий failure_rate та пряму модифікацію
    assert ranked[0]["test_name"] == "test_auth"
    assert ranked[0]["rank"] == 1
    assert ranked[0]["priority_score"] > ranked[1]["priority_score"]


def test_ranker_with_pretrained_lightgbm():
    """Перевірка інференсу на збереженій моделі LightGBM."""
    ranker = TestRanker(model_path="src/models/lightgbm_model.pkl")

    commit_features = {
        "lines_added": 250,
        "lines_deleted": 80,
        "files_changed": 5,
        "max_complexity": 18.0,
        "avg_complexity": 11.0,
    }

    test_history = {
        "test_core": {"duration": 2.1, "failure_rate": 0.40, "commits_since_last_fail": 1},
        "test_docs": {"duration": 0.3, "failure_rate": 0.01, "commits_since_last_fail": 45},
    }

    ranked = ranker.rank_tests(
        test_names=["test_docs", "test_core"],
        commit_features=commit_features,
        test_history=test_history,
        directly_modified_tests=["test_core"],
    )

    assert len(ranked) == 2
    assert ranked[0]["test_name"] == "test_core"
    assert ranked[0]["rank"] == 1
    assert ranked[1]["test_name"] == "test_docs"
    assert ranked[1]["rank"] == 2


def test_ranker_cost_aware_penalizes_slow_tests():
    """Перевірка формули (2.15): швидший тест при однаковому ризику отримує вищий бал."""
    ranker = TestRanker(model_path="src/models/lightgbm_model.pkl")

    commit_features = {
        "lines_added": 50,
        "lines_deleted": 10,
        "files_changed": 1,
        "max_complexity": 5.0,
        "avg_complexity": 3.0,
    }
    test_history = {
        "test_fast": {"duration": 0.2, "failure_rate": 0.20, "commits_since_last_fail": 3},
        "test_slow": {"duration": 15.0, "failure_rate": 0.20, "commits_since_last_fail": 3},
    }

    ranked = ranker.rank_tests(
        test_names=["test_slow", "test_fast"],
        commit_features=commit_features,
        test_history=test_history,
        directly_modified_tests=["test_slow", "test_fast"],
        alpha=0.30,
    )

    assert ranked[0]["test_name"] == "test_fast"
    assert ranked[0]["priority_score"] > ranked[1]["priority_score"]

