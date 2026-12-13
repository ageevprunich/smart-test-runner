"""Тести коректності математичних розрахунків наукових метрик (APFD, APFDc, TTFF, E_CI)."""

import pytest
from experiments.metrics import (
    calculate_apfd,
    calculate_apfd_c,
    calculate_ci_savings,
    calculate_ttff,
)


def test_apfd_ideal_and_worst_order():
    """Перевірка розрахунку APFD на класичному прикладі (Rothermel et al., 2001).

    n = 5 тестів, m = 2 дефекти:
    F1 виявляють {T1, T3}
    F2 виявляє {T2}
    """
    fault_map = {"F1": {"T1", "T3"}, "F2": {"T2"}}

    # 1. Ідеальний порядок: T1, T2, T3, T4, T5
    # TF1 = 1, TF2 = 2 -> sum = 3
    # APFD = 1 - 3/(5*2) + 1/10 = 1 - 0.3 + 0.1 = 0.80
    ideal_order = ["T1", "T2", "T3", "T4", "T5"]
    assert pytest.approx(calculate_apfd(ideal_order, fault_map), 0.001) == 0.80

    # 2. Найгірший порядок: T4, T5, T3, T2, T1
    # TF1 = 3 (T3), TF2 = 4 (T2) -> sum = 7
    # APFD = 1 - 7/10 + 1/10 = 0.40
    worst_order = ["T4", "T5", "T3", "T2", "T1"]
    assert pytest.approx(calculate_apfd(worst_order, fault_map), 0.001) == 0.40


def test_apfd_c_cost_cognizant():
    """Перевірка APFDc з різною тривалістю тестів."""
    fault_map = {"F1": {"T1"}}
    # T1 коштує 10 сек, T2 коштує 1 сек
    durations = {"T1": 10.0, "T2": 1.0}

    # Якщо першим іде дорогий тест T1 (10s), а потім T2 (1s):
    # TotalCost = 11, CC(TF1) = 10, t(TF1) = 10
    # Чисельник: 11 - 10 + 5 = 6
    # Знаменник: 11 * 1 = 11 -> APFDc = 6/11 ≈ 0.545
    order1 = ["T1", "T2"]
    assert pytest.approx(calculate_apfd_c(order1, fault_map, durations), 0.001) == 6.0 / 11.0

    # Якщо першим іде T2 (1s), потім T1 (10s):
    # TotalCost = 11, CC(TF1) = 11, t(TF1) = 10
    # Чисельник: 11 - 11 + 5 = 5
    # APFDc = 5/11 ≈ 0.455 (гірше, бо T1 запустився пізніше)
    order2 = ["T2", "T1"]
    assert pytest.approx(calculate_apfd_c(order2, fault_map, durations), 0.001) == 5.0 / 11.0


def test_ttff_fail_fast():
    failing = {"test_auth", "test_pay"}
    durations = {"test_ui": 5.0, "test_auth": 2.0, "test_pay": 4.0}

    # Якщо test_auth іде першим: TTFF = 2.0 с
    assert calculate_ttff(["test_auth", "test_ui", "test_pay"], failing, durations) == 2.0

    # Якщо спочатку test_ui (5с), потім test_auth (2с): TTFF = 7.0 с
    assert calculate_ttff(["test_ui", "test_auth", "test_pay"], failing, durations) == 7.0


def test_ci_savings_formula():
    # Базовий час = 100 хв, overhead = 0.5 хв, виконання черги = 20 хв
    # Економія = (100 - 20.5) / 100 = 79.5%
    savings = calculate_ci_savings(t_base=100.0, t_overhead=0.5, t_exec=20.0)
    assert pytest.approx(savings, 0.01) == 79.5
