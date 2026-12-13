"""Розрахунок наукових метрик пріоритизації та селекції тестів у CI/CD.

Реалізація формул відповідно до Розділу 1 кваліфікаційної роботи:
- APFD (1.1) за Rothermel et al. (2001)
- APFDc (1.2) за Elbaum, Malishevsky, Rothermel (2002)
- TTFF (Time to First Failure)
- Net CI resource savings (1.3)
"""

from typing import Dict, List, Optional, Set, Union


def calculate_apfd(
    prioritized_tests: List[str],
    fault_map: Dict[str, Set[str]],
    total_suite_size: Optional[int] = None,
) -> float:
    """Розрахунок APFD (Average Percentage of Faults Detected) за формулою (1.1).

    APFD = 1 - (sum_{i=1}^m TF_i) / (n * m) + 1 / (2 * n)

    Параметри:
        prioritized_tests: впорядкований список назв тестів у черзі виконання
        fault_map: словник {fault_id: set(tests_detecting_this_fault)}
        total_suite_size: опціонально, загальний розмір повного набору n
                          (якщо виконувався лише відібраний піднабір)

    Повертає:
        Значення APFD у діапазоні [0.0, 1.0].
    """
    if not fault_map:
        return 1.0  # Дефектів у збірці не було — всі тести успішні

    n = total_suite_size if total_suite_size is not None else len(prioritized_tests)
    if n == 0:
        return 1.0

    m = len(fault_map)
    # Позиція кожного тесту в черзі (1-indexed за стандартом APFD)
    test_positions = {test_name: idx + 1 for idx, test_name in enumerate(prioritized_tests)}

    tf_sum = 0
    detected_faults_count = 0

    for fault_id, detecting_tests in fault_map.items():
        # Знаходимо мінімальний порядковий номер тесту, що виявив цей дефект
        positions = [test_positions[t] for t in detecting_tests if t in test_positions]
        if positions:
            tf_i = min(positions)
            tf_sum += tf_i
            detected_faults_count += 1
        else:
            # Дефект не виявлено відібраними тестами (песимістична оцінка n + 1)
            tf_sum += n + 1

    apfd = 1.0 - (tf_sum / (n * m)) + (1.0 / (2.0 * n))
    # Обмеження числових неточностей до діапазону [0.0, 1.0]
    return max(0.0, min(1.0, apfd))


def calculate_apfd_c(
    prioritized_tests: List[str],
    fault_map: Dict[str, Set[str]],
    test_durations: Dict[str, float],
    fault_severities: Optional[Dict[str, float]] = None,
) -> float:
    """Розрахунок вартісно-орієнтованої метрики APFDc (Cost-cognizant APFD) за формулою (1.2).

    APFDc = [ sum_{i=1}^m f_i * (TotalCost - CC(TF_i) + 0.5 * t(TF_i)) ] / (TotalCost * TotalSeverity)

    Параметри:
        prioritized_tests: впорядкований список назв тестів
        fault_map: словник {fault_id: set(tests_detecting_this_fault)}
        test_durations: тривалість (вартість) кожного тесту {test_name: duration_seconds}
        fault_severities: опціонально, вага критичності {fault_id: severity} (за замовчуванням 1.0)

    Повертає:
        Значення APFDc у діапазоні [0.0, 1.0].
    """
    if not fault_map:
        return 1.0

    if not prioritized_tests:
        return 0.0

    # Безпечний доступ до тривалості (дефолт 1.0 сек, якщо даних бракує)
    durations = [max(0.001, test_durations.get(t, 1.0)) for t in prioritized_tests]
    total_cost = sum(durations)
    if total_cost <= 0:
        return 1.0

    # Обчислюємо кумулятивну вартість для кожного індексу тесту
    # cumulative_cost[idx] = сума вартостей від 0 до idx включно
    cum_costs = []
    current_sum = 0.0
    for d in durations:
        current_sum += d
        cum_costs.append(current_sum)

    test_indices = {test_name: idx for idx, test_name in enumerate(prioritized_tests)}

    total_severity = 0.0
    numerator = 0.0

    for fault_id, detecting_tests in fault_map.items():
        f_i = fault_severities.get(fault_id, 1.0) if fault_severities else 1.0
        total_severity += f_i

        valid_indices = [test_indices[t] for t in detecting_tests if t in test_indices]
        if valid_indices:
            first_idx = min(valid_indices)
            cc_tf = cum_costs[first_idx]
            t_tf = durations[first_idx]
            # Формула: TotalCost - CC(TF_i) + 0.5 * t(TF_i)
            numerator += f_i * (total_cost - cc_tf + 0.5 * t_tf)
        else:
            # Дефект не виявлено взагалі
            numerator += 0.0

    if total_severity <= 0:
        return 1.0

    denominator = total_cost * total_severity
    apfd_c = numerator / denominator
    return max(0.0, min(1.0, apfd_c))


def calculate_ttff(
    prioritized_tests: List[str],
    failing_tests: Set[str],
    test_durations: Dict[str, float],
) -> Optional[float]:
    """Розрахунок часу до першої відмови (Time to First Failure, TTFF).

    Повертає час (в секундах) виконання тестів до першого падіння (режим Fail Fast).
    Якщо жоден тест не впав, повертає None.
    """
    elapsed = 0.0
    for test in prioritized_tests:
        duration = max(0.001, test_durations.get(test, 1.0))
        elapsed += duration
        if test in failing_tests:
            return elapsed
    return None


def calculate_ci_savings(
    t_base: float,
    t_overhead: float,
    t_exec: float,
) -> float:
    """Розрахунок відсотка економії ресурсів CI за формулою (1.3).

    E_CI = [(T_base - (T_overhead + T_exec)) / T_base] * 100%
    """
    if t_base <= 0:
        return 0.0
    savings = ((t_base - (t_overhead + t_exec)) / t_base) * 100.0
    return savings
