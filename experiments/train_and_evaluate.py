"""Науковий експеримент: навчання та оцінювання моделі LightGBM для пріоритизації тестів.

Порівняння з 4 базовими підходами (Random, Default, Duration, History)
за метриками APFD (1.1) та APFDc (1.2) у часовій розбивці без витоку даних.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import json
import time
import numpy as np
import pandas as pd
try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except (ImportError, OSError):
    HAS_LIGHTGBM = False
    from sklearn.ensemble import HistGradientBoostingClassifier
import joblib

from experiments.rtptorrent_loader import load_dataset
from experiments.metrics import calculate_apfd, calculate_apfd_c, calculate_ttff
from src.ranker import FEATURE_NAMES


def run_experiment(
    data_path: Optional[Path] = None,
    train_ratio: float = 0.70,
    random_seed: int = 42,
    output_dir: Optional[Path] = None,
):
    print("=" * 70)
    print("СТАРТ ЕКСПЕРИМЕНТУ: ПОРІВНЯЛЬНИЙ АНАЛІЗ МЕТОДІВ ПРІОРИТИЗАЦІЇ ТЕСТІВ")
    print("=" * 70)

    out_dir = Path(output_dir) if output_dir else Path("experiments/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir = Path("src/models")
    models_dir.mkdir(parents=True, exist_ok=True)

    # 1. Завантаження даних
    df = load_dataset(data_path)
    total_records = len(df)
    unique_builds = df["build_id"].nunique()
    total_failures = df["target_failed"].sum()
    print(f"Завантажено записів: {total_records} у {unique_builds} збірках.")
    print(f"Зафіксовано падінь тестів: {total_failures} ({total_failures / total_records * 100:.2f}% розрідженість).")

    # 2. Суворе часове розбиття (Walk-forward / Time-split)
    split_build_id = int(unique_builds * train_ratio)
    train_mask = df["build_id"] <= split_build_id
    test_mask = df["build_id"] > split_build_id

    train_df = df[train_mask].copy()
    test_df = df[test_mask].copy()

    print(f"Тренувальний набір: білди 1..{split_build_id} ({len(train_df)} записів)")
    print(f"Тестовий набір: білди {split_build_id + 1}..{unique_builds} ({len(test_df)} записів)")

    X_train = train_df[FEATURE_NAMES]
    y_train = train_df["target_failed"]
    X_test = test_df[FEATURE_NAMES]
    y_test = test_df["target_failed"]

    # 3. Навчання моделі градієнтного бустингу LightGBM
    t0 = time.time()
    if HAS_LIGHTGBM:
        print("\nНавчання моделі LightGBM Classifier (GBDT з вирівнюванням класів)...")
        clf = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=120,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=5,
            class_weight="balanced",
            random_state=random_seed,
            verbose=-1,
            n_jobs=-1,
        )
        clf.fit(X_train, y_train)
        feature_importances = dict(zip(FEATURE_NAMES, [float(v) for v in clf.feature_importances_]))
    else:
        print("\nНавчання моделі HistGradientBoosting (LightGBM-еквівалент у scikit-learn)...")
        clf = HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.03,
            max_leaf_nodes=15,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=random_seed,
        )
        clf.fit(X_train, y_train)
        from sklearn.inspection import permutation_importance
        perm = permutation_importance(clf, X_test, y_test, n_repeats=5, random_state=random_seed)
        feature_importances = dict(zip(FEATURE_NAMES, [float(max(0, imp) * 100) for imp in perm.importances_mean]))

    train_time = time.time() - t0
    print(f"Модель успішно навчено за {train_time:.3f} с.")

    # Збереження натренованої моделі
    model_save_path = models_dir / "lightgbm_model.pkl"
    joblib.dump(clf, model_save_path)
    print(f"Модель збережено у: {model_save_path}")

    # 4. Проведення оцінки на тестових збірках
    test_build_ids = test_df["build_id"].unique()
    results_by_strategy = {
        "LightGBM (Запропонований)": {"apfd": [], "apfd_c": [], "ttff": []},
        "History-based": {"apfd": [], "apfd_c": [], "ttff": []},
        "Duration-based": {"apfd": [], "apfd_c": [], "ttff": []},
        "Default (Вихідний)": {"apfd": [], "apfd_c": [], "ttff": []},
        "Random (Випадковий)": {"apfd": [], "apfd_c": [], "ttff": []},
    }

    eval_builds_with_failures = 0
    inference_times = []

    for b_id in test_build_ids:
        b_df = test_df[test_df["build_id"] == b_id].copy()
        failing_tests = set(b_df[b_df["target_failed"] == 1]["test_name"].tolist())

        # Оцінюємо лише ті збірки, де відбулися регресійні дефекти
        if not failing_tests:
            continue

        eval_builds_with_failures += 1
        fault_map = {f"F_{b_id}": failing_tests}
        durations = dict(zip(b_df["test_name"], b_df["test_duration"]))
        all_tests = b_df["test_name"].tolist()
        dur_arr = b_df["test_duration"].values

        # Стратегія 1: Запропонований Cost-aware LightGBM
        t_inf_0 = time.time()
        X_b = b_df[FEATURE_NAMES]
        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(X_b)[:, 1]
        else:
            probs = clf.predict(X_b)
        inference_times.append(time.time() - t_inf_0)

        # Ранжування з урахуванням оцінки ризику та штрафу на тривалість
        cost_scores = probs / (dur_arr ** 0.30)
        order_lgb = [all_tests[i] for i in np.argsort(-cost_scores)]

        # Стратегія 2: History-based (за комбінацією failure_rate та недавніх падінь)
        hist_scores = b_df["test_failure_rate"] * 2.0 + (1.0 / np.maximum(1.0, b_df["commits_since_last_fail"]))
        order_hist = [all_tests[i] for i in np.argsort(-hist_scores.values)]

        # Стратегія 3: Duration-based (найкоротші тести спочатку)
        order_dur = [all_tests[i] for i in np.argsort(dur_arr)]

        # Стратегія 4: Default (початковий порядок)
        order_def = list(all_tests)

        # Стратегія 5: Random (усереднений за 10 замірами)
        rand_apfd_list = []
        rand_apfdc_list = []
        rand_ttff_list = []
        for r_seed in range(10):
            np.random.seed(random_seed + r_seed)
            order_rnd = np.random.permutation(all_tests).tolist()
            rand_apfd_list.append(calculate_apfd(order_rnd, fault_map))
            rand_apfdc_list.append(calculate_apfd_c(order_rnd, fault_map, durations))
            rand_ttff_list.append(calculate_ttff(order_rnd, failing_tests, durations))

        # Зберігаємо метрики
        results_by_strategy["LightGBM (Запропонований)"]["apfd"].append(calculate_apfd(order_lgb, fault_map))
        results_by_strategy["LightGBM (Запропонований)"]["apfd_c"].append(calculate_apfd_c(order_lgb, fault_map, durations))
        results_by_strategy["LightGBM (Запропонований)"]["ttff"].append(calculate_ttff(order_lgb, failing_tests, durations))

        results_by_strategy["History-based"]["apfd"].append(calculate_apfd(order_hist, fault_map))
        results_by_strategy["History-based"]["apfd_c"].append(calculate_apfd_c(order_hist, fault_map, durations))
        results_by_strategy["History-based"]["ttff"].append(calculate_ttff(order_hist, failing_tests, durations))

        results_by_strategy["Duration-based"]["apfd"].append(calculate_apfd(order_dur, fault_map))
        results_by_strategy["Duration-based"]["apfd_c"].append(calculate_apfd_c(order_dur, fault_map, durations))
        results_by_strategy["Duration-based"]["ttff"].append(calculate_ttff(order_dur, failing_tests, durations))

        results_by_strategy["Default (Вихідний)"]["apfd"].append(calculate_apfd(order_def, fault_map))
        results_by_strategy["Default (Вихідний)"]["apfd_c"].append(calculate_apfd_c(order_def, fault_map, durations))
        results_by_strategy["Default (Вихідний)"]["ttff"].append(calculate_ttff(order_def, failing_tests, durations))

        results_by_strategy["Random (Випадковий)"]["apfd"].append(float(np.mean(rand_apfd_list)))
        results_by_strategy["Random (Випадковий)"]["apfd_c"].append(float(np.mean(rand_apfdc_list)))
        results_by_strategy["Random (Випадковий)"]["ttff"].append(float(np.mean([t for t in rand_ttff_list if t is not None])))

    # 5. Підсумкові показники
    summary_table = []
    for strat, m in results_by_strategy.items():
        mean_apfd = np.mean(m["apfd"]) * 100
        mean_apfd_c = np.mean(m["apfd_c"]) * 100
        mean_ttff = np.mean([t for t in m["ttff"] if t is not None])
        summary_table.append({
            "Стратегія пріоритизації": strat,
            "APFD (%)": round(mean_apfd, 2),
            "APFDc (%)": round(mean_apfd_c, 2),
            "TTFF (сек)": round(mean_ttff, 2),
        })

    summary_df = pd.DataFrame(summary_table)
    avg_inference_ms = np.mean(inference_times) * 1000

    print("\n" + "=" * 70)
    print(f"РЕЗУЛЬТАТИ ВАЛІДАЦІЇ НА ТЕСТОВИХ ЗБІРКАХ (Оцінено {eval_builds_with_failures} збірок з дефектами)")
    print("=" * 70)
    print(summary_df.to_string(index=False))
    print(f"\nСередній час інференсу LightGBM: {avg_inference_ms:.2f} мс на одну збірку.")

    # Збереження JSON для побудови графіків
    exp_data = {
        "summary": summary_table,
        "feature_importances": feature_importances,
        "raw_results": results_by_strategy,
        "avg_inference_ms": avg_inference_ms,
        "eval_builds_count": eval_builds_with_failures,
    }
    with open(out_dir / "experiment_results.json", "w", encoding="utf-8") as f:
        json.dump(exp_data, f, ensure_ascii=False, indent=2)

    print(f"Результати експерименту збережено у: {out_dir / 'experiment_results.json'}")
    return exp_data


if __name__ == "__main__":
    run_experiment()
