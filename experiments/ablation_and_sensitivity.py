"""Абляційне дослідження ознак, аналіз чутливості параметра alpha та масштабування економіки."""

import lightgbm as lgb
import numpy as np
import pandas as pd

from experiments.economic_evaluation import calculate_economic_metrics
from experiments.metrics import calculate_apfd, calculate_apfd_c, calculate_ttff
from experiments.rtptorrent_loader import load_dataset
from experiments.train_and_evaluate import FEATURE_NAMES


def run_ablation_and_sensitivity():
    df = load_dataset()
    split_build = int(df["build_id"].max() * 0.70)
    train_df = df[df["build_id"] <= split_build].copy()
    test_df = df[df["build_id"] > split_build].copy()

    # 1. Аналіз чутливості alpha
    clf_full = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=120,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=5,
        class_weight="balanced",
        random_state=42,
        verbose=-1,
        n_jobs=-1,
    )
    clf_full.fit(train_df[FEATURE_NAMES], train_df["target_failed"])

    print("=== ЧУТЛИВІСТЬ ПАРАМЕТРА ALPHA ===")
    for alpha in [0.0, 0.15, 0.30, 0.50, 1.0]:
        apfds, apfdcs, ttffs = [], [], []
        for b_id in test_df["build_id"].unique():
            b_df = test_df[test_df["build_id"] == b_id]
            failing = set(b_df[b_df["target_failed"] == 1]["test_name"])
            if not failing:
                continue
            all_tests = b_df["test_name"].tolist()
            durations = dict(zip(b_df["test_name"], b_df["test_duration"]))
            dur_arr = np.maximum(0.1, b_df["test_duration"].values)
            probs = clf_full.predict_proba(b_df[FEATURE_NAMES])[:, 1]
            scores = probs / (dur_arr ** alpha) if alpha > 0 else probs
            order = [all_tests[i] for i in np.argsort(-scores)]
            apfds.append(calculate_apfd(order, {"F": failing}))
            apfdcs.append(calculate_apfd_c(order, {"F": failing}, durations))
            ttffs.append(calculate_ttff(order, failing, durations))
        print(f"alpha={alpha:4.2f} -> APFD={np.mean(apfds)*100:.2f}%, APFDc={np.mean(apfdcs)*100:.2f}%, TTFF={np.mean(ttffs):.2f}s")

    # 2. Абляційне дослідження груп ознак (при alpha=0.30)
    feature_groups = {
        "Тільки історія тестів": ["test_duration", "test_failure_rate", "commits_since_last_fail"],
        "Історія + Git churn": ["test_duration", "test_failure_rate", "commits_since_last_fail", "lines_added", "lines_deleted", "files_changed", "is_directly_modified"],
        "Повна модель (+ складність і ризики)": FEATURE_NAMES,
    }
    print("\n=== АБЛЯЦІЙНИЙ АНАЛІЗ ОЗНАК ===")
    for label, cols in feature_groups.items():
        clf_ab = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=120,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=5,
            class_weight="balanced",
            random_state=42,
            verbose=-1,
            n_jobs=-1,
        )
        clf_ab.fit(train_df[cols], train_df["target_failed"])
        apfds, apfdcs, ttffs = [], [], []
        for b_id in test_df["build_id"].unique():
            b_df = test_df[test_df["build_id"] == b_id]
            failing = set(b_df[b_df["target_failed"] == 1]["test_name"])
            if not failing:
                continue
            all_tests = b_df["test_name"].tolist()
            durations = dict(zip(b_df["test_name"], b_df["test_duration"]))
            dur_arr = np.maximum(0.1, b_df["test_duration"].values)
            probs = clf_ab.predict_proba(b_df[cols])[:, 1]
            scores = probs / (dur_arr ** 0.30)
            order = [all_tests[i] for i in np.argsort(-scores)]
            apfds.append(calculate_apfd(order, {"F": failing}))
            apfdcs.append(calculate_apfd_c(order, {"F": failing}, durations))
            ttffs.append(calculate_ttff(order, failing, durations))
        print(f"{label:<38} -> APFD={np.mean(apfds)*100:.2f}%, APFDc={np.mean(apfdcs)*100:.2f}%, TTFF={np.mean(ttffs):.2f}s")

    # 3. Економіка для команд різного масштабу
    print("\n=== ЕКОНОМІЧНИЙ ЕФЕКТ ЗА МАСШТАБОМ КОМАНДИ ===")
    for name, builds, tests in [("Мала (5-8 ос.)", 400, 80), ("Середня (15-20 ос.)", 1200, 150), ("Велика (40+ ос.)", 3500, 320)]:
        m = calculate_economic_metrics(num_builds_per_month=builds, tests_per_build=tests)
        print(f"{name:<20}: base={m['total_baseline_minutes']:.0f} хв, opt={m['total_optimized_minutes']:.0f} хв, saved_min={m['saved_minutes']:.0f}, saved_dev_hr={m['saved_wait_hours']:.2f}, month_uah={m['total_monthly_savings_uah']:.2f}, year_uah={m['annual_savings_uah']:.2f}")


if __name__ == "__main__":
    run_ablation_and_sensitivity()
