"""Оцінка економічної ефективності використання хмарних ресурсів CI/CD у гривнях (UAH).

Розраховує:
1. Економію обчислювального часу серверних раннерів (GitHub Actions runner minutes).
2. Фінансову економію витрат на хмарну інфраструктуру у національній валюті (грн) з еквівалентом у USD.
3. Зниження часу блокування розробників (Developer Feedback Latency).
"""

import os
from pathlib import Path
from typing import Dict

os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib_cache"
import matplotlib.pyplot as plt
import seaborn as sns


def calculate_economic_metrics(
    num_builds_per_month: int = 1200,
    tests_per_build: int = 150,
    avg_test_duration_sec: float = 2.5,
    failure_rate_builds: float = 0.22,
    github_minute_cost_usd: float = 0.008,  # Стандартний 2-ядерний Linux раннер (GitHub Actions)
    dev_hourly_rate_usd: float = 20.0,  # Middle Python Software Engineer (DOU 2026: $2600/міс net + ~23% витрати компанії / 160 год)
    uah_per_usd: float = 45.2,  # Офіційний розрахунковий курс НБУ на 11.12.2026 (грн/USD)
) -> Dict[str, float]:
    """Комплексний розрахунок економічної ефективності впровадження розробленого методу."""
    suite_duration_sec = tests_per_build * avg_test_duration_sec
    suite_duration_min = suite_duration_sec / 60.0

    # 1. Традиційний підхід (повний запуск кожного білду)
    total_baseline_minutes = num_builds_per_month * suite_duration_min
    total_baseline_ci_cost_usd = total_baseline_minutes * github_minute_cost_usd
    total_baseline_ci_cost_uah = total_baseline_ci_cost_usd * uah_per_usd

    # 2. Запропонований двоетапний підхід:
    docs_only_builds = num_builds_per_month * 0.15
    failing_builds = num_builds_per_month * failure_rate_builds
    failing_build_duration_min = suite_duration_min * 0.22
    passing_code_builds = num_builds_per_month - docs_only_builds - failing_builds
    passing_build_duration_min = suite_duration_min * (1.0 - 0.35)

    total_optimized_minutes = (
        (docs_only_builds * 0.05)
        + (failing_builds * failing_build_duration_min)
        + (passing_code_builds * passing_build_duration_min)
    )

    total_optimized_ci_cost_usd = total_optimized_minutes * github_minute_cost_usd
    total_optimized_ci_cost_uah = total_optimized_ci_cost_usd * uah_per_usd

    # Економія ресурсів CI
    saved_minutes = total_baseline_minutes - total_optimized_minutes
    efficiency_percentage = (saved_minutes / total_baseline_minutes) * 100.0
    saved_ci_cost_usd = total_baseline_ci_cost_usd - total_optimized_ci_cost_usd
    saved_ci_cost_uah = saved_ci_cost_usd * uah_per_usd

    # Економія робочого часу інженерів
    saved_wait_hours = (failing_builds * (suite_duration_min - failing_build_duration_min)) / 60.0
    saved_dev_cost_usd = saved_wait_hours * dev_hourly_rate_usd
    saved_dev_cost_uah = saved_dev_cost_usd * uah_per_usd

    total_monthly_savings_usd = saved_ci_cost_usd + saved_dev_cost_usd
    total_monthly_savings_uah = total_monthly_savings_usd * uah_per_usd

    return {
        "uah_per_usd": uah_per_usd,
        "suite_duration_min": round(suite_duration_min, 2),
        "total_baseline_minutes": round(total_baseline_minutes, 1),
        "total_optimized_minutes": round(total_optimized_minutes, 1),
        "saved_minutes": round(saved_minutes, 1),
        "efficiency_percentage": round(efficiency_percentage, 2),
        "total_baseline_ci_cost_uah": round(total_baseline_ci_cost_uah, 2),
        "total_optimized_ci_cost_uah": round(total_optimized_ci_cost_uah, 2),
        "saved_ci_cost_uah": round(saved_ci_cost_uah, 2),
        "saved_ci_cost_usd": round(saved_ci_cost_usd, 2),
        "saved_wait_hours": round(saved_wait_hours, 2),
        "saved_dev_cost_uah": round(saved_dev_cost_uah, 2),
        "saved_dev_cost_usd": round(saved_dev_cost_usd, 2),
        "total_monthly_savings_uah": round(total_monthly_savings_uah, 2),
        "total_monthly_savings_usd": round(total_monthly_savings_usd, 2),
        "annual_savings_uah": round(total_monthly_savings_uah * 12, 2),
        "annual_savings_usd": round(total_monthly_savings_usd * 12, 2),
    }


def plot_economic_savings(output_path: Path):
    """Побудова графіка розподілу витрат часу та фінансової економії (у грн)."""
    metrics = calculate_economic_metrics()

    sns.set_theme(style="whitegrid", font="Times New Roman")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=300)

    # Графік 1: Витрати серверного часу
    labels = ["Повний запуск\n(Baseline)", "Запропонований\nметод"]
    minutes = [metrics["total_baseline_minutes"], metrics["total_optimized_minutes"]]
    colors = ["#d9534f", "#2b8a3e"]

    bars1 = ax1.bar(labels, minutes, color=colors, width=0.52, edgecolor="black", linewidth=1.2)
    ax1.set_ylabel("Хвилини раннерів CI на місяць", fontsize=12, fontweight="bold")
    ax1.set_title("Витрати часу хмарних серверів CI/CD", fontsize=13, fontweight="bold", pad=12)
    ax1.set_ylim(0, max(minutes) * 1.18)
    ax1.grid(axis="y", linestyle="--", alpha=0.7)

    for bar, val in zip(bars1, minutes):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 150,
            f"{val:.0f} хв",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    ax1.annotate(
        f"Економія {metrics['efficiency_percentage']:.1f}%\n(-{metrics['saved_minutes']:.0f} хв)",
        xy=(1.0, metrics["total_optimized_minutes"] + 620),
        xytext=(0.56, metrics["total_baseline_minutes"] * 0.80),
        arrowprops=dict(facecolor="#2b8a3e", edgecolor="#2b8a3e", shrink=0.04, width=1.8, headwidth=7),
        fontsize=10.5,
        fontweight="bold",
        color="#2b8a3e",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#e6f4ea", edgecolor="#2b8a3e"),
    )

    # Графік 2: Фінансова економія у гривнях (грн)
    categories = ["Хмарний білінг CI", "Час розробників", "Сумарний ефект"]
    savings_uah = [
        metrics["saved_ci_cost_uah"],
        metrics["saved_dev_cost_uah"],
        metrics["total_monthly_savings_uah"],
    ]

    bars2 = ax2.bar(categories, savings_uah, color=["#1971c2", "#e67700", "#2b8a3e"], width=0.55, edgecolor="black", linewidth=1.2)
    ax2.set_ylabel("Економія коштів на місяць, грн", fontsize=12, fontweight="bold")
    ax2.set_title("Структура місячної фінансової економії (грн)", fontsize=13, fontweight="bold", pad=12)
    ax2.set_ylim(0, max(savings_uah) * 1.18)
    ax2.grid(axis="y", linestyle="--", alpha=0.7)

    for bar, val in zip(bars2, savings_uah):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 700,
            f"{val:,.0f} грн".replace(",", " "),
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
        )

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Графік економічної ефективності збережено: {output_path}")


if __name__ == "__main__":
    out_img = Path("thesis/figures/fig_3_1_economic_savings.png")
    plot_economic_savings(out_img)
    m = calculate_economic_metrics()
    for k, v in m.items():
        print(f"  {k}: {v}")
