"""Генератор структурних діаграм (300 DPI PNG) для заміни ASCII-схем у Розділах 2 і 3."""

import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib_cache"
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def _draw_box(ax, x, y, w, h, text, facecolor="#F8F9FA", edgecolor="#212529", fontsize=10, bold=False):
    box = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.4,
    )
    ax.add_patch(box)
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        family="DejaVu Sans",
        color="#111111",
    )


def _draw_arrow(ax, x1, y1, x2, y2, label=None, label_offset=(0.0, 0.0)):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="->", lw=1.5, color="#212529"),
    )
    if label:
        ax.text(
            (x1 + x2) / 2 + label_offset[0],
            (y1 + y2) / 2 + label_offset[1],
            label,
            fontsize=9.5,
            fontweight="bold",
            ha="center",
            va="center",
            color="#111111",
        )


def generate_flowchart_fig_2_1(out_path: Path):
    """Рисунок 2.1 — Блок-схема двоетапного методу динамічної селекції та пріоритизації тестів."""
    fig, ax = plt.subplots(figsize=(8.5, 9.5), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)
    ax.axis("off")

    _draw_box(ax, 5.0, 11.2, 5.2, 0.75, "Подія: Git Commit / Pull Request", facecolor="#E7F5FF", edgecolor="#1971C2", bold=True)
    _draw_arrow(ax, 5.0, 10.82, 5.0, 10.28)

    _draw_box(ax, 5.0, 9.8, 5.6, 0.85, "Зчитування git diff --numstat\nта переліку модифікованих файлів")
    _draw_arrow(ax, 5.0, 9.37, 5.0, 8.83)

    _draw_box(ax, 5.0, 8.35, 5.8, 0.85, "Перевірка типів змінених артефактів:\nзмінено виключно *.md, *.txt, *.css?", facecolor="#FFF9DB", edgecolor="#E67700", bold=True)

    # Ліва гілка (ТАК) — виходить із центру нижньої грані жовтого блоку
    _draw_arrow(ax, 5.0, 7.90, 1.8, 7.05, label="ТАК", label_offset=(-0.35, 0.15))
    _draw_box(ax, 1.8, 6.5, 3.0, 1.0, "Пропуск тестування:\nCI завершено за 0.05 с\n(економія 100%)", facecolor="#EBFBEE", edgecolor="#2B8A3E", fontsize=9.5, bold=True)

    # Права/основна гілка (НІ) — виходить із центру нижньої грані жовтого блоку
    _draw_arrow(ax, 5.0, 7.90, 6.2, 7.05, label="НІ", label_offset=(0.35, 0.15))
    _draw_box(ax, 6.2, 6.5, 5.2, 1.05, "Етап 1 (Селекція):\nпобудова транзитивного графа імпортів (AST)\nта відсікання непов'язаних тестів", fontsize=9.5)
    _draw_arrow(ax, 6.2, 5.97, 6.2, 5.38)

    _draw_box(ax, 6.2, 4.75, 5.4, 1.15, "Вилучення 11-вимірного вектора ознак X_i:\n1. Git churn (+ / - рядки, файли)\n2. Цикломатична складність МакКейба (Radon/AST)\n3. Історична телеметрія тестів", fontsize=9.2)
    _draw_arrow(ax, 6.2, 4.17, 6.2, 3.58)

    _draw_box(ax, 6.2, 3.05, 5.2, 0.95, "Етап 2 (Інференс LightGBM):\nоцінка ймовірності падіння P(fail | X_i)", facecolor="#F3F0FF", edgecolor="#5F3DC4", fontsize=9.5, bold=True)
    _draw_arrow(ax, 6.2, 2.57, 6.2, 2.02)

    _draw_box(ax, 6.2, 1.55, 5.4, 0.85, "Вартісно-орієнтований бал (Fail-Fast):\nScore(t_i) = P(fail | X_i) / max(0.1, d(t_i))^0.30", fontsize=9.5)
    _draw_arrow(ax, 6.2, 1.12, 6.2, 0.68)

    _draw_box(ax, 6.2, 0.35, 5.2, 0.6, "Запуск: pytest t_1 t_2 ... t_m --maxfail=1", facecolor="#FFF5F5", edgecolor="#C92A2A", fontsize=9.5, bold=True)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Збережено блок-схему: {out_path}")


def generate_architecture_fig_3_1(out_path: Path):
    """Рисунок 3.1 — Архітектура та схема взаємодії модулів програмного комплексу."""
    fig, ax = plt.subplots(figsize=(10.5, 7.5), dpi=300)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 9.5)
    ax.axis("off")

    # Верхній блок: CLI
    _draw_box(ax, 6.0, 8.7, 9.2, 0.95, "ІНТЕРФЕЙС КОРИСТУВАЧА ТА CI/CD\nCLI-утиліта smart-test-runner (src/cli.py, Click)", facecolor="#E7F5FF", edgecolor="#1971C2", fontsize=10.5, bold=True)

    # 3 аналізатори
    _draw_arrow(ax, 3.2, 8.22, 2.1, 7.25)
    _draw_arrow(ax, 6.0, 8.22, 6.0, 7.25)
    _draw_arrow(ax, 8.8, 8.22, 9.9, 7.25)

    _draw_box(ax, 2.1, 6.35, 3.3, 1.65, "Git Analyzer\n(src/git_analyzer.py)\n• git diff --numstat\n• список файлів\n• додані фрагменти (+)", fontsize=9.2)
    _draw_box(ax, 6.0, 6.35, 3.3, 1.65, "Complexity Analyzer\n(src/complexity_analyzer.py)\n• Radon + AST visitor\n• складність МакКейба\n• max / avg складність", fontsize=9.2)
    _draw_box(ax, 9.9, 6.35, 3.3, 1.65, "Test Selector\n(src/selector.py)\n• фільтр артефактів\n• BFS-граф імпортів\n• глобальні конфіги", fontsize=9.2)

    _draw_arrow(ax, 2.1, 5.52, 4.4, 4.55)
    _draw_arrow(ax, 6.0, 5.52, 6.0, 4.55)
    _draw_arrow(ax, 9.9, 5.52, 7.6, 4.55)

    # Ядро ML
    _draw_box(ax, 6.0, 3.65, 9.4, 1.65, "АНАЛІТИЧНЕ ЯДРО ПРІОРИТИЗАЦІЇ — TestRanker (src/ranker.py)\n• Завантаження моделі LightGBM (src/models/lightgbm_model.pkl)\n• Векторизація 11 ознак та інференс P(fail | X_i)\n• Зважений розрахунок Score = P(fail) / max(0.1, Duration)^0.30 | Cold-Start Fallback", facecolor="#F3F0FF", edgecolor="#5F3DC4", fontsize=9.5, bold=True)

    _draw_arrow(ax, 6.0, 2.82, 6.0, 2.15, label="Впорядкована черга тестів", label_offset=(1.6, 0.0))

    # Нижній блок: Runner & JUnit Telemetry
    _draw_box(ax, 6.0, 1.25, 9.4, 1.65, "ТЕСТОВИЙ РАННЕР ТА ЗВОРОТНИЙ ЗВ'ЯЗОК ТЕЛЕМЕТРІЇ\npytest test_1.py test_2.py ... --maxfail=1 --junitxml=...\n• Виконання в порядку спадання ризику (Fail-Fast)\n• Парсинг JUnit XML -> оновлення тривалості й статусів у .test_history.json", facecolor="#EBFBEE", edgecolor="#2B8A3E", fontsize=9.5, bold=True)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Збережено схему архітектури: {out_path}")


if __name__ == "__main__":
    generate_flowchart_fig_2_1(Path("thesis/figures/fig_2_0_flowchart.png"))
    generate_architecture_fig_3_1(Path("thesis/figures/fig_3_0_architecture.png"))
