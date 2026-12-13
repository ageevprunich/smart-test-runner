"""Головний модуль командного рядка (CLI) для динамічної селекції та пріоритизації тестів.

Забезпечує повний конвеєр:
1. Аналіз git diff для визначення змінених файлів і функцій.
2. Розрахунок цикломатичної складності за МакКейбом через Radon/AST.
3. Селекція релевантних тестів за типами змін та графом імпортів.
4. Інференс моделі машинного навчання (LightGBM) для розрахунку пріоритету (Fail-Fast).
5. Формування впорядкованої черги та виконання тестувального раннера (pytest).
"""

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

import click

from src.complexity_analyzer import calculate_code_complexity
from src.git_analyzer import extract_added_code_chunks, get_git_diff_summary
from src.ranker import TestRanker
from src.selector import select_relevant_tests, should_skip_all_tests


@dataclass
class ExecutionSummary:
    """Підсумкова інформація про виконання конвеєра тестування."""

    total_tests_discovered: int
    selected_tests_count: int
    skipped_tests_count: int
    is_all_skipped: bool
    pipeline_duration_sec: float
    runner_return_code: int
    executed_order: List[str]


def discover_test_files(tests_dir: Path, project_root: Optional[Path] = None) -> List[str]:
    """Автоматичний пошук тестових файлів у проєкті з поверненням відносних POSIX-шляхів."""
    if not tests_dir.exists():
        return []
    root = project_root or tests_dir.parent
    test_files = []
    for pattern in ("test_*.py", "*_test.py"):
        for p in tests_dir.rglob(pattern):
            try:
                rel = p.relative_to(root).as_posix()
            except ValueError:
                rel = p.as_posix()
            if rel not in test_files:
                test_files.append(rel)
    return sorted(test_files)


def parse_junit_results(xml_path: Path, ordered_tests: List[str]) -> Dict[str, Dict[str, float]]:
    """Розбір JUnit XML-звіту pytest для точної фіксації тривалості та статусу кожного файлу."""
    per_file: Dict[str, Dict[str, float]] = {}
    if not xml_path.exists():
        return per_file

    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        for tc in root.iter("testcase"):
            classname = tc.attrib.get("classname", "")
            duration = float(tc.attrib.get("time", 0.0))
            failed = tc.find("failure") is not None or tc.find("error") is not None

            # Зіставляємо classname (напр. tests.test_ranker) із відносним шляхом файлу
            matched_file = None
            mod_path = classname.replace(".", "/")
            for t_file in ordered_tests:
                t_no_ext = t_file[:-3] if t_file.endswith(".py") else t_file
                if mod_path == t_no_ext or mod_path.startswith(t_no_ext + ".") or Path(t_file).stem in classname:
                    matched_file = t_file
                    break

            if matched_file:
                entry = per_file.setdefault(matched_file, {"duration": 0.0, "failed": 0.0})
                entry["duration"] += duration
                if failed:
                    entry["failed"] = 1.0
    except Exception:
        pass
    return per_file


def load_test_history(history_file_path: Optional[Path]) -> Dict[str, Dict[str, float]]:
    """Завантаження ретроспективної телеметрії тестів (duration, failure_rate, recency)."""
    if history_file_path and history_file_path.exists():
        try:
            with open(history_file_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_test_history(
    history_file_path: Path,
    history: Dict[str, Dict[str, float]],
) -> None:
    """Збереження оновленої телеметрії прогонів тестів."""
    try:
        history_file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(history_file_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)
    except Exception:
        pass


@click.command(name="smart-test-runner")
@click.option(
    "--base-branch",
    default="origin/main",
    show_default=True,
    help="Базова гілка Git для порівняння змін (git diff).",
)
@click.option(
    "--tests-dir",
    default="tests",
    show_default=True,
    help="Каталог з автоматизованими тестами проєкту.",
)
@click.option(
    "--model-path",
    default="src/models/lightgbm_model.pkl",
    show_default=True,
    help="Шлях до натренованої моделі LightGBM (pkl).",
)
@click.option(
    "--history-file",
    default=".test_history.json",
    show_default=True,
    help="Файл збереження локальної телеметрії виконань тестів.",
)
@click.option(
    "--maxfail",
    default=1,
    show_default=True,
    type=int,
    help="Зупиняти виконання тестів після N помилок (стратегія Fail-Fast).",
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Вивести чергу запуску та оцінки ризику без реального виконання тестів.",
)
@click.option(
    "--run-all",
    is_flag=True,
    default=False,
    help="Пріоритизувати та виконати всі знайдені тести (без фільтрації селектором).",
)
@click.option(
    "--verbose",
    "-v",
    is_flag=True,
    default=False,
    help="Детальний лог обчислення метрик та ознак.",
)
def main(
    base_branch: str,
    tests_dir: str,
    model_path: str,
    history_file: str,
    maxfail: int,
    dry_run: bool,
    run_all: bool,
    verbose: bool,
) -> None:
    """Динамічна селекція та пріоритизація тестів у процесах CI/CD на основі аналізу коду."""
    t_start = time.time()
    click.echo("=" * 72)
    click.echo(" SMART TEST RUNNER | СИСТЕМА ДИНАМІЧНОЇ СЕЛЕКЦІЇ ТА ПРІОРИТИЗАЦІЇ ")
    click.echo("=" * 72)

    project_root = Path.cwd()
    tests_path = project_root / tests_dir

    # 1. Пошук доступних тестів (відносні POSIX-шляхи)
    all_tests = discover_test_files(tests_path, project_root=project_root)
    if not all_tests:
        click.secho(f"[УВАГА] У каталозі '{tests_dir}' не знайдено жодних тестів.", fg="yellow")
        sys.exit(0)

    click.echo(f"[*] Виявлено тестів у проєкті: {len(all_tests)}")

    # 2. Аналіз змін через Git
    git_failed = False
    try:
        diff_summary = get_git_diff_summary(base_ref=base_branch, target_ref="HEAD", repo_path=project_root)
        if diff_summary.get("error"):
            git_failed = True
            click.secho(
                f"[!] Помилка аналізу Git ({diff_summary['error']}). Застосовується повний запуск.",
                fg="yellow",
            )
            changed_files = []
            lines_added = 0
            lines_deleted = 0
            diff_text = ""
        else:
            changed_files = diff_summary["changed_files"]
            lines_added = int(diff_summary["lines_added"])
            lines_deleted = int(diff_summary["lines_deleted"])
            diff_text = str(diff_summary["diff_text"])
    except Exception as e:
        git_failed = True
        click.secho(f"[!] Помилка аналізу Git ({e}). Застосовується повний запуск.", fg="yellow")
        changed_files = []
        lines_added = 0
        lines_deleted = 0
        diff_text = ""

    click.echo(f"[*] Модифікованих файлів: {len(changed_files)}")
    if verbose and changed_files:
        for f in changed_files[:5]:
            click.echo(f"    - {f}")
        if len(changed_files) > 5:
            click.echo(f"    ... і ще {len(changed_files) - 5} файлів")

    # 3. Етап селекції (відсіювання нерелевантних змін)
    if run_all or git_failed:
        if run_all:
            click.echo("[*] Прапорець --run-all: селекцію пропущено, пріоритизуються всі виявлені тести.")
        else:
            click.echo("[*] Аварійний режим (Git fallback): селекцію пропущено, пріоритизуються всі виявлені тести.")
        selected_tests = list(all_tests)
    else:
        if changed_files and should_skip_all_tests(changed_files):
            click.secho(
                "\n[+] Зміни стосуються виключно документації або статичних файлів.",
                fg="green",
                bold=True,
            )
            click.secho("[+] Регресійне тестування безпечно пропущено! Економія часу: 100%.", fg="green")
            duration = time.time() - t_start
            click.echo(f"[*] Час роботи аналізатора: {duration:.3f} с.")
            sys.exit(0)

        selected_tests = select_relevant_tests(
            changed_files=changed_files,
            all_test_files=all_tests,
            project_root=project_root,
        )

        skipped_count = len(all_tests) - len(selected_tests)
        savings_pct = (skipped_count / len(all_tests) * 100) if all_tests else 0.0
        click.echo(
            f"[*] Результат селекції: відібрано {len(selected_tests)} із {len(all_tests)} тестів "
            f"(відсіяно {skipped_count} нерелевантних, економія {savings_pct:.1f}%)"
        )

    if not selected_tests:
        click.secho("[+] Релевантних тестів не виявлено. Завершення.", fg="green")
        sys.exit(0)

    # 4. Статичний аналіз складності коду за МакКейбом
    added_code = extract_added_code_chunks(diff_text)
    complexity_metrics = calculate_code_complexity(added_code)
    click.echo(
        f"[*] Метрики змін коду: +{lines_added} / -{lines_deleted} рядків; "
        f"макс. цикломатична складність = {complexity_metrics['max_complexity']:.1f}"
    )

    # 5. Завантаження історії та пріоритизація (ML Inference)
    history_path = project_root / history_file
    test_history = load_test_history(history_path)

    commit_features = {
        "lines_added": lines_added,
        "lines_deleted": lines_deleted,
        "files_changed": len(changed_files),
        "max_complexity": complexity_metrics["max_complexity"],
        "avg_complexity": complexity_metrics["avg_complexity"],
    }

    # Визначаємо безпосередньо зачеплені тести (змінені файли або імпортують змінений код)
    if run_all and changed_files and not should_skip_all_tests(changed_files):
        directly_modified = select_relevant_tests(
            changed_files=changed_files,
            all_test_files=selected_tests,
            project_root=project_root,
        )
    elif not run_all and changed_files:
        directly_modified = list(selected_tests)
    else:
        directly_modified = [t for t in selected_tests if t in changed_files]

    ranker = TestRanker(model_path=project_root / model_path)
    ranked_results = ranker.rank_tests(
        test_names=selected_tests,
        commit_features=commit_features,
        test_history=test_history,
        directly_modified_tests=directly_modified,
    )

    ordered_tests = [r["test_name"] for r in ranked_results]

    click.echo("\n" + "-" * 72)
    click.echo(" СФОРМОВАНА ОПТИМІЗОВАНА ЧЕРГА ТЕСТУВАННЯ (FAIL-FAST ПРІОРИТЕТ)")
    click.echo("-" * 72)
    for r in ranked_results[:10]:
        t_name = Path(r["test_name"]).name
        click.echo(f"  {r['rank']:2d}. [Ризик: {r['priority_score']:6.4f}] {t_name}")
    if len(ranked_results) > 10:
        click.echo(f"  ... і ще {len(ranked_results) - 10} тестів у черзі.")

    # 6. Виконання тестів або dry-run
    if dry_run:
        click.secho("\n[DRY RUN] Режим симуляції. Реальний запуск pytest не виконується.", fg="cyan")
        duration = time.time() - t_start
        click.echo(f"[*] Час прийняття рішення: {duration * 1000:.1f} мс.")
        sys.exit(0)

    click.echo("\n" + "=" * 72)
    click.echo(" ЗАПУСК РАННЕРА PYTEST ІЗ ДИНАМІЧНОЮ ЧЕРГОЮ ТА СТРАТЕГІЄЮ FAIL-FAST")
    click.echo("=" * 72)

    with tempfile.NamedTemporaryFile(suffix=".xml", delete=False) as tmp_xml:
        junit_xml_path = Path(tmp_xml.name)

    pytest_cmd = [sys.executable, "-m", "pytest"] + ordered_tests + [f"--junitxml={junit_xml_path}"]
    if maxfail > 0:
        pytest_cmd.append(f"--maxfail={maxfail}")

    t_runner_start = time.time()
    try:
        res = subprocess.run(pytest_cmd)
        runner_duration = time.time() - t_runner_start
        junit_stats = parse_junit_results(junit_xml_path, ordered_tests)
    finally:
        junit_xml_path.unlink(missing_ok=True)

    # 7. Оновлення ретроспективної телеметрії за точними даними JUnit XML
    for t_name in ordered_tests:
        curr = test_history.get(t_name, {"duration": 1.0, "failure_rate": 0.05, "commits_since_last_fail": 10})
        file_stat = junit_stats.get(t_name)

        if file_stat is not None:
            is_failed = file_stat["failed"]
            measured_dur = max(0.01, file_stat["duration"])
            new_duration = round(curr["duration"] * 0.5 + measured_dur * 0.5, 3) if t_name in test_history else round(measured_dur, 3)
            new_fail_rate = round(curr["failure_rate"] * 0.9 + is_failed * 0.1, 4)
            new_commits_since = 0 if is_failed == 1.0 else min(50, int(curr["commits_since_last_fail"]) + 1)
            test_history[t_name] = {
                "duration": new_duration,
                "failure_rate": new_fail_rate,
                "commits_since_last_fail": new_commits_since,
            }
        elif res.returncode == 0:
            # Fallback якщо JUnit XML не згенеровано при успішному запуску
            test_history[t_name] = {
                "duration": round(runner_duration / max(1, len(ordered_tests)), 3),
                "failure_rate": round(curr["failure_rate"] * 0.9, 4),
                "commits_since_last_fail": min(50, int(curr["commits_since_last_fail"]) + 1),
            }

    save_test_history(history_path, test_history)

    total_time = time.time() - t_start
    click.echo("\n" + "-" * 72)
    if res.returncode == 0:
        click.secho(f"[УСПІХ] Усі відібрані тести пройдено успішно за {runner_duration:.2f} с!", fg="green", bold=True)
    else:
        click.secho(
            f"[ВІДХИЛЕНО] Регресійний дефект виявлено у перших тестах черги за {runner_duration:.2f} с (Fail-Fast)!",
            fg="red",
            bold=True,
        )
    click.echo(f"[*] Загальний час роботи конвеєра: {total_time:.2f} с.")
    sys.exit(res.returncode)


if __name__ == "__main__":
    main()
