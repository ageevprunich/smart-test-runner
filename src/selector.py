"""Модуль динамічної селекції тестів за графом залежностей та типами змін коду.

Виконує двоетапну фільтрацію:
1. Відсікання нерелевантних змін (документація, стилі, статичні файли).
2. Аналіз імпортів тестових модулів для виділення прямо чи непрямо зачеплених тестів.
"""

import ast
from pathlib import Path
from typing import Dict, List, Optional, Set, Union

# Файли, зміни в яких гарантовано не ламають юніт-тести коду
NON_CODE_EXTENSIONS = {
    ".md",
    ".txt",
    ".rst",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".svg",
    ".css",
    ".scss",
    ".html",
    ".gitignore",
    ".editorconfig",
    "LICENSE",
}

# Критичні конфігураційні файли, зміна яких вимагає повного прогону тестів
GLOBAL_CONFIG_FILES = {
    "pyproject.toml",
    "setup.py",
    "setup.cfg",
    "requirements.txt",
    "Pipfile",
    "environment.yml",
    "conftest.py",
}


def extract_imports_from_file(file_path: Path) -> Set[str]:
    """Вилучення імен імпортованих модулів із файлу Python через AST."""
    if not file_path.exists() or file_path.suffix != ".py":
        return set()

    imports = set()
    try:
        content = file_path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(content)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    # Зберігаємо базове ім'я модуля (наприклад, 'src.auth' -> 'src.auth' і 'auth')
                    imports.add(alias.name)
                    imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imports.add(node.module)
                    imports.add(node.module.split(".")[0])
    except Exception:
        pass
    return imports


def should_skip_all_tests(changed_files: List[str]) -> bool:
    """Перевірка: якщо змінено виключно документацію або статичні файли, тестування можна пропустити."""
    if not changed_files:
        return True

    for f in changed_files:
        path = Path(f)
        ext = path.suffix.lower()
        filename = path.name
        if filename in GLOBAL_CONFIG_FILES:
            return False
        if ext not in NON_CODE_EXTENSIONS and filename not in NON_CODE_EXTENSIONS:
            return False
    return True


def _module_identifiers(file_path: Path, root: Path) -> Set[str]:
    """Формує набір ідентифікаторів модуля (stem та крапковий шлях відносно root)."""
    ids = {file_path.stem}
    try:
        rel = file_path.relative_to(root).with_suffix("")
        ids.add(str(rel).replace("/", ".").replace("\\", "."))
    except ValueError:
        rel = file_path.with_suffix("")
        ids.add(str(rel).replace("/", ".").replace("\\", "."))
    return ids


def expand_changed_modules(changed_files: List[str], root: Path) -> Set[str]:
    """Транзитивне розширення множини змінених модулів (BFS по локальному графу імпортів)."""
    changed_module_names: Set[str] = set()
    for f in changed_files:
        path = Path(f)
        if path.suffix == ".py":
            changed_module_names.add(path.stem)
            rel = str(path.with_suffix("")).replace("/", ".").replace("\\", ".")
            changed_module_names.add(rel)

    if not changed_module_names or not root.exists():
        return changed_module_names

    # Скануємо локальні вихідні файли (окрім віртуальних середовищ та кешу)
    ignored_dirs = {".venv", "venv", ".git", "__pycache__", ".pytest_cache", "node_modules"}
    local_py_files: List[Path] = []
    for p in root.rglob("*.py"):
        if any(part in ignored_dirs for part in p.parts):
            continue
        local_py_files.append(p)

    # Ітеративно поширюємо вплив змін через граф імпортів
    file_imports = {p: extract_imports_from_file(p) for p in local_py_files}
    changed = True
    while changed:
        changed = False
        for p, imports in file_imports.items():
            if imports.intersection(changed_module_names):
                mod_ids = _module_identifiers(p, root)
                if not mod_ids.issubset(changed_module_names):
                    changed_module_names.update(mod_ids)
                    changed = True

    return changed_module_names


def select_relevant_tests(
    changed_files: List[str],
    all_test_files: List[str],
    project_root: Optional[Union[str, Path]] = None,
) -> List[str]:
    """Динамічна селекція тестів на основі змінених файлів та транзитивних імпортів.

    Повертає підмножину тестових файлів, які необхідно запустити.
    """
    root = Path(project_root) if project_root else Path.cwd()

    # 1. Якщо змінено тільки документацію — повертаємо порожній список (skip)
    if should_skip_all_tests(changed_files):
        return []

    # 2. Якщо змінено глобальні конфіги або conftest.py — безпечний повний запуск
    for f in changed_files:
        if Path(f).name in GLOBAL_CONFIG_FILES:
            return list(all_test_files)

    # 3. Транзитивно виділяємо імена змінених і залежних модулів
    changed_module_names = expand_changed_modules(changed_files, root)

    selected_tests = set()

    for test_file in all_test_files:
        test_path = root / test_file if not Path(test_file).is_absolute() else Path(test_file)

        # Якщо сам тестовий файл змінено у diff — він обов'язково відбирається!
        if test_file in changed_files or str(test_path) in changed_files:
            selected_tests.add(test_file)
            continue

        # Перевіряємо імпорти тесту
        test_imports = extract_imports_from_file(test_path)

        # Якщо тест імпортує будь-який зі змінених або транзитивно зачеплених модулів
        if test_imports.intersection(changed_module_names):
            selected_tests.add(test_file)

    # Якщо за імпортами нічого не вдалося зіставити (наприклад динамічні імпорти) —
    # для безпеки повертаємо всі тести (щоб уникнути пропуску регресій)
    if not selected_tests and any(Path(f).suffix == ".py" for f in changed_files):
        return list(all_test_files)

    return sorted(list(selected_tests))
