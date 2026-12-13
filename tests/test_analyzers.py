"""Тести для аналізаторів коду, складності та селекції залежностей."""

from pathlib import Path
from src.complexity_analyzer import calculate_code_complexity
from src.git_analyzer import extract_added_code_chunks
from src.selector import select_relevant_tests, should_skip_all_tests


def test_cyclomatic_complexity_basic_and_branching():
    # Проста лінійна функція: складність = 1
    code_simple = """
def add(a, b):
    return a + b
"""
    res1 = calculate_code_complexity(code_simple)
    assert res1["max_complexity"] == 1

    # Функція з розгалуженнями: if, elif, for, and -> очікувана складність > 3
    code_complex = """
def process(items, flag):
    result = []
    if flag:
        for x in items:
            if x > 0 and x % 2 == 0:
                result.append(x)
            else:
                result.append(-x)
    return result
"""
    res2 = calculate_code_complexity(code_complex)
    assert res2["max_complexity"] >= 4
    assert res2["functions_count"] == 1


def test_selector_skip_docs_only():
    # Якщо змінено тільки readme.md та ліцензію — тестування пропускається
    assert should_skip_all_tests(["README.md", "docs/index.md", "LICENSE"]) is True

    # Якщо змінено хоча б один python-файл — тестування НЕ пропускається
    assert should_skip_all_tests(["README.md", "src/auth.py"]) is False


def test_selector_import_matching(tmp_path: Path):
    # Створюємо тестову структуру модулів у тимчасовій директорії
    test_file = tmp_path / "test_payment.py"
    test_file.write_text(
        """
import pytest
from src.payment import process_transaction

def test_pay():
    assert process_transaction(100)
""",
        encoding="utf-8",
    )

    other_test = tmp_path / "test_users.py"
    other_test.write_text(
        """
def test_user():
    assert True
""",
        encoding="utf-8",
    )

    changed = ["src/payment.py"]
    all_tests = [str(test_file), str(other_test)]

    selected = select_relevant_tests(changed, all_tests, project_root=tmp_path)
    assert str(test_file) in selected
    assert str(other_test) not in selected


def test_extract_added_chunks():
    diff_sample = """
--- a/main.py
+++ b/main.py
@@ -1,3 +1,5 @@
 import os
+def new_feature(x):
+    return x * 2
-old_feature()
"""
    added = extract_added_code_chunks(diff_sample)
    assert "def new_feature(x):" in added
    assert "old_feature()" not in added


def test_selector_transitive_import_matching(tmp_path: Path):
    """Перевірка транзитивного відбору: test_cli -> src.cli -> src.ranker."""
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "__init__.py").write_text("", encoding="utf-8")
    (src_dir / "ranker.py").write_text("def rank(): return []\n", encoding="utf-8")
    (src_dir / "cli.py").write_text("from src.ranker import rank\n", encoding="utf-8")

    test_cli = tmp_path / "test_cli.py"
    test_cli.write_text("from src.cli import rank\n", encoding="utf-8")
    test_other = tmp_path / "test_other.py"
    test_other.write_text("def test_noop(): pass\n", encoding="utf-8")

    selected = select_relevant_tests(
        changed_files=["src/ranker.py"],
        all_test_files=[str(test_cli), str(test_other)],
        project_root=tmp_path,
    )
    assert str(test_cli) in selected
    assert str(test_other) not in selected

