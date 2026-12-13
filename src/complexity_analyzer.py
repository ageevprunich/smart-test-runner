"""Модуль статичного аналізу складності програмного коду (Цикломатична складність за МакКейбом).

Використовує бібліотеку radon з резервним механізмом на базі модуля ast
для забезпечення повної надійності та швидкодії без накладних витрат у CI/CD.
"""

import ast
from pathlib import Path
from typing import Dict, List, Optional, Union


class CyclomaticComplexityVisitor(ast.NodeVisitor):
    """Обчислювач цикломатичної складності на базі абстрактного синтаксичного дерева (AST).

    M = E - N + 2P або базово 1 + кількість точок розгалуження (if, for, while, and, or, except).
    """

    def __init__(self):
        self.complexity = 1

    def visit_If(self, node):
        self.complexity += 1
        self.generic_visit(node)

    def visit_IfExp(self, node):
        self.complexity += 1
        self.generic_visit(node)

    def visit_For(self, node):
        self.complexity += 1
        self.generic_visit(node)

    def visit_AsyncFor(self, node):
        self.complexity += 1
        self.generic_visit(node)

    def visit_While(self, node):
        self.complexity += 1
        self.generic_visit(node)

    def visit_ExceptHandler(self, node):
        self.complexity += 1
        self.generic_visit(node)

    def visit_BoolOp(self, node):
        # Кожен додатковий операнд в and/or додає розгалуження
        self.complexity += len(node.values) - 1
        self.generic_visit(node)

    def visit_Assert(self, node):
        self.complexity += 1
        self.generic_visit(node)


def calculate_code_complexity(source_code: str) -> Dict[str, Union[int, float]]:
    """Розрахунок метрик складності для фрагмента вихідного коду Python.

    Повертає словник:
        - max_complexity: максимальна цикломатична складність серед функцій/блоків
        - avg_complexity: середня цикломатична складність
        - total_complexity: сумарна складність
        - functions_count: кількість проаналізованих функцій
    """
    try:
        # Спочатку пробуємо використати бібліотеку radon (якщо встановлена)
        try:
            from radon.complexity import cc_visit

            blocks = cc_visit(source_code)
            if blocks:
                complexities = [b.complexity for b in blocks]
                return {
                    "max_complexity": max(complexities),
                    "avg_complexity": sum(complexities) / len(complexities),
                    "total_complexity": sum(complexities),
                    "functions_count": len(complexities),
                }
        except ImportError:
            pass

        # Резервний швидкий AST-парсер
        tree = ast.parse(source_code)
        func_complexities = []

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                visitor = CyclomaticComplexityVisitor()
                # Рахуємо складність тільки тіла функції
                for child in node.body:
                    visitor.visit(child)
                func_complexities.append(visitor.complexity)

        if func_complexities:
            return {
                "max_complexity": max(func_complexities),
                "avg_complexity": sum(func_complexities) / len(func_complexities),
                "total_complexity": sum(func_complexities),
                "functions_count": len(func_complexities),
            }
        else:
            # Якщо окремих функцій немає — рахуємо складність модуля загалом
            visitor = CyclomaticComplexityVisitor()
            visitor.visit(tree)
            return {
                "max_complexity": visitor.complexity,
                "avg_complexity": float(visitor.complexity),
                "total_complexity": visitor.complexity,
                "functions_count": 1,
            }

    except Exception:
        # У разі синтаксичної невалідності або помилки парсингу diff
        return {
            "max_complexity": 1,
            "avg_complexity": 1.0,
            "total_complexity": 1,
            "functions_count": 0,
        }


def analyze_file_complexity(file_path: Union[str, Path]) -> Dict[str, Union[int, float]]:
    """Аналіз складності файлу з диска."""
    path = Path(file_path)
    if not path.exists() or path.suffix != ".py":
        return {
            "max_complexity": 0,
            "avg_complexity": 0.0,
            "total_complexity": 0,
            "functions_count": 0,
        }
    try:
        content = path.read_text(encoding="utf-8", errors="replace")
        return calculate_code_complexity(content)
    except Exception:
        return {
            "max_complexity": 0,
            "avg_complexity": 0.0,
            "total_complexity": 0,
            "functions_count": 0,
        }
