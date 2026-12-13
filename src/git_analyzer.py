"""Модуль аналізу змін кодової бази в системі контролю версій Git.

Підтримує як GitPython, так і прямий виклик git CLI для максимальної надійності
та швидкодії як на macOS, так і на Windows.
"""

from pathlib import Path
import re
import subprocess
from typing import Dict, List, Optional, Tuple, Union


def get_git_diff_summary(
    base_ref: str = "HEAD~1",
    target_ref: str = "HEAD",
    repo_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Union[List[str], int, str]]:
    """Отримання зведення змін git diff між гілками/комітами.

    Повертає словник:
        - changed_files: список змінених шляхів
        - lines_added: кількість доданих рядків (+)
        - lines_deleted: кількість видалених рядків (-)
        - diff_text: повний текст diff
    """
    root = Path(repo_path) if repo_path else Path.cwd()

    try:
        # 1. Отримуємо список змінених файлів
        cmd_files = ["git", "diff", "--name-only", f"{base_ref}...{target_ref}"]
        res_files = subprocess.run(
            cmd_files,
            cwd=root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if res_files.returncode != 0:
            # Fallback: звичайний diff двох комітів без 3 точок
            cmd_files = ["git", "diff", "--name-only", base_ref, target_ref]
            res_files = subprocess.run(
                cmd_files,
                cwd=root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )

        if res_files.returncode != 0:
            err_msg = (res_files.stderr or "").strip() or (
                f"git diff завершився з кодом {res_files.returncode}"
            )
            return {
                "changed_files": [],
                "lines_added": 0,
                "lines_deleted": 0,
                "diff_text": "",
                "error": err_msg,
            }

        changed_files = [f.strip() for f in res_files.stdout.splitlines() if f.strip()]

        # 2. Отримуємо коротку статистику (numstat)
        cmd_stat = ["git", "diff", "--numstat", f"{base_ref}...{target_ref}"]
        res_stat = subprocess.run(
            cmd_stat,
            cwd=root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if res_stat.returncode != 0:
            cmd_stat = ["git", "diff", "--numstat", base_ref, target_ref]
            res_stat = subprocess.run(
                cmd_stat,
                cwd=root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )

        lines_added = 0
        lines_deleted = 0
        for line in res_stat.stdout.splitlines():
            parts = line.strip().split()
            if len(parts) >= 3:
                try:
                    lines_added += int(parts[0]) if parts[0] != "-" else 0
                    lines_deleted += int(parts[1]) if parts[1] != "-" else 0
                except ValueError:
                    pass

        # 3. Отримуємо повний текст diff (для аналізу модифікованого коду)
        cmd_diff = ["git", "diff", "-U3", f"{base_ref}...{target_ref}"]
        res_diff = subprocess.run(
            cmd_diff,
            cwd=root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if res_diff.returncode != 0:
            cmd_diff = ["git", "diff", "-U3", base_ref, target_ref]
            res_diff = subprocess.run(
                cmd_diff,
                cwd=root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )

        diff_text = res_diff.stdout

        return {
            "changed_files": changed_files,
            "lines_added": lines_added,
            "lines_deleted": lines_deleted,
            "diff_text": diff_text,
        }

    except Exception as e:
        return {
            "changed_files": [],
            "lines_added": 0,
            "lines_deleted": 0,
            "diff_text": "",
            "error": str(e),
        }


def extract_added_code_chunks(diff_text: str) -> str:
    """Вилучення лише доданих рядків (+) з diff для оцінки складності доданої логіки."""
    added_lines = []
    for line in diff_text.splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            added_lines.append(line[1:])
    return "\n".join(added_lines)
