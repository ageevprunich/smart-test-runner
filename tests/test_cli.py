"""Тести для модуля інтерфейсу командного рядка (CLI) src/cli.py."""

from click.testing import CliRunner
import pytest

from src.cli import discover_test_files, main


def test_discover_test_files(tmp_path):
    """Перевірка автоматичного пошуку тестових файлів."""
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_a.py").write_text("def test_dummy(): pass")
    (tests_dir / "b_test.py").write_text("def test_dummy(): pass")
    (tests_dir / "helper.py").write_text("# not a test")

    discovered = discover_test_files(tests_dir)
    assert len(discovered) == 2
    assert any("test_a.py" in f for f in discovered)
    assert any("b_test.py" in f for f in discovered)


def test_cli_help():
    """Перевірка працездатності команди --help."""
    runner = CliRunner()
    result = runner.invoke(main, ["--help"])
    assert result.exit_code == 0
    assert "SMART TEST RUNNER" in result.output or "Usage:" in result.output
    assert "--base-branch" in result.output
    assert "--dry-run" in result.output


def test_cli_dry_run_run_all():
    """Перевірка виконання симуляції --dry-run з прапорцем --run-all."""
    runner = CliRunner()
    result = runner.invoke(main, ["--run-all", "--dry-run"])
    assert result.exit_code == 0
    assert "SMART TEST RUNNER" in result.output
    assert "СФОРМОВАНА ОПТИМІЗОВАНА ЧЕРГА ТЕСТУВАННЯ" in result.output
    assert "[DRY RUN]" in result.output


def test_cli_git_error_fallback():
    """Перевірка безпечного fallback на повний запуск при неіснуючій базовій гілці Git."""
    runner = CliRunner()
    result = runner.invoke(main, ["--base-branch", "nonexistent-ref-xyz", "--dry-run"])
    assert result.exit_code == 0
    assert "Помилка аналізу Git" in result.output
    assert "Git fallback" in result.output
    assert "СФОРМОВАНА ОПТИМІЗОВАНА ЧЕРГА ТЕСТУВАННЯ" in result.output
