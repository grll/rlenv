#!/usr/bin/env python3
"""
Validation script for the plugin-based RL environment framework.

This script validates the implementation structure without requiring external dependencies.
"""

import sys
from pathlib import Path

def check_file_exists(file_path: Path, description: str) -> bool:
    """Check if a file exists."""
    if file_path.exists():
        print(f"✓ {description}: {file_path}")
        return True
    else:
        print(f"✗ {description} MISSING: {file_path}")
        return False


def check_python_syntax(file_path: Path) -> bool:
    """Check if a Python file has valid syntax."""
    try:
        with open(file_path, 'r') as f:
            compile(f.read(), str(file_path), 'exec')
        return True
    except SyntaxError as e:
        print(f"  ✗ Syntax error in {file_path}: {e}")
        return False


def main():
    print("\n" + "=" * 80)
    print("Plugin-based RL Environment Framework - Validation")
    print("=" * 80 + "\n")

    base_dir = Path(__file__).parent
    src_dir = base_dir / "src" / "rlenv_plugin_system"

    # Check directory structure
    print("1. Checking directory structure...")
    dirs = [
        (src_dir, "Main package directory"),
        (src_dir / "plugins", "Plugins directory"),
        (base_dir / "tests", "Tests directory"),
    ]

    all_dirs_ok = True
    for dir_path, desc in dirs:
        if dir_path.exists() and dir_path.is_dir():
            print(f"✓ {desc}: {dir_path}")
        else:
            print(f"✗ {desc} MISSING: {dir_path}")
            all_dirs_ok = False

    print(f"\nDirectory structure: {'PASS' if all_dirs_ok else 'FAIL'}\n")

    # Check core files
    print("2. Checking core files...")
    core_files = [
        (src_dir / "__init__.py", "Package init"),
        (src_dir / "types.py", "Type definitions"),
        (src_dir / "plugin.py", "Plugin system"),
        (src_dir / "env.py", "Environment implementation"),
        (src_dir / "runtime.py", "Runtime management"),
        (src_dir / "example.py", "Examples"),
    ]

    files_ok = True
    for file_path, desc in core_files:
        if check_file_exists(file_path, desc):
            if not check_python_syntax(file_path):
                files_ok = False
        else:
            files_ok = False

    print(f"\nCore files: {'PASS' if files_ok else 'FAIL'}\n")

    # Check plugin files
    print("3. Checking plugin files...")
    plugin_files = [
        (src_dir / "plugins" / "__init__.py", "Plugins init"),
        (src_dir / "plugins" / "runtime_plugins.py", "Runtime plugins"),
        (src_dir / "plugins" / "dataset_plugins.py", "Dataset plugins"),
        (src_dir / "plugins" / "step_plugins.py", "Step plugins"),
        (src_dir / "plugins" / "scoring_plugins.py", "Scoring plugins"),
        (src_dir / "plugins" / "middleware_plugins.py", "Middleware plugins"),
    ]

    plugins_ok = True
    for file_path, desc in plugin_files:
        if check_file_exists(file_path, desc):
            if not check_python_syntax(file_path):
                plugins_ok = False
        else:
            plugins_ok = False

    print(f"\nPlugin files: {'PASS' if plugins_ok else 'FAIL'}\n")

    # Check test files
    print("4. Checking test files...")
    test_files = [
        (base_dir / "tests" / "test_plugin_system.py", "Plugin system tests"),
    ]

    tests_ok = True
    for file_path, desc in test_files:
        if check_file_exists(file_path, desc):
            if not check_python_syntax(file_path):
                tests_ok = False
        else:
            tests_ok = False

    print(f"\nTest files: {'PASS' if tests_ok else 'FAIL'}\n")

    # Check configuration files
    print("5. Checking configuration files...")
    config_files = [
        (base_dir / "pyproject.toml", "Project configuration"),
        (base_dir / "README.md", "Documentation"),
    ]

    config_ok = True
    for file_path, desc in config_files:
        if not check_file_exists(file_path, desc):
            config_ok = False

    print(f"\nConfiguration files: {'PASS' if config_ok else 'FAIL'}\n")

    # Count lines of code
    print("6. Code statistics...")
    total_lines = 0
    python_files = list(src_dir.rglob("*.py"))

    for py_file in python_files:
        with open(py_file, 'r') as f:
            lines = len(f.readlines())
            total_lines += lines

    print(f"Total Python files: {len(python_files)}")
    print(f"Total lines of code: {total_lines}")

    # Summary
    print("\n" + "=" * 80)
    print("VALIDATION SUMMARY")
    print("=" * 80)

    all_passed = all_dirs_ok and files_ok and plugins_ok and tests_ok and config_ok

    results = [
        ("Directory structure", all_dirs_ok),
        ("Core files", files_ok),
        ("Plugin files", plugins_ok),
        ("Test files", tests_ok),
        ("Configuration files", config_ok),
    ]

    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {name}")

    print("\n" + "=" * 80)
    if all_passed:
        print("✓ ALL VALIDATIONS PASSED")
    else:
        print("✗ SOME VALIDATIONS FAILED")
    print("=" * 80 + "\n")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
