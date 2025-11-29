#!/usr/bin/env python
"""
Verify the structure of the dataclass-based RL environment framework.

This script checks that all files exist and have the expected structure.
"""

import os
import sys
from pathlib import Path


def main():
    print("=" * 80)
    print("Verifying Dataclass-Based RL Environment Framework Structure")
    print("=" * 80)

    base_dir = Path(__file__).parent
    src_dir = base_dir / "src" / "rlenv_dataclass_env"

    # Expected files (relative to src_dir)
    expected_files = {
        "Core Modules": [
            ("types.py", src_dir),
            ("env.py", src_dir),
            ("shortcuts.py", src_dir),
            ("runtime.py", src_dir),
            ("runner.py", src_dir),
            ("server.py", src_dir),
            ("example.py", src_dir),
            ("__init__.py", src_dir),
        ],
        "Tests": [
            ("test_basic.py", base_dir / "tests"),
            ("__init__.py", base_dir / "tests"),
        ],
        "Configuration": [
            ("pyproject.toml", base_dir),
            ("README.md", base_dir),
            ("tasks.jsonl", base_dir),
        ]
    }

    all_ok = True

    for category, files in expected_files.items():
        print(f"\n[{category}]")
        for filename, basepath in files:
            filepath = basepath / filename
            if filepath.exists():
                size = filepath.stat().st_size
                lines = len(filepath.read_text().splitlines())
                print(f"  ✓ {filename:30s} ({lines:4d} lines, {size:6d} bytes)")
            else:
                print(f"  ✗ {filename:30s} MISSING!")
                all_ok = False

    # Check file counts
    print("\n[Statistics]")
    py_files = list(src_dir.glob("*.py"))
    total_lines = sum(len(f.read_text().splitlines()) for f in py_files)
    total_size = sum(f.stat().st_size for f in py_files)

    print(f"  Total Python files: {len(py_files)}")
    print(f"  Total lines of code: {total_lines}")
    print(f"  Total size: {total_size:,} bytes")

    # Check imports (syntax validation)
    print("\n[Syntax Validation]")
    import py_compile

    for py_file in py_files:
        try:
            py_compile.compile(str(py_file), doraise=True)
            print(f"  ✓ {py_file.name:30s} syntax OK")
        except py_compile.PyCompileError as e:
            print(f"  ✗ {py_file.name:30s} syntax ERROR: {e}")
            all_ok = False

    # Check key features in files
    print("\n[Feature Verification]")

    checks = [
        ("types.py", "class Task:", "Task dataclass"),
        ("types.py", "class Observation:", "Observation dataclass"),
        ("types.py", "class Trajectory:", "Trajectory dataclass"),
        ("env.py", "class Env:", "Env dataclass"),
        ("env.py", "def simple_env", "simple_env constructor"),
        ("env.py", "def compose_env", "compose_env constructor"),
        ("shortcuts.py", "def http_step", "http_step function"),
        ("shortcuts.py", "def load_jsonl", "load_jsonl function"),
        ("shortcuts.py", "def docker_runtime", "docker_runtime function"),
        ("runtime.py", "class RuntimeManager:", "RuntimeManager class"),
        ("runner.py", "class EpisodeRunner:", "EpisodeRunner class"),
        ("server.py", "class EnvServer:", "EnvServer class"),
        ("example.py", "def example_simple_env", "Simple env example"),
        ("example.py", "class MLPipelineEnv", "ML Pipeline example"),
    ]

    for filename, search_str, description in checks:
        filepath = src_dir / filename
        if filepath.exists():
            content = filepath.read_text()
            if search_str in content:
                print(f"  ✓ {description:40s} found in {filename}")
            else:
                print(f"  ✗ {description:40s} NOT FOUND in {filename}")
                all_ok = False
        else:
            print(f"  ✗ {description:40s} file {filename} missing")
            all_ok = False

    # Summary
    print("\n" + "=" * 80)
    if all_ok:
        print("✓ ALL CHECKS PASSED!")
        print("\nThe framework is complete and ready to use.")
        print("\nTo install dependencies:")
        print("  pip install docker fastapi uvicorn pydantic requests pyyaml")
        print("\nTo run examples:")
        print("  PYTHONPATH=src python -m rlenv_dataclass_env.example")
        print("\nTo run tests:")
        print("  PYTHONPATH=src pytest tests/")
    else:
        print("✗ SOME CHECKS FAILED!")
        print("Please review the errors above.")
        sys.exit(1)

    print("=" * 80)


if __name__ == "__main__":
    main()
