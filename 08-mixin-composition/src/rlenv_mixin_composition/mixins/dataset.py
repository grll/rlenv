"""Dataset mixins for loading tasks from various sources."""

import json
from pathlib import Path
from typing import Iterator, Callable, Optional, Any, Dict
from ..types import Task


class JSONLDatasetMixin:
    """Mixin for loading tasks from JSONL files."""

    dataset_path: str = "tasks.jsonl"
    task_id_field: str = "id"
    prompt_field: str = "prompt"
    metadata_fields: list = []  # Additional fields to include in metadata

    def get_dataset(self) -> Iterator[Task]:
        """Load tasks from JSONL file."""
        path = Path(self.dataset_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {self.dataset_path}")

        with open(path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue

                try:
                    data = json.loads(line)
                except json.JSONDecodeError as e:
                    print(f"Warning: Skipping invalid JSON on line {line_num}: {e}")
                    continue

                # Extract task fields
                task_id = data.get(self.task_id_field, f"task_{line_num}")
                prompt = data.get(self.prompt_field)

                if not prompt:
                    print(f"Warning: Skipping task without prompt on line {line_num}")
                    continue

                # Build metadata
                metadata = data.get("metadata", {})
                for field in self.metadata_fields:
                    if field in data:
                        metadata[field] = data[field]

                yield Task(
                    id=task_id,
                    prompt=prompt,
                    metadata=metadata,
                    expected_output=data.get("expected_output"),
                    reference_solution=data.get("reference_solution"),
                    test_cases=data.get("test_cases", []),
                )


class HuggingFaceDatasetMixin:
    """Mixin for loading tasks from HuggingFace datasets."""

    hf_dataset: str = None
    hf_split: str = "train"
    hf_config: Optional[str] = None
    prompt_field: str = "prompt"
    id_field: Optional[str] = None

    def get_dataset(self) -> Iterator[Task]:
        """Load tasks from HuggingFace dataset."""
        if not self.hf_dataset:
            raise ValueError("hf_dataset must be set when using HuggingFaceDatasetMixin")

        try:
            from datasets import load_dataset
        except ImportError:
            raise ImportError("datasets package required. Install with: pip install datasets")

        # Load dataset
        ds = load_dataset(
            self.hf_dataset,
            name=self.hf_config,
            split=self.hf_split,
        )

        for i, item in enumerate(ds):
            task_id = item.get(self.id_field, str(i)) if self.id_field else str(i)
            prompt = item.get(self.prompt_field)

            if not prompt:
                print(f"Warning: Skipping item {i} without prompt")
                continue

            # Use entire item as metadata
            metadata = dict(item)
            metadata.pop(self.prompt_field, None)
            if self.id_field:
                metadata.pop(self.id_field, None)

            yield Task(
                id=task_id,
                prompt=prompt,
                metadata=metadata,
                expected_output=item.get("expected_output"),
                reference_solution=item.get("reference_solution"),
                test_cases=item.get("test_cases", []),
            )


class GeneratedDatasetMixin:
    """
    Mixin for generating synthetic tasks.

    Override generate_task() to create custom task generation logic.
    """

    num_tasks: int = 100
    task_seed: Optional[int] = None

    def get_dataset(self) -> Iterator[Task]:
        """Generate synthetic tasks."""
        import random

        if self.task_seed is not None:
            random.seed(self.task_seed)

        for i in range(self.num_tasks):
            yield self.generate_task(i)

    def generate_task(self, index: int) -> Task:
        """
        Generate a single task.

        Override this method in your environment class.
        """
        raise NotImplementedError("Must implement generate_task() when using GeneratedDatasetMixin")


class CombinedDatasetMixin:
    """
    Mixin for combining multiple dataset sources.

    Set dataset_sources to a list of (weight, get_dataset_func) tuples.
    """

    dataset_sources: list = []  # List of (weight, callable) tuples
    total_tasks: int = 100
    shuffle: bool = True

    def get_dataset(self) -> Iterator[Task]:
        """Combine multiple dataset sources."""
        import random
        import itertools

        if not self.dataset_sources:
            raise ValueError("dataset_sources must be set when using CombinedDatasetMixin")

        # Collect tasks from all sources
        all_tasks = []
        for weight, get_dataset_func in self.dataset_sources:
            source_tasks = list(itertools.islice(get_dataset_func(), self.total_tasks))
            # Replicate based on weight
            all_tasks.extend(source_tasks * int(weight))

        # Shuffle if requested
        if self.shuffle:
            random.shuffle(all_tasks)

        # Yield up to total_tasks
        for task in itertools.islice(all_tasks, self.total_tasks):
            yield task


class FilteredDatasetMixin:
    """
    Mixin for filtering tasks from another dataset source.

    Set base_dataset_func to return an iterator of tasks.
    Override filter_task() to implement filtering logic.
    """

    base_dataset_func: Optional[Callable[[], Iterator[Task]]] = None
    max_tasks: Optional[int] = None

    def get_dataset(self) -> Iterator[Task]:
        """Filter tasks from base dataset."""
        if not self.base_dataset_func:
            raise ValueError("base_dataset_func must be set when using FilteredDatasetMixin")

        count = 0
        for task in self.base_dataset_func():
            if self.filter_task(task):
                yield task
                count += 1
                if self.max_tasks and count >= self.max_tasks:
                    break

    def filter_task(self, task: Task) -> bool:
        """
        Return True to include task, False to filter it out.

        Override this method in your environment class.
        """
        return True


class CSVDatasetMixin:
    """Mixin for loading tasks from CSV files."""

    csv_path: str = "tasks.csv"
    prompt_column: str = "prompt"
    id_column: str = "id"
    delimiter: str = ","

    def get_dataset(self) -> Iterator[Task]:
        """Load tasks from CSV file."""
        import csv

        path = Path(self.csv_path)
        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {self.csv_path}")

        with open(path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f, delimiter=self.delimiter)

            for i, row in enumerate(reader):
                task_id = row.get(self.id_column, f"task_{i}")
                prompt = row.get(self.prompt_column)

                if not prompt:
                    print(f"Warning: Skipping row {i} without prompt")
                    continue

                # All other columns go into metadata
                metadata = {k: v for k, v in row.items()
                           if k not in [self.id_column, self.prompt_column]}

                yield Task(
                    id=task_id,
                    prompt=prompt,
                    metadata=metadata,
                )


class DirectoryDatasetMixin:
    """
    Mixin for loading tasks from a directory of files.

    Each file becomes a task, with the file content as the prompt.
    """

    dataset_directory: str = "tasks"
    file_pattern: str = "*.txt"
    recursive: bool = False

    def get_dataset(self) -> Iterator[Task]:
        """Load tasks from directory."""
        from pathlib import Path

        dir_path = Path(self.dataset_directory)
        if not dir_path.exists():
            raise FileNotFoundError(f"Directory not found: {self.dataset_directory}")

        # Find all matching files
        if self.recursive:
            files = dir_path.rglob(self.file_pattern)
        else:
            files = dir_path.glob(self.file_pattern)

        for file_path in sorted(files):
            if file_path.is_file():
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()

                yield Task(
                    id=file_path.stem,
                    prompt=content,
                    metadata={
                        "filename": file_path.name,
                        "filepath": str(file_path),
                    }
                )
