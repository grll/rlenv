"""Built-in dataset plugins for loading tasks."""

import json
import logging
from pathlib import Path
from typing import Iterator, Optional, Any
from ..plugin import DatasetPlugin, PluginRegistry
from ..types import Task

logger = logging.getLogger(__name__)


@PluginRegistry.register("jsonl_dataset")
class JSONLDatasetPlugin(DatasetPlugin):
    """Plugin for loading tasks from JSONL files.

    Expected format: Each line is a JSON object with fields:
        - id: Task ID
        - prompt: Task prompt/description
        - metadata: Optional metadata dict
        - expected_output: Optional expected output
        - timeout: Optional timeout

    Example:
        env.use(JSONLDatasetPlugin("tasks.jsonl"))
    """

    def __init__(self, file_path: str, shuffle: bool = False):
        """Initialize JSONL dataset plugin.

        Args:
            file_path: Path to JSONL file
            shuffle: Whether to shuffle tasks
        """
        self.file_path = Path(file_path)
        self.shuffle = shuffle
        self._tasks: Optional[list[Task]] = None
        self._task_count: int = 0

    def setup(self, env) -> None:
        """Setup plugin and load tasks."""
        logger.info(f"Loading tasks from: {self.file_path}")
        self._load_tasks()
        logger.info(f"Loaded {self._task_count} tasks")

    def _load_tasks(self) -> None:
        """Load tasks from JSONL file."""
        tasks = []

        if not self.file_path.exists():
            logger.error(f"Dataset file not found: {self.file_path}")
            self._tasks = []
            self._task_count = 0
            return

        try:
            with open(self.file_path, 'r') as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue

                    try:
                        data = json.loads(line)
                        task = Task(
                            id=data.get("id", f"task_{line_num}"),
                            prompt=data["prompt"],
                            metadata=data.get("metadata", {}),
                            expected_output=data.get("expected_output"),
                            timeout=data.get("timeout")
                        )
                        tasks.append(task)
                    except (json.JSONDecodeError, KeyError) as e:
                        logger.warning(f"Skipping invalid line {line_num}: {e}")
                        continue

            if self.shuffle:
                import random
                random.shuffle(tasks)

            self._tasks = tasks
            self._task_count = len(tasks)

        except Exception as e:
            logger.error(f"Error loading dataset: {e}")
            self._tasks = []
            self._task_count = 0

    def get_dataset(self) -> Iterator[Task]:
        """Get iterator over tasks.

        Yields:
            Task objects
        """
        if self._tasks is None:
            self._load_tasks()

        for task in self._tasks:
            yield task

    def get_task_count(self) -> int:
        """Get total number of tasks.

        Returns:
            Number of tasks
        """
        if self._tasks is None:
            self._load_tasks()
        return self._task_count


@PluginRegistry.register("in_memory_dataset")
class InMemoryDatasetPlugin(DatasetPlugin):
    """Plugin for in-memory task datasets.

    Example:
        tasks = [
            Task(id="1", prompt="Write hello world"),
            Task(id="2", prompt="Sort a list"),
        ]
        env.use(InMemoryDatasetPlugin(tasks))
    """

    def __init__(self, tasks: list[Task]):
        """Initialize in-memory dataset plugin.

        Args:
            tasks: List of Task objects
        """
        self._tasks = tasks
        self._task_count = len(tasks)

    def setup(self, env) -> None:
        """Setup plugin."""
        logger.info(f"Configured in-memory dataset with {self._task_count} tasks")

    def get_dataset(self) -> Iterator[Task]:
        """Get iterator over tasks.

        Yields:
            Task objects
        """
        for task in self._tasks:
            yield task

    def get_task_count(self) -> int:
        """Get total number of tasks.

        Returns:
            Number of tasks
        """
        return self._task_count


@PluginRegistry.register("file_dataset")
class FileDatasetPlugin(DatasetPlugin):
    """Plugin for loading tasks from individual files.

    Each file represents one task. File name is used as task ID.

    Example:
        env.use(FileDatasetPlugin("tasks/", pattern="*.txt"))
    """

    def __init__(
        self,
        directory: str,
        pattern: str = "*.txt",
        metadata_fn=None
    ):
        """Initialize file dataset plugin.

        Args:
            directory: Directory containing task files
            pattern: Glob pattern for task files
            metadata_fn: Optional function to extract metadata from filename
        """
        self.directory = Path(directory)
        self.pattern = pattern
        self.metadata_fn = metadata_fn
        self._files: Optional[list[Path]] = None
        self._task_count: int = 0

    def setup(self, env) -> None:
        """Setup plugin and scan directory."""
        logger.info(f"Scanning directory: {self.directory}")
        self._scan_directory()
        logger.info(f"Found {self._task_count} task files")

    def _scan_directory(self) -> None:
        """Scan directory for task files."""
        if not self.directory.exists():
            logger.error(f"Directory not found: {self.directory}")
            self._files = []
            self._task_count = 0
            return

        try:
            self._files = sorted(self.directory.glob(self.pattern))
            self._task_count = len(self._files)
        except Exception as e:
            logger.error(f"Error scanning directory: {e}")
            self._files = []
            self._task_count = 0

    def get_dataset(self) -> Iterator[Task]:
        """Get iterator over tasks.

        Yields:
            Task objects
        """
        if self._files is None:
            self._scan_directory()

        for file_path in self._files:
            try:
                with open(file_path, 'r') as f:
                    content = f.read()

                # Extract metadata if function provided
                metadata = {}
                if self.metadata_fn:
                    metadata = self.metadata_fn(file_path.name)

                task = Task(
                    id=file_path.stem,
                    prompt=content,
                    metadata=metadata
                )
                yield task

            except Exception as e:
                logger.warning(f"Error loading task from {file_path}: {e}")
                continue

    def get_task_count(self) -> int:
        """Get total number of tasks.

        Returns:
            Number of tasks
        """
        if self._files is None:
            self._scan_directory()
        return self._task_count


@PluginRegistry.register("dict_dataset")
class DictDatasetPlugin(DatasetPlugin):
    """Plugin for creating tasks from dictionaries.

    Example:
        task_dicts = [
            {"id": "1", "prompt": "Hello world", "metadata": {"lang": "python"}},
            {"id": "2", "prompt": "Sort list", "metadata": {"lang": "python"}},
        ]
        env.use(DictDatasetPlugin(task_dicts))
    """

    def __init__(self, task_dicts: list[dict[str, Any]]):
        """Initialize dict dataset plugin.

        Args:
            task_dicts: List of task dictionaries
        """
        self._task_dicts = task_dicts
        self._task_count = len(task_dicts)

    def setup(self, env) -> None:
        """Setup plugin."""
        logger.info(f"Configured dict dataset with {self._task_count} tasks")

    def get_dataset(self) -> Iterator[Task]:
        """Get iterator over tasks.

        Yields:
            Task objects
        """
        for task_dict in self._task_dicts:
            try:
                task = Task(
                    id=task_dict.get("id", "unknown"),
                    prompt=task_dict["prompt"],
                    metadata=task_dict.get("metadata", {}),
                    expected_output=task_dict.get("expected_output"),
                    timeout=task_dict.get("timeout")
                )
                yield task
            except KeyError as e:
                logger.warning(f"Skipping invalid task dict (missing field): {e}")
                continue

    def get_task_count(self) -> int:
        """Get total number of tasks.

        Returns:
            Number of tasks
        """
        return self._task_count
