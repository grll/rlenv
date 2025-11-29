"""Built-in DSL functions."""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional
import requests
from .types import Task


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    """Load JSONL file."""
    data = []
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"JSONL file not found: {path}")

    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def load_hf_dataset(name: str) -> List[Dict[str, Any]]:
    """Load Hugging Face dataset."""
    try:
        from datasets import load_dataset
        dataset = load_dataset(name)
        # Convert to list of dicts
        if hasattr(dataset, 'train'):
            return [dict(item) for item in dataset['train']]
        else:
            return [dict(item) for item in dataset]
    except ImportError:
        raise ImportError("datasets library not installed. Run: pip install datasets")


def http_post(url: str, data: Dict[str, Any], timeout: int = 30) -> requests.Response:
    """Make HTTP POST request."""
    return requests.post(url, json=data, timeout=timeout)


def http_get(url: str, timeout: int = 30) -> requests.Response:
    """Make HTTP GET request."""
    return requests.get(url, timeout=timeout)


def extract_code(text: str, lang: Optional[str] = None) -> Optional[str]:
    """Extract code block from markdown text."""
    if lang:
        # Match specific language
        pattern = rf"```{re.escape(lang)}\s*\n(.*?)```"
    else:
        # Match any code block
        pattern = r"```(?:\w+)?\s*\n(.*?)```"

    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return None


def json_parse(text: str) -> Any:
    """Parse JSON string."""
    return json.loads(text)


def regex_match(text: str, pattern: str) -> Optional[re.Match]:
    """Match regex pattern."""
    return re.match(pattern, text)


def regex_search(text: str, pattern: str) -> Optional[re.Match]:
    """Search for regex pattern."""
    return re.search(pattern, text)


def contains(text: str, substring: str) -> bool:
    """Check if text contains substring."""
    return substring in text


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    """Extract JSON object from text."""
    # Try to find JSON block
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    return None


def eval_assertion(condition: str, state: Any) -> bool:
    """Safely evaluate assertion condition."""
    # This is a simplified version - in production, use a proper safe evaluator
    # For now, support basic comparisons
    try:
        # Create a safe namespace
        namespace = {
            'state': state,
            'len': len,
            'str': str,
            'int': int,
            'float': float,
            'bool': bool,
        }
        return bool(eval(condition, {"__builtins__": {}}, namespace))
    except Exception:
        return False


# DSL built-in functions registry
DSL_BUILTINS = {
    # Data loading
    "jsonl": load_jsonl,
    "hf": load_hf_dataset,

    # HTTP
    "http_post": http_post,
    "http_get": http_get,

    # Text processing
    "extract_code": extract_code,
    "extract_json": extract_json,
    "json_parse": json_parse,
    "regex_match": regex_match,
    "regex_search": regex_search,
    "contains": contains,

    # Utilities
    "eval_assertion": eval_assertion,
    "len": len,
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
}


def get_builtin(name: str) -> Any:
    """Get a built-in function by name."""
    if name not in DSL_BUILTINS:
        raise NameError(f"Unknown built-in function: {name}")
    return DSL_BUILTINS[name]
