"""Runtime validation of protocol compliance.

This module provides utilities to validate that objects properly implement
the required protocols at runtime, with detailed error messages.
"""

import inspect
from typing import Any, get_type_hints
from .protocols import (
    RuntimeProvider,
    DatasetProvider,
    Resettable,
    Steppable,
    Scorable,
    Cleanable,
    Environment,
    FullEnvironment,
)


class ProtocolValidationError(Exception):
    """Raised when an object doesn't properly implement a protocol."""
    pass


def validate_runtime_provider(obj: Any) -> None:
    """Validate that an object implements the RuntimeProvider protocol.

    Args:
        obj: Object to validate

    Raises:
        ProtocolValidationError: If object doesn't implement the protocol
    """
    if not isinstance(obj, RuntimeProvider):
        raise ProtocolValidationError(
            f"{obj.__class__.__name__} does not implement RuntimeProvider protocol"
        )

    if not hasattr(obj, "get_runtime"):
        raise ProtocolValidationError(
            f"{obj.__class__.__name__} missing required method: get_runtime"
        )

    if not callable(getattr(obj, "get_runtime")):
        raise ProtocolValidationError(
            f"{obj.__class__.__name__}.get_runtime is not callable"
        )


def validate_dataset_provider(obj: Any) -> None:
    """Validate that an object implements the DatasetProvider protocol.

    Args:
        obj: Object to validate

    Raises:
        ProtocolValidationError: If object doesn't implement the protocol
    """
    if not isinstance(obj, DatasetProvider):
        raise ProtocolValidationError(
            f"{obj.__class__.__name__} does not implement DatasetProvider protocol"
        )

    if not hasattr(obj, "get_dataset"):
        raise ProtocolValidationError(
            f"{obj.__class__.__name__} missing required method: get_dataset"
        )

    if not callable(getattr(obj, "get_dataset")):
        raise ProtocolValidationError(
            f"{obj.__class__.__name__}.get_dataset is not callable"
        )


def validate_resettable(obj: Any) -> None:
    """Validate that an object implements the Resettable protocol.

    Args:
        obj: Object to validate

    Raises:
        ProtocolValidationError: If object doesn't implement the protocol
    """
    if not isinstance(obj, Resettable):
        raise ProtocolValidationError(
            f"{obj.__class__.__name__} does not implement Resettable protocol"
        )

    if not hasattr(obj, "reset"):
        raise ProtocolValidationError(
            f"{obj.__class__.__name__} missing required method: reset"
        )

    if not callable(getattr(obj, "reset")):
        raise ProtocolValidationError(
            f"{obj.__class__.__name__}.reset is not callable"
        )


def validate_steppable(obj: Any) -> None:
    """Validate that an object implements the Steppable protocol.

    Args:
        obj: Object to validate

    Raises:
        ProtocolValidationError: If object doesn't implement the protocol
    """
    if not isinstance(obj, Steppable):
        raise ProtocolValidationError(
            f"{obj.__class__.__name__} does not implement Steppable protocol"
        )

    if not hasattr(obj, "step"):
        raise ProtocolValidationError(
            f"{obj.__class__.__name__} missing required method: step"
        )

    if not callable(getattr(obj, "step")):
        raise ProtocolValidationError(
            f"{obj.__class__.__name__}.step is not callable"
        )


def validate_scorable(obj: Any) -> None:
    """Validate that an object implements the Scorable protocol.

    Args:
        obj: Object to validate

    Raises:
        ProtocolValidationError: If object doesn't implement the protocol
    """
    if not isinstance(obj, Scorable):
        raise ProtocolValidationError(
            f"{obj.__class__.__name__} does not implement Scorable protocol"
        )

    if not hasattr(obj, "score"):
        raise ProtocolValidationError(
            f"{obj.__class__.__name__} missing required method: score"
        )

    if not callable(getattr(obj, "score")):
        raise ProtocolValidationError(
            f"{obj.__class__.__name__}.score is not callable"
        )


def validate_cleanable(obj: Any) -> None:
    """Validate that an object implements the Cleanable protocol.

    Args:
        obj: Object to validate

    Raises:
        ProtocolValidationError: If object doesn't implement the protocol
    """
    if not isinstance(obj, Cleanable):
        raise ProtocolValidationError(
            f"{obj.__class__.__name__} does not implement Cleanable protocol"
        )

    if not hasattr(obj, "cleanup"):
        raise ProtocolValidationError(
            f"{obj.__class__.__name__} missing required method: cleanup"
        )

    if not callable(getattr(obj, "cleanup")):
        raise ProtocolValidationError(
            f"{obj.__class__.__name__}.cleanup is not callable"
        )


def validate_environment(obj: Any) -> None:
    """Validate that an object implements the Environment protocol.

    Args:
        obj: Object to validate

    Raises:
        ProtocolValidationError: If object doesn't implement the protocol
    """
    errors = []

    # Check attributes
    if not hasattr(obj, "name"):
        errors.append("Missing required attribute: name")
    elif not isinstance(getattr(obj, "name"), str):
        errors.append("Attribute 'name' must be a string")

    if not hasattr(obj, "max_turns"):
        errors.append("Missing required attribute: max_turns")
    elif not isinstance(getattr(obj, "max_turns"), int):
        errors.append("Attribute 'max_turns' must be an integer")

    # Check protocol compliance
    try:
        validate_runtime_provider(obj)
    except ProtocolValidationError as e:
        errors.append(str(e))

    try:
        validate_dataset_provider(obj)
    except ProtocolValidationError as e:
        errors.append(str(e))

    try:
        validate_resettable(obj)
    except ProtocolValidationError as e:
        errors.append(str(e))

    try:
        validate_steppable(obj)
    except ProtocolValidationError as e:
        errors.append(str(e))

    try:
        validate_scorable(obj)
    except ProtocolValidationError as e:
        errors.append(str(e))

    if errors:
        error_msg = f"{obj.__class__.__name__} does not implement Environment protocol:\n"
        error_msg += "\n".join(f"  - {error}" for error in errors)
        raise ProtocolValidationError(error_msg)

    # Final isinstance check
    if not isinstance(obj, Environment):
        raise ProtocolValidationError(
            f"{obj.__class__.__name__} does not implement Environment protocol"
        )


def validate_full_environment(obj: Any) -> None:
    """Validate that an object implements the FullEnvironment protocol.

    Args:
        obj: Object to validate

    Raises:
        ProtocolValidationError: If object doesn't implement the protocol
    """
    # First validate as regular environment
    validate_environment(obj)

    # Then check cleanable
    try:
        validate_cleanable(obj)
    except ProtocolValidationError as e:
        raise ProtocolValidationError(
            f"{obj.__class__.__name__} does not implement FullEnvironment protocol: {e}"
        )

    # Final isinstance check
    if not isinstance(obj, FullEnvironment):
        raise ProtocolValidationError(
            f"{obj.__class__.__name__} does not implement FullEnvironment protocol"
        )


def get_protocol_info(obj: Any) -> dict[str, Any]:
    """Get information about which protocols an object implements.

    Args:
        obj: Object to inspect

    Returns:
        Dictionary with protocol compliance information
    """
    return {
        "class_name": obj.__class__.__name__,
        "implements": {
            "RuntimeProvider": isinstance(obj, RuntimeProvider),
            "DatasetProvider": isinstance(obj, DatasetProvider),
            "Resettable": isinstance(obj, Resettable),
            "Steppable": isinstance(obj, Steppable),
            "Scorable": isinstance(obj, Scorable),
            "Cleanable": isinstance(obj, Cleanable),
            "Environment": isinstance(obj, Environment),
            "FullEnvironment": isinstance(obj, FullEnvironment),
        },
        "attributes": {
            "name": hasattr(obj, "name"),
            "max_turns": hasattr(obj, "max_turns"),
        },
        "methods": {
            "get_runtime": hasattr(obj, "get_runtime") and callable(getattr(obj, "get_runtime", None)),
            "get_dataset": hasattr(obj, "get_dataset") and callable(getattr(obj, "get_dataset", None)),
            "reset": hasattr(obj, "reset") and callable(getattr(obj, "reset", None)),
            "step": hasattr(obj, "step") and callable(getattr(obj, "step", None)),
            "score": hasattr(obj, "score") and callable(getattr(obj, "score", None)),
            "cleanup": hasattr(obj, "cleanup") and callable(getattr(obj, "cleanup", None)),
        },
    }
