"""Function combinators for composition and transformation.

Pure functional utilities for composing and transforming functions.
"""

import time
import signal
from functools import wraps, reduce
from typing import Callable, TypeVar, Any


T = TypeVar('T')
R = TypeVar('R')


def with_retry(fn: Callable[..., T], max_retries: int = 3, delay: float = 0.0) -> Callable[..., T]:
    """Wrap a function with retry logic.

    Args:
        fn: Function to wrap
        max_retries: Maximum number of retry attempts
        delay: Delay in seconds between retries

    Returns:
        Wrapped function that retries on failure

    Example:
        >>> flaky_fn = with_retry(might_fail, max_retries=5)
        >>> result = flaky_fn(arg1, arg2)
    """
    @wraps(fn)
    def wrapped(*args, **kwargs):
        last_exception = None
        for attempt in range(max_retries):
            try:
                return fn(*args, **kwargs)
            except Exception as e:
                last_exception = e
                if attempt < max_retries - 1:
                    if delay > 0:
                        time.sleep(delay)
                    continue
                raise last_exception
        raise last_exception

    return wrapped


def with_timeout(fn: Callable[..., T], seconds: int = 30) -> Callable[..., T]:
    """Wrap a function with timeout.

    Args:
        fn: Function to wrap
        seconds: Timeout in seconds

    Returns:
        Wrapped function that raises TimeoutError if exceeded

    Example:
        >>> fast_fn = with_timeout(slow_function, seconds=5)
        >>> result = fast_fn(args)
    """
    @wraps(fn)
    def wrapped(*args, **kwargs):
        def timeout_handler(signum, frame):
            raise TimeoutError(f"Function {fn.__name__} timed out after {seconds} seconds")

        # Set the signal handler
        old_handler = signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(seconds)

        try:
            result = fn(*args, **kwargs)
        finally:
            # Restore the old handler and cancel the alarm
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)

        return result

    return wrapped


def with_logging(fn: Callable[..., T], logger: Callable[[str], None] = print) -> Callable[..., T]:
    """Wrap a function with logging.

    Args:
        fn: Function to wrap
        logger: Logging function (default: print)

    Returns:
        Wrapped function that logs calls

    Example:
        >>> logged_fn = with_logging(my_function)
        >>> result = logged_fn(args)  # Prints call and result
    """
    @wraps(fn)
    def wrapped(*args, **kwargs):
        logger(f"Calling {fn.__name__} with args={args}, kwargs={kwargs}")
        try:
            result = fn(*args, **kwargs)
            logger(f"{fn.__name__} returned {result}")
            return result
        except Exception as e:
            logger(f"{fn.__name__} raised {type(e).__name__}: {e}")
            raise

    return wrapped


def with_cache(fn: Callable[..., T]) -> Callable[..., T]:
    """Wrap a function with simple memoization cache.

    Args:
        fn: Function to wrap (must have hashable arguments)

    Returns:
        Wrapped function that caches results

    Example:
        >>> cached_fn = with_cache(expensive_function)
        >>> result1 = cached_fn(42)  # Computed
        >>> result2 = cached_fn(42)  # Cached
    """
    cache = {}

    @wraps(fn)
    def wrapped(*args, **kwargs):
        # Create cache key from args and kwargs
        key = (args, tuple(sorted(kwargs.items())))
        if key not in cache:
            cache[key] = fn(*args, **kwargs)
        return cache[key]

    # Attach cache for inspection/clearing
    wrapped.cache = cache
    return wrapped


def compose(*fns: Callable) -> Callable:
    """Compose multiple functions right to left.

    compose(f, g, h)(x) = f(g(h(x)))

    Args:
        *fns: Functions to compose

    Returns:
        Composed function

    Example:
        >>> add_one = lambda x: x + 1
        >>> double = lambda x: x * 2
        >>> f = compose(add_one, double)  # add_one(double(x))
        >>> f(5)  # (5 * 2) + 1 = 11
        11
    """
    def composed(arg):
        return reduce(lambda acc, fn: fn(acc), reversed(fns), arg)
    return composed


def pipe(value: T, *fns: Callable) -> Any:
    """Pipe a value through multiple functions left to right.

    pipe(x, f, g, h) = h(g(f(x)))

    Args:
        value: Initial value
        *fns: Functions to apply in sequence

    Returns:
        Final result after all transformations

    Example:
        >>> result = pipe(5, lambda x: x * 2, lambda x: x + 1)
        >>> result  # (5 * 2) + 1 = 11
        11
    """
    return reduce(lambda acc, fn: fn(acc), fns, value)


def partial(fn: Callable, *fixed_args, **fixed_kwargs) -> Callable:
    """Partial application of a function.

    Args:
        fn: Function to partially apply
        *fixed_args: Fixed positional arguments
        **fixed_kwargs: Fixed keyword arguments

    Returns:
        New function with fixed arguments

    Example:
        >>> def greet(greeting, name):
        ...     return f"{greeting}, {name}!"
        >>> hello = partial(greet, "Hello")
        >>> hello("World")
        'Hello, World!'
    """
    @wraps(fn)
    def wrapped(*args, **kwargs):
        return fn(*fixed_args, *args, **fixed_kwargs, **kwargs)
    return wrapped


def curry(fn: Callable) -> Callable:
    """Curry a function to enable partial application.

    Args:
        fn: Function to curry

    Returns:
        Curried function

    Example:
        >>> @curry
        ... def add(a, b, c):
        ...     return a + b + c
        >>> add(1)(2)(3)
        6
        >>> add_one = add(1)
        >>> add_one(2)(3)
        6
    """
    @wraps(fn)
    def curried(*args, **kwargs):
        import inspect
        sig = inspect.signature(fn)
        bound = sig.bind_partial(*args, **kwargs)

        # Check if we have all required parameters
        try:
            sig.bind(*args, **kwargs)
            # All parameters provided, call the function
            return fn(*args, **kwargs)
        except TypeError:
            # Missing parameters, return a new partial function
            return curry(partial(fn, *args, **kwargs))

    return curried


def throttle(fn: Callable[..., T], interval: float) -> Callable[..., T | None]:
    """Throttle a function to execute at most once per interval.

    Args:
        fn: Function to throttle
        interval: Minimum time between calls in seconds

    Returns:
        Throttled function

    Example:
        >>> throttled_fn = throttle(log_message, interval=1.0)
        >>> throttled_fn("msg1")  # Executes
        >>> throttled_fn("msg2")  # Skipped if < 1 second
    """
    last_call = [0.0]

    @wraps(fn)
    def wrapped(*args, **kwargs):
        now = time.time()
        if now - last_call[0] >= interval:
            last_call[0] = now
            return fn(*args, **kwargs)
        return None

    return wrapped


def debounce(fn: Callable[..., T], delay: float) -> Callable[..., None]:
    """Debounce a function to execute only after delay of inactivity.

    Args:
        fn: Function to debounce
        delay: Delay in seconds

    Returns:
        Debounced function

    Example:
        >>> debounced_fn = debounce(save_to_db, delay=0.5)
        >>> debounced_fn(data)  # Waits 0.5s before executing
    """
    import threading

    timer = [None]

    @wraps(fn)
    def wrapped(*args, **kwargs):
        def call_fn():
            fn(*args, **kwargs)

        # Cancel existing timer
        if timer[0]:
            timer[0].cancel()

        # Set new timer
        timer[0] = threading.Timer(delay, call_fn)
        timer[0].start()

    return wrapped


def identity(x: T) -> T:
    """Identity function - returns input unchanged.

    Args:
        x: Input value

    Returns:
        Same value

    Example:
        >>> identity(5)
        5
    """
    return x


def const(value: T) -> Callable[..., T]:
    """Create a function that always returns the same value.

    Args:
        value: Value to return

    Returns:
        Function that always returns value

    Example:
        >>> always_five = const(5)
        >>> always_five()
        5
        >>> always_five(1, 2, 3)
        5
    """
    def constant(*args, **kwargs):
        return value
    return constant


def flip(fn: Callable) -> Callable:
    """Flip the order of the first two arguments.

    Args:
        fn: Function to flip

    Returns:
        Function with flipped arguments

    Example:
        >>> def divide(a, b):
        ...     return a / b
        >>> flipped_divide = flip(divide)
        >>> divide(10, 2)
        5.0
        >>> flipped_divide(2, 10)
        5.0
    """
    @wraps(fn)
    def flipped(a, b, *args, **kwargs):
        return fn(b, a, *args, **kwargs)
    return flipped


def tap(fn: Callable[[T], Any]) -> Callable[[T], T]:
    """Create a function that calls fn for side effects but returns input.

    Useful for debugging in pipes.

    Args:
        fn: Function to call for side effects

    Returns:
        Function that returns its input unchanged

    Example:
        >>> result = pipe(
        ...     5,
        ...     lambda x: x * 2,
        ...     tap(lambda x: print(f"Debug: {x}")),
        ...     lambda x: x + 1
        ... )
        Debug: 10
        >>> result
        11
    """
    def tapped(value: T) -> T:
        fn(value)
        return value
    return tapped
