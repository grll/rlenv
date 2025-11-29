"""Built-in middleware plugins for intercepting and modifying behavior."""

import logging
import time
from typing import Optional, Any
from ..plugin import MiddlewarePlugin, PluginRegistry
from ..types import Task, RuntimeContext, Observation, StepResult

logger = logging.getLogger(__name__)


@PluginRegistry.register("logging")
class LoggingMiddleware(MiddlewarePlugin):
    """Middleware for logging environment interactions.

    Example:
        env.use(LoggingMiddleware(level=logging.INFO))
    """

    def __init__(
        self,
        logger_instance: Optional[logging.Logger] = None,
        level: int = logging.INFO,
        log_actions: bool = True,
        log_observations: bool = True,
        max_length: int = 100
    ):
        """Initialize logging middleware.

        Args:
            logger_instance: Logger instance to use
            level: Logging level
            log_actions: Whether to log actions
            log_observations: Whether to log observations
            max_length: Maximum length of logged strings
        """
        self.logger = logger_instance or logging.getLogger(__name__)
        self.level = level
        self.log_actions = log_actions
        self.log_observations = log_observations
        self.max_length = max_length

    def setup(self, env) -> None:
        """Setup middleware."""
        self.logger.log(self.level, f"Configured logging middleware for env: {env.name}")

    def before_reset(self, task: Task, runtime: RuntimeContext) -> None:
        """Log before reset."""
        self.logger.log(self.level, f"Resetting environment for task: {task.id}")

    def after_reset(self, task: Task, runtime: RuntimeContext, obs: Observation) -> Observation:
        """Log after reset."""
        if self.log_observations:
            obs_text = obs.text[:self.max_length]
            self.logger.log(self.level, f"Initial observation: {obs_text}...")
        return obs

    def before_step(self, action: str, runtime: RuntimeContext) -> str:
        """Log before step."""
        if self.log_actions:
            action_text = action[:self.max_length]
            self.logger.log(self.level, f"Action: {action_text}...")
        return action

    def after_step(self, action: str, runtime: RuntimeContext, result: StepResult) -> StepResult:
        """Log after step."""
        if self.log_observations:
            self.logger.log(
                self.level,
                f"Result: done={result.done}, reward={result.reward:.2f}"
            )
        return result


@PluginRegistry.register("retry")
class RetryMiddleware(MiddlewarePlugin):
    """Middleware for retrying failed steps.

    Example:
        env.use(RetryMiddleware(max_retries=3))
    """

    def __init__(
        self,
        max_retries: int = 3,
        retry_on_error: bool = True,
        retry_on_zero_reward: bool = False,
        backoff_factor: float = 1.0
    ):
        """Initialize retry middleware.

        Args:
            max_retries: Maximum number of retries
            retry_on_error: Whether to retry on errors
            retry_on_zero_reward: Whether to retry on zero reward
            backoff_factor: Exponential backoff factor
        """
        self.max_retries = max_retries
        self.retry_on_error = retry_on_error
        self.retry_on_zero_reward = retry_on_zero_reward
        self.backoff_factor = backoff_factor
        self._retry_count: dict[str, int] = {}

    def setup(self, env) -> None:
        """Setup middleware."""
        logger.info(f"Configured retry middleware (max_retries={self.max_retries})")

    def before_reset(self, task: Task, runtime: RuntimeContext) -> None:
        """Reset retry counter."""
        self._retry_count.clear()

    def after_step(self, action: str, runtime: RuntimeContext, result: StepResult) -> StepResult:
        """Retry failed steps."""
        action_key = action[:50]  # Use truncated action as key

        # Check if retry needed
        should_retry = False
        if self.retry_on_error and result.observation.error:
            should_retry = True
        if self.retry_on_zero_reward and result.reward == 0.0 and not result.done:
            should_retry = True

        if should_retry:
            retry_count = self._retry_count.get(action_key, 0)

            if retry_count < self.max_retries:
                logger.warning(f"Retrying action (attempt {retry_count + 1}/{self.max_retries})")
                self._retry_count[action_key] = retry_count + 1

                # Backoff
                if self.backoff_factor > 0:
                    sleep_time = self.backoff_factor * (2 ** retry_count)
                    time.sleep(sleep_time)

                # Mark as not done to allow retry
                result.done = False
                result.info["retried"] = True
                result.info["retry_count"] = retry_count + 1
            else:
                logger.error(f"Max retries ({self.max_retries}) exceeded")
                result.info["max_retries_exceeded"] = True

        return result


@PluginRegistry.register("timeout")
class TimeoutMiddleware(MiddlewarePlugin):
    """Middleware for enforcing step timeouts.

    Example:
        env.use(TimeoutMiddleware(seconds=30))
    """

    def __init__(self, seconds: float = 30.0, grace_period: float = 5.0):
        """Initialize timeout middleware.

        Args:
            seconds: Timeout in seconds
            grace_period: Grace period before hard timeout
        """
        self.timeout = seconds
        self.grace_period = grace_period
        self._step_start_time: Optional[float] = None

    def setup(self, env) -> None:
        """Setup middleware."""
        logger.info(f"Configured timeout middleware (timeout={self.timeout}s)")

    def before_step(self, action: str, runtime: RuntimeContext) -> str:
        """Record step start time."""
        self._step_start_time = time.time()
        return action

    def after_step(self, action: str, runtime: RuntimeContext, result: StepResult) -> StepResult:
        """Check for timeout."""
        if self._step_start_time is None:
            return result

        elapsed = time.time() - self._step_start_time

        if elapsed > self.timeout:
            logger.warning(f"Step timed out after {elapsed:.2f}s (limit: {self.timeout}s)")
            result.done = True
            result.info["timeout"] = True
            result.info["elapsed_time"] = elapsed
            result.observation.metadata["timeout"] = True

        result.info["step_duration"] = elapsed
        return result


@PluginRegistry.register("metrics")
class MetricsMiddleware(MiddlewarePlugin):
    """Middleware for collecting metrics.

    Example:
        metrics = {}
        env.use(MetricsMiddleware(metrics_dict=metrics))
    """

    def __init__(self, metrics_dict: Optional[dict[str, Any]] = None):
        """Initialize metrics middleware.

        Args:
            metrics_dict: Dictionary to store metrics (created if None)
        """
        self.metrics = metrics_dict if metrics_dict is not None else {}
        self._step_start_time: Optional[float] = None
        self._episode_start_time: Optional[float] = None

    def setup(self, env) -> None:
        """Setup middleware."""
        logger.info("Configured metrics collection middleware")
        self.metrics.clear()
        self.metrics.update({
            "episodes": 0,
            "total_steps": 0,
            "total_reward": 0.0,
            "successful_episodes": 0,
            "failed_episodes": 0,
            "step_times": [],
            "episode_times": [],
            "errors": 0
        })

    def before_reset(self, task: Task, runtime: RuntimeContext) -> None:
        """Record episode start."""
        self._episode_start_time = time.time()
        self.metrics["episodes"] += 1

    def after_reset(self, task: Task, runtime: RuntimeContext, obs: Observation) -> Observation:
        """Process reset metrics."""
        return obs

    def before_step(self, action: str, runtime: RuntimeContext) -> str:
        """Record step start."""
        self._step_start_time = time.time()
        return action

    def after_step(self, action: str, runtime: RuntimeContext, result: StepResult) -> StepResult:
        """Collect step metrics."""
        # Step timing
        if self._step_start_time is not None:
            step_time = time.time() - self._step_start_time
            self.metrics["step_times"].append(step_time)

        # Step count and reward
        self.metrics["total_steps"] += 1
        self.metrics["total_reward"] += result.reward

        # Error tracking
        if result.observation.error:
            self.metrics["errors"] += 1

        # Episode completion
        if result.done:
            if self._episode_start_time is not None:
                episode_time = time.time() - self._episode_start_time
                self.metrics["episode_times"].append(episode_time)

            if result.reward > 0:
                self.metrics["successful_episodes"] += 1
            else:
                self.metrics["failed_episodes"] += 1

        return result

    def get_summary(self) -> dict[str, Any]:
        """Get metrics summary.

        Returns:
            Dictionary with computed metrics
        """
        summary = dict(self.metrics)

        # Compute averages
        if self.metrics["step_times"]:
            summary["avg_step_time"] = sum(self.metrics["step_times"]) / len(self.metrics["step_times"])
        else:
            summary["avg_step_time"] = 0.0

        if self.metrics["episode_times"]:
            summary["avg_episode_time"] = sum(self.metrics["episode_times"]) / len(self.metrics["episode_times"])
        else:
            summary["avg_episode_time"] = 0.0

        if self.metrics["episodes"] > 0:
            summary["success_rate"] = self.metrics["successful_episodes"] / self.metrics["episodes"]
            summary["avg_reward_per_episode"] = self.metrics["total_reward"] / self.metrics["episodes"]
        else:
            summary["success_rate"] = 0.0
            summary["avg_reward_per_episode"] = 0.0

        if self.metrics["total_steps"] > 0:
            summary["avg_steps_per_episode"] = self.metrics["total_steps"] / self.metrics["episodes"]
        else:
            summary["avg_steps_per_episode"] = 0.0

        return summary


@PluginRegistry.register("rate_limit")
class RateLimitMiddleware(MiddlewarePlugin):
    """Middleware for rate limiting steps.

    Example:
        env.use(RateLimitMiddleware(min_interval=1.0))
    """

    def __init__(self, min_interval: float = 1.0):
        """Initialize rate limit middleware.

        Args:
            min_interval: Minimum interval between steps in seconds
        """
        self.min_interval = min_interval
        self._last_step_time: Optional[float] = None

    def setup(self, env) -> None:
        """Setup middleware."""
        logger.info(f"Configured rate limiting (min_interval={self.min_interval}s)")

    def before_step(self, action: str, runtime: RuntimeContext) -> str:
        """Enforce rate limit."""
        if self._last_step_time is not None:
            elapsed = time.time() - self._last_step_time
            if elapsed < self.min_interval:
                sleep_time = self.min_interval - elapsed
                logger.debug(f"Rate limiting: sleeping for {sleep_time:.2f}s")
                time.sleep(sleep_time)

        self._last_step_time = time.time()
        return action


@PluginRegistry.register("validation")
class ValidationMiddleware(MiddlewarePlugin):
    """Middleware for validating actions.

    Example:
        def validate(action):
            return len(action) > 0

        env.use(ValidationMiddleware(validation_fn=validate))
    """

    def __init__(self, validation_fn, error_message: str = "Invalid action"):
        """Initialize validation middleware.

        Args:
            validation_fn: Function that takes action and returns bool
            error_message: Error message for invalid actions
        """
        self.validation_fn = validation_fn
        self.error_message = error_message

    def setup(self, env) -> None:
        """Setup middleware."""
        logger.info("Configured action validation middleware")

    def before_step(self, action: str, runtime: RuntimeContext) -> str:
        """Validate action."""
        try:
            if not self.validation_fn(action):
                logger.warning(f"Action validation failed: {action[:50]}...")
                raise ValueError(self.error_message)
        except Exception as e:
            logger.error(f"Validation error: {e}")
            raise

        return action
