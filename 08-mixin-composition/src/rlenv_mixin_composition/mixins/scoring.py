"""Scoring mixins for different reward computation strategies."""

from typing import Dict, Any, List, Optional
from ..types import Task, StepResult


class BinaryRewardMixin:
    """Simple binary reward: 1.0 for success, 0.0 for failure."""

    success_reward: float = 1.0
    failure_reward: float = 0.0

    def compute_reward(self, task: Task, action: str, result: dict) -> float:
        """Compute binary reward."""
        success = result.get("success", False)
        return self.success_reward if success else self.failure_reward


class SparseRewardMixin:
    """Sparse reward: only give reward at task completion."""

    completion_reward: float = 1.0
    failure_penalty: float = -0.5

    def compute_reward(self, task: Task, action: str, result: dict) -> float:
        """Compute sparse reward."""
        if not result.get("done", False):
            return 0.0

        success = result.get("success", False)
        return self.completion_reward if success else self.failure_penalty


class ShapedRewardMixin:
    """Shaped reward with intermediate progress rewards."""

    completion_reward: float = 1.0
    progress_reward_weight: float = 0.1
    error_penalty: float = -0.1
    step_penalty: float = -0.01

    def compute_reward(self, task: Task, action: str, result: dict) -> float:
        """Compute shaped reward."""
        reward = self.step_penalty  # Small penalty per step

        # Error penalty
        if result.get("error") or result.get("stderr"):
            reward += self.error_penalty

        # Progress reward
        progress = result.get("progress", 0.0)
        if progress > 0:
            reward += progress * self.progress_reward_weight

        # Completion reward
        if result.get("done", False):
            if result.get("success", False):
                reward += self.completion_reward
            else:
                reward += self.error_penalty * 2

        return reward


class TestBasedRewardMixin:
    """Reward based on test case results."""

    test_pass_reward: float = 0.2  # Per test
    all_tests_bonus: float = 0.5
    test_fail_penalty: float = -0.05

    def compute_reward(self, task: Task, action: str, result: dict) -> float:
        """Compute reward based on test results."""
        tests_passed = result.get("tests_passed", 0)
        tests_failed = result.get("tests_failed", 0)
        total_tests = result.get("total_tests", 0)

        if total_tests == 0:
            return 0.0

        reward = tests_passed * self.test_pass_reward
        reward += tests_failed * self.test_fail_penalty

        # Bonus for passing all tests
        if tests_passed == total_tests and total_tests > 0:
            reward += self.all_tests_bonus

        return reward


class MultiObjectiveRewardMixin:
    """Combine multiple reward signals."""

    weights: Dict[str, float] = {
        "correctness": 0.6,
        "efficiency": 0.2,
        "style": 0.1,
        "safety": 0.1,
    }

    def compute_reward(self, task: Task, action: str, result: dict) -> float:
        """Compute multi-objective reward."""
        total_reward = 0.0

        for objective, weight in self.weights.items():
            score = result.get(f"{objective}_score", 0.0)
            total_reward += score * weight

        return total_reward


class DenseRewardMixin:
    """Dense reward with detailed feedback signals."""

    base_action_reward: float = 0.01
    syntax_error_penalty: float = -0.2
    runtime_error_penalty: float = -0.15
    partial_success_reward: float = 0.3
    full_success_reward: float = 1.0
    efficiency_bonus_weight: float = 0.1

    def compute_reward(self, task: Task, action: str, result: dict) -> float:
        """Compute dense reward with many signals."""
        reward = self.base_action_reward

        # Syntax errors
        if result.get("syntax_error"):
            reward += self.syntax_error_penalty

        # Runtime errors
        if result.get("runtime_error"):
            reward += self.runtime_error_penalty

        # Partial success
        completion_ratio = result.get("completion_ratio", 0.0)
        if completion_ratio > 0:
            reward += completion_ratio * self.partial_success_reward

        # Full success
        if result.get("success", False):
            reward += self.full_success_reward

            # Efficiency bonus
            efficiency = result.get("efficiency", 0.0)
            reward += efficiency * self.efficiency_bonus_weight

        return reward


class LevenshteinRewardMixin:
    """Reward based on string similarity to expected output."""

    max_reward: float = 1.0
    min_reward: float = 0.0

    def compute_reward(self, task: Task, action: str, result: dict) -> float:
        """Compute reward based on Levenshtein distance."""
        if not task.expected_output:
            return self.min_reward

        actual_output = result.get("output", "")
        expected_output = task.expected_output

        # Compute Levenshtein distance
        distance = self._levenshtein_distance(actual_output, expected_output)
        max_len = max(len(actual_output), len(expected_output))

        if max_len == 0:
            return self.max_reward

        # Normalize to 0-1, then scale
        similarity = 1.0 - (distance / max_len)
        return self.min_reward + (similarity * (self.max_reward - self.min_reward))

    def _levenshtein_distance(self, s1: str, s2: str) -> int:
        """Compute Levenshtein distance between two strings."""
        if len(s1) < len(s2):
            return self._levenshtein_distance(s2, s1)

        if len(s2) == 0:
            return len(s1)

        previous_row = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row

        return previous_row[-1]


class TimeBasedRewardMixin:
    """Reward with time/efficiency considerations."""

    base_reward: float = 1.0
    time_penalty_weight: float = 0.001
    timeout_penalty: float = -1.0
    fast_completion_bonus: float = 0.5
    fast_threshold: float = 5.0  # seconds

    def compute_reward(self, task: Task, action: str, result: dict) -> float:
        """Compute reward with time penalties."""
        if result.get("timeout", False):
            return self.timeout_penalty

        execution_time = result.get("execution_time", 0.0)
        reward = self.base_reward

        # Time penalty (linear)
        reward -= execution_time * self.time_penalty_weight

        # Fast completion bonus
        if result.get("success", False) and execution_time < self.fast_threshold:
            reward += self.fast_completion_bonus

        return reward


class HumanFeedbackRewardMixin:
    """Reward based on human feedback signals."""

    positive_feedback_reward: float = 1.0
    negative_feedback_penalty: float = -0.5
    neutral_reward: float = 0.0
    feedback_field: str = "human_feedback"

    def compute_reward(self, task: Task, action: str, result: dict) -> float:
        """Compute reward from human feedback."""
        feedback = result.get(self.feedback_field)

        if feedback is None:
            return self.neutral_reward

        if isinstance(feedback, bool):
            return self.positive_feedback_reward if feedback else self.negative_feedback_penalty

        if isinstance(feedback, (int, float)):
            # Assume feedback is in range [0, 1] or [-1, 1]
            if -1 <= feedback <= 1:
                return feedback * self.positive_feedback_reward
            else:
                # Normalize from 0-10 or 0-100 scale
                return (feedback / max(abs(feedback), 1)) * self.positive_feedback_reward

        return self.neutral_reward


class CustomRewardMixin:
    """
    Mixin for custom reward computation.

    Override compute_custom_reward() in your environment class.
    """

    def compute_reward(self, task: Task, action: str, result: dict) -> float:
        """Compute custom reward."""
        return self.compute_custom_reward(task, action, result)

    def compute_custom_reward(self, task: Task, action: str, result: dict) -> float:
        """
        Custom reward computation.

        Override this method in your environment class.
        """
        raise NotImplementedError("Must implement compute_custom_reward()")


class CompositeRewardMixin:
    """
    Combine multiple reward functions.

    Set reward_components to a list of (weight, callable) tuples.
    """

    reward_components: List[tuple] = []  # [(weight, reward_func), ...]

    def compute_reward(self, task: Task, action: str, result: dict) -> float:
        """Compute composite reward."""
        if not self.reward_components:
            return 0.0

        total_reward = 0.0
        total_weight = sum(w for w, _ in self.reward_components)

        for weight, reward_func in self.reward_components:
            component_reward = reward_func(task, action, result)
            total_reward += (weight / total_weight) * component_reward

        return total_reward
