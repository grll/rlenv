"""Built-in scoring plugins for trajectory evaluation."""

import logging
from typing import Callable, Optional
from ..plugin import ScoringPlugin, PluginRegistry
from ..types import Trajectory

logger = logging.getLogger(__name__)


@PluginRegistry.register("final_reward_scoring")
class FinalRewardScoringPlugin(ScoringPlugin):
    """Plugin that scores based on the final step's reward.

    Example:
        env.use(FinalRewardScoringPlugin())
    """

    def __init__(self, min_score: float = 0.0, max_score: float = 1.0):
        """Initialize final reward scoring plugin.

        Args:
            min_score: Minimum score to return
            max_score: Maximum score to return
        """
        self.min_score = min_score
        self.max_score = max_score

    def setup(self, env) -> None:
        """Setup plugin."""
        logger.info("Configured final reward scoring")

    def score(self, trajectory: Trajectory) -> float:
        """Score trajectory based on final reward.

        Args:
            trajectory: Trajectory to score

        Returns:
            Score (final step's reward, clamped to [min_score, max_score])
        """
        if not trajectory.steps:
            return self.min_score

        final_reward = trajectory.steps[-1].reward
        return max(self.min_score, min(self.max_score, final_reward))


@PluginRegistry.register("average_reward_scoring")
class AverageRewardScoringPlugin(ScoringPlugin):
    """Plugin that scores based on average reward across all steps.

    Example:
        env.use(AverageRewardScoringPlugin())
    """

    def __init__(self, min_score: float = 0.0, max_score: float = 1.0):
        """Initialize average reward scoring plugin.

        Args:
            min_score: Minimum score to return
            max_score: Maximum score to return
        """
        self.min_score = min_score
        self.max_score = max_score

    def setup(self, env) -> None:
        """Setup plugin."""
        logger.info("Configured average reward scoring")

    def score(self, trajectory: Trajectory) -> float:
        """Score trajectory based on average reward.

        Args:
            trajectory: Trajectory to score

        Returns:
            Score (average reward, clamped to [min_score, max_score])
        """
        if not trajectory.steps:
            return self.min_score

        avg_reward = sum(step.reward for step in trajectory.steps) / len(trajectory.steps)
        return max(self.min_score, min(self.max_score, avg_reward))


@PluginRegistry.register("success_scoring")
class SuccessScoringPlugin(ScoringPlugin):
    """Plugin that scores based on trajectory success flag.

    Example:
        env.use(SuccessScoringPlugin(success_score=1.0, failure_score=0.0))
    """

    def __init__(self, success_score: float = 1.0, failure_score: float = 0.0):
        """Initialize success scoring plugin.

        Args:
            success_score: Score for successful trajectories
            failure_score: Score for failed trajectories
        """
        self.success_score = success_score
        self.failure_score = failure_score

    def setup(self, env) -> None:
        """Setup plugin."""
        logger.info("Configured success-based scoring")

    def score(self, trajectory: Trajectory) -> float:
        """Score trajectory based on success.

        Args:
            trajectory: Trajectory to score

        Returns:
            Success score if successful, failure score otherwise
        """
        return self.success_score if trajectory.success else self.failure_score


@PluginRegistry.register("total_reward_scoring")
class TotalRewardScoringPlugin(ScoringPlugin):
    """Plugin that scores based on total cumulative reward.

    Example:
        env.use(TotalRewardScoringPlugin(normalize=True))
    """

    def __init__(
        self,
        normalize: bool = False,
        min_score: float = 0.0,
        max_score: float = 1.0
    ):
        """Initialize total reward scoring plugin.

        Args:
            normalize: Whether to normalize by number of steps
            min_score: Minimum score to return
            max_score: Maximum score to return
        """
        self.normalize = normalize
        self.min_score = min_score
        self.max_score = max_score

    def setup(self, env) -> None:
        """Setup plugin."""
        logger.info("Configured total reward scoring")

    def score(self, trajectory: Trajectory) -> float:
        """Score trajectory based on total reward.

        Args:
            trajectory: Trajectory to score

        Returns:
            Total reward (optionally normalized), clamped to [min_score, max_score]
        """
        if not trajectory.steps:
            return self.min_score

        total_reward = trajectory.total_reward

        if self.normalize:
            total_reward = total_reward / len(trajectory.steps)

        return max(self.min_score, min(self.max_score, total_reward))


@PluginRegistry.register("weighted_reward_scoring")
class WeightedRewardScoringPlugin(ScoringPlugin):
    """Plugin that scores using weighted rewards (decay over time).

    Example:
        env.use(WeightedRewardScoringPlugin(decay=0.9))
    """

    def __init__(self, decay: float = 0.99, min_score: float = 0.0, max_score: float = 1.0):
        """Initialize weighted reward scoring plugin.

        Args:
            decay: Decay factor for older rewards
            min_score: Minimum score to return
            max_score: Maximum score to return
        """
        self.decay = decay
        self.min_score = min_score
        self.max_score = max_score

    def setup(self, env) -> None:
        """Setup plugin."""
        logger.info(f"Configured weighted reward scoring (decay={self.decay})")

    def score(self, trajectory: Trajectory) -> float:
        """Score trajectory using weighted rewards.

        Args:
            trajectory: Trajectory to score

        Returns:
            Weighted reward score, clamped to [min_score, max_score]
        """
        if not trajectory.steps:
            return self.min_score

        weighted_sum = 0.0
        weight_sum = 0.0

        for i, step in enumerate(trajectory.steps):
            weight = self.decay ** i
            weighted_sum += step.reward * weight
            weight_sum += weight

        score = weighted_sum / weight_sum if weight_sum > 0 else 0.0
        return max(self.min_score, min(self.max_score, score))


@PluginRegistry.register("custom_scoring")
class CustomScoringPlugin(ScoringPlugin):
    """Plugin for custom scoring logic.

    Example:
        def my_scorer(trajectory):
            # Custom logic
            return score

        env.use(CustomScoringPlugin(my_scorer))
    """

    def __init__(self, score_fn: Callable[[Trajectory], float]):
        """Initialize custom scoring plugin.

        Args:
            score_fn: Function that takes Trajectory and returns score
        """
        self.score_fn = score_fn

    def setup(self, env) -> None:
        """Setup plugin."""
        logger.info("Configured custom scoring")

    def score(self, trajectory: Trajectory) -> float:
        """Score trajectory using custom function.

        Args:
            trajectory: Trajectory to score

        Returns:
            Score from custom function
        """
        try:
            return self.score_fn(trajectory)
        except Exception as e:
            logger.error(f"Error in custom scoring function: {e}")
            return 0.0
