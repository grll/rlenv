"""Pydantic models for configuration validation."""

from pydantic import BaseModel, Field, field_validator, model_validator
from typing import Any, Literal
from .types import RuntimeType, DatasetType, StepType, ScoringType


class ComposeRule(BaseModel):
    """A rule for selecting compose file based on conditions."""
    when: str | None = None  # Condition expression, None for default rule
    compose_file: str


class RuntimeConfigSchema(BaseModel):
    """Runtime configuration schema."""
    type: RuntimeType = Field(..., description="Runtime type")

    # Docker-specific
    image: str | None = Field(None, description="Docker image name")
    image_template: str | None = Field(None, description="Jinja2 template for dynamic image selection")

    # Docker Compose-specific
    compose_file: str | None = Field(None, description="Path to docker-compose file")
    compose_rules: list[ComposeRule] | None = Field(None, description="Rules for dynamic compose file selection")

    # Common options
    runtime_selector: str | None = Field(None, description="Python expression for dynamic runtime selection")
    environment: dict[str, str] = Field(default_factory=dict, description="Environment variables")
    volumes: list[str] = Field(default_factory=list, description="Volume mappings")
    ports: dict[str, int] = Field(default_factory=dict, description="Port mappings")
    network_mode: str | None = Field(None, description="Network mode")

    @model_validator(mode="after")
    def validate_runtime_config(self) -> "RuntimeConfigSchema":
        """Validate runtime configuration."""
        if self.type == RuntimeType.DOCKER:
            if not self.image and not self.image_template:
                raise ValueError("Docker runtime requires either 'image' or 'image_template'")
        elif self.type == RuntimeType.DOCKER_COMPOSE:
            if not self.compose_file and not self.compose_rules:
                raise ValueError("Docker Compose runtime requires either 'compose_file' or 'compose_rules'")
        return self


class DatasetConfigSchema(BaseModel):
    """Dataset configuration schema."""
    type: DatasetType = Field(..., description="Dataset type")
    path: str | None = Field(None, description="Path to dataset file")
    function: str | None = Field(None, description="Function to load dataset (module:function)")
    params: dict[str, Any] = Field(default_factory=dict, description="Additional parameters")

    @model_validator(mode="after")
    def validate_dataset_config(self) -> "DatasetConfigSchema":
        """Validate dataset configuration."""
        if self.type in [DatasetType.JSONL, DatasetType.JSON, DatasetType.CSV]:
            if not self.path:
                raise ValueError(f"{self.type} dataset requires 'path'")
        elif self.type == DatasetType.FUNCTION:
            if not self.function:
                raise ValueError("Function dataset requires 'function'")
        return self


class RewardRule(BaseModel):
    """A rule for computing reward based on conditions."""
    when: str | None = None  # Condition expression, None for default rule
    reward: float | str  # Fixed value or expression


class StepConfigSchema(BaseModel):
    """Step configuration schema."""
    type: StepType = Field(..., description="Step execution type")

    # HTTP-specific
    endpoint: str | None = Field(None, description="HTTP endpoint")
    method: str = Field("POST", description="HTTP method")
    request_template: dict[str, Any] | str | None = Field(None, description="Request template")

    # Function-specific
    function: str | None = Field(None, description="Function to execute (module:function)")

    # Shell-specific
    command: str | None = Field(None, description="Shell command template")

    # Response parsing
    observation_template: str | None = Field(None, description="Template for extracting observation")
    done_condition: str | None = Field(None, description="Expression for done condition")
    reward_rules: list[RewardRule] = Field(default_factory=list, description="Rules for computing reward")

    @model_validator(mode="after")
    def validate_step_config(self) -> "StepConfigSchema":
        """Validate step configuration."""
        if self.type == StepType.HTTP:
            if not self.endpoint:
                raise ValueError("HTTP step requires 'endpoint'")
        elif self.type == StepType.FUNCTION:
            if not self.function:
                raise ValueError("Function step requires 'function'")
        elif self.type == StepType.SHELL:
            if not self.command:
                raise ValueError("Shell step requires 'command'")
        return self


class ResetConfigSchema(BaseModel):
    """Reset configuration schema."""
    prompt_template: str = Field(..., description="Jinja2 template for initial prompt")
    initial_state: dict[str, Any] = Field(default_factory=dict, description="Initial state")
    setup_commands: list[str] = Field(default_factory=list, description="Commands to run on reset")


class ScoringConfigSchema(BaseModel):
    """Scoring configuration schema."""
    type: ScoringType = Field(ScoringType.FINAL_REWARD, description="Scoring type")
    expression: str | None = Field(None, description="Custom scoring expression")
    weights: dict[str, float] = Field(default_factory=dict, description="Weights for different metrics")

    @model_validator(mode="after")
    def validate_scoring_config(self) -> "ScoringConfigSchema":
        """Validate scoring configuration."""
        if self.type == ScoringType.CUSTOM:
            if not self.expression:
                raise ValueError("Custom scoring requires 'expression'")
        return self


class EnvConfigSchema(BaseModel):
    """Complete environment configuration schema."""
    name: str = Field(..., description="Environment name")
    max_turns: int = Field(10, ge=1, description="Maximum turns per episode")

    runtime: RuntimeConfigSchema = Field(..., description="Runtime configuration")
    dataset: DatasetConfigSchema = Field(..., description="Dataset configuration")
    reset: ResetConfigSchema = Field(..., description="Reset configuration")
    step: StepConfigSchema = Field(..., description="Step configuration")
    scoring: ScoringConfigSchema = Field(default_factory=ScoringConfigSchema, description="Scoring configuration")

    # Additional options
    timeout: int = Field(300, ge=1, description="Timeout in seconds")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Additional metadata")

    class Config:
        """Pydantic config."""
        use_enum_values = True
        extra = "allow"  # Allow additional fields for extensibility
