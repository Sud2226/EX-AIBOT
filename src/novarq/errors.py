"""Structured exception hierarchy. Every failure raised by NOVARQ derives from NovarqError."""

from __future__ import annotations


class NovarqError(Exception):
    """Base class for all NOVARQ errors."""


class ConfigError(NovarqError):
    """Invalid or inconsistent configuration."""


class DataError(NovarqError):
    """Missing, corrupt or invalid dataset artifacts."""


class TokenizerError(NovarqError):
    """Tokenizer training, loading or compatibility problem."""


class CheckpointError(NovarqError):
    """Checkpoint missing, corrupt or incompatible."""


class NumericalInstabilityError(NovarqError):
    """NaN/Inf loss or exploding gradients detected during training."""


class CompatibilityError(NovarqError):
    """Model, tokenizer or checkpoint mismatch."""


class PolicyViolationError(NovarqError):
    """A safety policy (permissions, resource quota, approval) was violated."""
