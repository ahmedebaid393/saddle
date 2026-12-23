class SaddleError(Exception):
    """Base domain exception for Saddle."""


class NotFoundError(SaddleError):
    """Raised when a requested entity does not exist."""


class ConflictError(SaddleError):
    """Raised when an operation conflicts with existing state."""


class ConfigurationError(SaddleError):
    """Raised when runtime configuration is missing or invalid."""
