class SaddleError(Exception):
    """Base domain exception for Saddle."""


class NotFoundError(SaddleError):
    """Raised when a requested entity does not exist."""


class ConflictError(SaddleError):
    """Raised when an operation conflicts with existing state."""


class ConfigurationError(SaddleError):
    """Raised when runtime configuration is missing or invalid."""


class UnauthorizedError(SaddleError):
    """Raised when authentication credentials are missing or invalid."""


class ForbiddenError(SaddleError):
    """Raised when an authenticated principal lacks required permissions."""


class RateLimitExceededError(SaddleError):
    """Raised when a tenant exceeds configured rate limits or spend budgets."""
