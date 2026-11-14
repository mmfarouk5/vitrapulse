"""Domain exceptions for PTB-XL validation."""


class DataPipelineError(ValueError):
    """Base error for invalid data-pipeline inputs."""


class MappingValidationError(DataPipelineError):
    """Raised when the versioned target mapping is incomplete or inconsistent."""


class DatasetValidationError(DataPipelineError):
    """Raised when PTB-XL metadata violates the pinned dataset contract."""


class PatientLeakageError(DatasetValidationError):
    """Raised when one patient appears in more than one data split."""


class SignalQualityError(DataPipelineError):
    """Raised when an ECG waveform fails required signal checks."""
