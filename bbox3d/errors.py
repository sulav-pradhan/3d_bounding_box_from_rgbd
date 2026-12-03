"""Domain errors surfaced by the command-line entry point."""


class BBox3DError(Exception):
    """Base error with context suitable for a command-line message."""


class DatasetError(BBox3DError):
    """Raised when capture data or calibration cannot be used."""


class OptionalDependencyError(BBox3DError):
    """Raised when a requested offline-processing dependency is missing."""


class GroundPlaneError(BBox3DError):
    """Raised when a frame cannot supply a plausible ground plane."""


class PoseError(BBox3DError):
    """Raised when temporal fusion lacks usable camera poses."""


class OutputConfigConflictError(BBox3DError):
    """Raised when output provenance would replace different settings."""


class ComparisonInputError(BBox3DError):
    """Raised when a bounding-box comparison input cannot be evaluated safely."""
