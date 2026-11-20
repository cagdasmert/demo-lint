"""Exception hierarchy for demo-lint."""

from __future__ import annotations


class DemoLintError(Exception):
    """Base for every error this package raises."""


class DatasetFormatError(DemoLintError):
    """The dataset is missing files or has a layout this version cannot read."""


class UnsupportedVersionError(DatasetFormatError):
    """`codebase_version` in meta/info.json is not one demo-lint supports."""


class VideoDecodeError(DemoLintError):
    """A video file could not be opened or decoded (often: codec missing from the ffmpeg build)."""


class MissingDependencyError(DemoLintError):
    """An optional dependency (e.g. lerobot, demo_lint_core) is needed for this operation."""
