"""Resolve frozen paths against the active workspace without rewriting archives."""

from pathlib import Path


def relocate_path(value, workspace, archive_workspace):
    """Use the active mount for paths recorded under the frozen workspace."""
    path = Path(value)
    workspace = Path(workspace)
    if not path.is_absolute():
        return workspace / path
    if path.is_relative_to(workspace):
        return path
    archive = Path(archive_workspace)
    if path.is_relative_to(archive):
        return workspace / path.relative_to(archive)
    return path
