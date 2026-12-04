"""napari reader: ``viewer.open("gs://...")`` or a Neuroglancer link."""

from __future__ import annotations

from . import neuroglancer as ng
from . import viewer_ops as ops

_VOLUME_PREFIXES = ("gs://", "s3://", "precomputed://", "file://")


def _accepts(path: str) -> bool:
    text = path.strip()
    return ng.is_neuroglancer_link(text) or text.startswith(_VOLUME_PREFIXES)


def get_reader(path):
    if isinstance(path, (list, tuple)):
        if len(path) != 1:
            return None
        path = path[0]
    if not isinstance(path, str) or not _accepts(path):
        return None
    return read


def read(path):
    if isinstance(path, (list, tuple)):
        path = path[0]
    return ops.prepare_open(path).layers
