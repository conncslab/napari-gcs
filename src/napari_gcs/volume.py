"""Read and write precomputed volumes with CloudVolume.

Axis conventions: CloudVolume works in (x, y, z[, c]); napari works in
(c, z, y, x). Every function here that returns or accepts arrays uses
napari order, and every bounding box is given in absolute voxel coordinates
(x, y, z) of mip 0, the way precomputed volumes define them.
"""

from __future__ import annotations

import copy
import itertools
import os
import threading
from dataclasses import dataclass, field

import dask.array as da
import numpy as np

XYZ = tuple[int, int, int]

_tokens = itertools.count()


def cache_dir() -> str:
    """Disk cache for downloaded chunks, overridable with NAPARI_GCS_CACHE."""
    return os.environ.get("NAPARI_GCS_CACHE") or os.path.join(
        os.path.expanduser("~"), ".cache", "napari-gcs"
    )


def normalize_path(path: str) -> str:
    path = path.strip()
    if path.startswith("precomputed://"):
        path = path[len("precomputed://") :]
    return path.rstrip("/")


def open_cv(path: str, mip: int = 0, *, cached: bool = True, info: dict | None = None):
    """A CloudVolume handle.

    cached=True reads through the disk cache: chunks are downloaded once and
    reused, without checking the server again. Use cached=False for data
    that may have changed on the server, such as a copy being edited.
    """
    from cloudvolume import CloudVolume

    return CloudVolume(
        normalize_path(path),
        mip=mip,
        cache=cache_dir() if cached else False,
        fill_missing=True,
        progress=False,
        non_aligned_writes=True,
        cdn_cache=False,  # edited copies change, so browsers must not keep old chunks
        info=info,
        # With the info supplied, skip reading provenance too: many worker
        # threads re-reading cached JSON at once can see half-written files.
        provenance={} if info is not None else None,
        parallel=1,
    )


@dataclass(frozen=True)
class Scale:
    mip: int
    resolution: tuple[float, float, float]  # nm per voxel, (x, y, z)
    voxel_offset: XYZ
    size: XYZ
    chunk_size: XYZ


@dataclass(frozen=True)
class VolumeMeta:
    path: str
    layer_type: str  # "image" or "segmentation"
    dtype: np.dtype
    num_channels: int
    scales: tuple[Scale, ...]  # finest first
    info: dict = field(default=None, compare=False, hash=False, repr=False)

    @property
    def base(self) -> Scale:
        return self.scales[0]

    @property
    def resolution_zyx(self) -> tuple[float, float, float]:
        x, y, z = self.base.resolution
        return (z, y, x)

    @property
    def translate_zyx(self) -> tuple[float, float, float]:
        """World position (nm) of the centre of the first voxel.

        Neuroglancer puts voxel i at [i, i+1) * resolution; napari puts the
        centre of pixel i at i * scale + translate. The half-voxel shift keeps
        both viewers on the same coordinates.
        """
        (rx, ry, rz), (ox, oy, oz) = self.base.resolution, self.base.voxel_offset
        return ((oz + 0.5) * rz, (oy + 0.5) * ry, (ox + 0.5) * rx)

    @property
    def start(self) -> XYZ:
        return self.base.voxel_offset

    @property
    def stop(self) -> XYZ:
        return tuple(o + s for o, s in zip(self.base.voxel_offset, self.base.size))


def read_meta(path: str) -> VolumeMeta:
    cv = open_cv(path)
    meta = cv.meta
    scales = []
    for mip in meta.available_mips:
        scales.append(
            Scale(
                mip=mip,
                resolution=tuple(float(v) for v in meta.resolution(mip)),
                voxel_offset=tuple(int(v) for v in meta.voxel_offset(mip)),
                size=tuple(int(v) for v in meta.volume_size(mip)),
                chunk_size=tuple(int(v) for v in meta.chunk_size(mip)),
            )
        )
    scales.sort(key=lambda s: -int(np.prod(s.size)))
    return VolumeMeta(
        path=normalize_path(path),
        layer_type=cv.layer_type,
        dtype=np.dtype(cv.dtype),
        num_channels=int(cv.num_channels),
        scales=tuple(scales),
        info=cv.info,
    )


def _to_napari(cutout) -> np.ndarray:
    """(x, y, z, c) → (c, z, y, x)."""
    return np.ascontiguousarray(np.asarray(cutout).transpose(3, 2, 1, 0))


def _to_cloudvolume(data: np.ndarray) -> np.ndarray:
    """(c, z, y, x) or (z, y, x) → (x, y, z, c)."""
    if data.ndim == 3:
        data = data[None]
    return np.asfortranarray(data.transpose(3, 2, 1, 0))


class _MipReader:
    """Array-like view of one mip, shaped (c, z, y, x), read chunk by chunk."""

    def __init__(self, meta: VolumeMeta, scale: Scale):
        self.path = meta.path
        self.mip = scale.mip
        self.offset = scale.voxel_offset
        sx, sy, sz = scale.size
        self.shape = (meta.num_channels, sz, sy, sx)
        self.dtype = meta.dtype
        self.ndim = 4
        self.info = meta.info
        self._local = threading.local()

    def _cv(self):
        cv = getattr(self._local, "cv", None)
        if cv is None:  # one handle per dask worker thread; reuse the info already read
            cv = self._local.cv = open_cv(self.path, self.mip, info=self.info)
        return cv

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            key = (key,)
        key = key + (slice(None),) * (4 - len(key))
        bounds = [s.indices(n)[:2] for s, n in zip(key, self.shape)]
        (c0, c1), (z0, z1), (y0, y1), (x0, x1) = bounds
        if min(c1 - c0, z1 - z0, y1 - y0, x1 - x0) <= 0:
            return np.zeros((max(c1 - c0, 0), max(z1 - z0, 0), max(y1 - y0, 0), max(x1 - x0, 0)), self.dtype)
        ox, oy, oz = self.offset
        cutout = self._cv().download(
            np.s_[ox + x0 : ox + x1, oy + y0 : oy + y1, oz + z0 : oz + z1], mip=self.mip
        )
        return _to_napari(cutout)[c0:c1]


def lazy_levels(meta: VolumeMeta) -> list[da.Array]:
    """One lazy (c, z, y, x) dask array per mip, finest first.

    Each call gets a fresh dask name, so reloading after a change is not
    served from napari's dask cache.
    """
    token = next(_tokens)
    levels = []
    for scale in meta.scales:
        cx, cy, cz = scale.chunk_size
        reader = _MipReader(meta, scale)
        levels.append(
            da.from_array(
                reader,
                chunks=(meta.num_channels, cz, cy, cx),
                name=f"napari-gcs-{token}-{scale.mip}-{abs(hash(meta.path))}",
                asarray=False,
                fancy=False,
                lock=False,
                meta=np.empty((0, 0, 0, 0), dtype=meta.dtype),
            )
        )
    return levels


def clip_box(meta: VolumeMeta, start: XYZ, stop: XYZ) -> tuple[XYZ, XYZ]:
    lo = tuple(max(int(a), b) for a, b in zip(start, meta.start))
    hi = tuple(min(int(a), b) for a, b in zip(stop, meta.stop))
    if any(h <= l for l, h in zip(lo, hi)):
        raise ValueError("The requested region does not overlap the volume")
    return lo, hi


def read_region(path: str, start: XYZ, stop: XYZ, mip: int = 0) -> np.ndarray:
    """Download a region, bypassing the cache. Returns (c, z, y, x)."""
    cv = open_cv(path, mip, cached=False)
    (x0, y0, z0), (x1, y1, z1) = start, stop
    return _to_napari(cv.download(np.s_[x0:x1, y0:y1, z0:z1], mip=mip))


def _blocks(start: XYZ, stop: XYZ, offset: XYZ, chunk: XYZ):
    """Chunk-aligned sub-boxes covering [start, stop)."""
    ranges = []
    for lo, hi, o, c in zip(start, stop, offset, chunk):
        first = o + ((lo - o) // c) * c
        edges = list(range(first, hi, c))
        ranges.append([(max(e, lo), min(e + c, hi)) for e in edges])
    for (x0, x1), (y0, y1), (z0, z1) in itertools.product(*ranges):
        yield (x0, y0, z0), (x1, y1, z1)


def write_region(
    path: str, data: np.ndarray, start: XYZ, original: np.ndarray | None = None
) -> int:
    """Upload data (c, z, y, x) or (z, y, x) at start, into mip 0.

    Only chunks that differ from original are uploaded; with no original,
    every chunk is. Returns the number of chunk-sized blocks uploaded. The
    disk cache for the region is cleared so later reads see the new data.
    """
    meta = read_meta(path)
    if data.ndim == 3:
        data = data[None]
    if original is not None and original.ndim == 3:
        original = original[None]
    data = data.astype(meta.dtype, copy=False)
    c, sz, sy, sx = data.shape
    stop = (start[0] + sx, start[1] + sy, start[2] + sz)
    if any(a < b for a, b in zip(start, meta.start)) or any(a > b for a, b in zip(stop, meta.stop)):
        raise ValueError("The data lies outside the volume bounds")

    cv = open_cv(path, 0, cached=False)
    written = 0
    for (x0, y0, z0), (x1, y1, z1) in _blocks(start, stop, meta.start, meta.base.chunk_size):
        local = np.s_[:, z0 - start[2] : z1 - start[2], y0 - start[1] : y1 - start[1], x0 - start[0] : x1 - start[0]]
        block = data[local]
        if original is not None and np.array_equal(block, original[local]):
            continue
        cv[x0:x1, y0:y1, z0:z1] = _to_cloudvolume(block)
        written += 1

    if written:
        flush_cache(path, start, stop)
    return written


def flush_cache(path: str, start: XYZ | None = None, stop: XYZ | None = None) -> None:
    """Forget cached chunks of a volume (all of it, or one region of mip 0)."""
    from cloudvolume import Bbox

    cv = open_cv(path)
    if not cv.cache.enabled:
        return
    if start is None:
        cv.cache.flush()
    else:
        cv.cache.flush_region(Bbox(start, stop), mips=list(cv.meta.available_mips))


def exists(path: str) -> bool:
    from cloudfiles import CloudFiles

    return bool(CloudFiles(normalize_path(path)).exists("info"))


def create_like(reference: str, path: str, dtype=None, overwrite: bool = False) -> VolumeMeta:
    """Create an empty segmentation volume on the grid of reference (mip 0 only).

    The new volume has the reference's resolution, offset, size and chunk
    size, so it lines up with it in both napari and Neuroglancer.
    """
    if not overwrite and exists(path):
        raise FileExistsError(f"A volume already exists at {path}")
    ref = open_cv(reference)
    scale = copy.deepcopy(ref.info["scales"][0])
    scale.pop("sharding", None)
    dtype = np.dtype(dtype or (ref.dtype if ref.layer_type == "segmentation" else np.uint32))
    if ref.layer_type == "segmentation" and scale.get("encoding") == "compressed_segmentation" and dtype in (np.uint32, np.uint64):
        pass  # keep the reference encoding and its block size
    else:
        scale["encoding"] = "raw"
        scale.pop("compressed_segmentation_block_size", None)
    info = {
        "type": "segmentation",
        "data_type": dtype.name,
        "num_channels": 1,
        "scales": [scale],
    }
    open_cv(path, cached=False, info=info).commit_info()
    return read_meta(path)
