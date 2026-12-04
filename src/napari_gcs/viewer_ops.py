"""Bridge between Neuroglancer states, precomputed volumes and napari layers.

Functions named prepare_* / run_* do network work and touch no viewer, so
they can run in a worker thread. Functions named apply_* / finish_* change
the viewer and must run in the main thread.

World coordinates in napari are Neuroglancer's voxel numbers: one unit is
one voxel of the link's coordinate space (unit_zyx, in nm) and axes are
(z, y, x). Neuroglancer's voxel i covers [i, i+1); in napari it is centred
on i, so napari shows i where Neuroglancer shows i. A Neuroglancer position
g is therefore napari world g - 0.5 (HALF).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import neuroglancer as ng
from . import volume as vol

KEY = "napari_gcs"  # metadata key on layers this plugin manages

LayerData = tuple  # (data, kwargs, layer_type), as napari readers return

HALF = 0.5  # Neuroglancer coordinate - napari world coordinate, in world units


# ------------------------------------------------------------------- open


@dataclass
class OpenResult:
    layers: list[LayerData]
    position: tuple[float, float, float] | None = None  # world (z, y, x)
    zoom: float | None = None  # screen pixels per world unit
    selected: str | None = None
    warnings: list[str] = field(default_factory=list)
    unit_zyx: tuple[float, float, float] | None = None


def viewer_unit(viewer) -> tuple[float, float, float] | None:
    """nm per world unit (z, y, x) of the GCS layers already in the viewer."""
    for layer in viewer.layers:
        unit = (layer.metadata.get(KEY) or {}).get("unit_zyx")
        if unit:
            return tuple(unit)
    return None


def _placement(meta: vol.VolumeMeta, unit_zyx) -> tuple[tuple, tuple]:
    """napari scale and translate that put a volume where Neuroglancer does.

    Voxel j of the volume is centred on Neuroglancer coordinate
    (offset + j + 0.5) * scale; napari puts the centre of pixel j at
    j * scale + translate, one HALF lower. For a volume in the link's own
    units that starts at 0, this is scale 1 and translate 0, and napari shows
    whole voxel numbers.
    """
    scale = tuple(r / u for r, u in zip(meta.resolution_zyx, unit_zyx))
    ox, oy, oz = meta.start
    translate = tuple((o + 0.5) * s - HALF for o, s in zip((oz, oy, ox), scale))
    return scale, translate


def _name_from_path(path: str) -> str:
    parts = [p for p in path.replace("://", "/").split("/") if p]
    return "/".join(parts[-2:]) if len(parts) >= 2 else path


def _contrast(meta: vol.VolumeMeta, levels) -> tuple[float, float]:
    """Contrast limits from the coarsest level (or its centre, if large)."""
    level = levels[-1]
    limit = 4_000_000
    if level.size > limit:
        index = tuple(slice(max(0, n // 2 - 512), n // 2 + 512) for n in level.shape)
        level = level[index]
    sample = np.asarray(level)
    if sample.size == 0:
        return (0.0, 1.0)
    lo, hi = np.percentile(sample, [0.5, 99.5])
    if hi <= lo:
        hi = lo + 1
    return (float(lo), float(hi))


def _segmentation_md(path: str, start, resolution_zyx, unit_zyx, original: np.ndarray) -> dict:
    """Metadata of an editable segmentation layer.

    original is the data as last read or saved, so Save uploads only the
    chunks that changed and Reload can warn about unsaved changes.
    """
    return {
        "source": path,
        "kind": "segmentation",
        "start": list(start),
        "resolution_zyx": tuple(resolution_zyx),
        "unit_zyx": tuple(unit_zyx),
        "original": original,
    }


def volume_layer_data(
    meta: vol.VolumeMeta,
    name: str,
    kind: str,
    unit_zyx,
    visible: bool = True,
    contrast_range=None,
) -> LayerData:
    """Layer data for a volume: segmentations whole and editable, images streamed."""
    scale, translate = _placement(meta, unit_zyx)
    if kind == "segmentation":
        data = vol.read_region(meta.path, meta.start, meta.stop)[0]  # fresh, not from the cache
        kwargs = dict(
            name=name,
            scale=scale,
            translate=translate,
            visible=visible,
            metadata={KEY: _segmentation_md(meta.path, meta.start, meta.resolution_zyx, unit_zyx, data.copy())},
        )
        return (data, kwargs, "labels")

    levels = vol.lazy_levels(meta)
    if meta.num_channels == 1:
        levels = [level[0] for level in levels]
    multiscale = len(levels) > 1
    data = levels if multiscale else levels[0]
    kwargs = dict(
        name=name,
        scale=scale,
        translate=translate,
        visible=visible,
        multiscale=multiscale,
        metadata={KEY: {"source": meta.path, "kind": kind, "resolution_zyx": meta.resolution_zyx, "unit_zyx": tuple(unit_zyx)}},
    )
    if meta.num_channels > 1:
        kwargs["channel_axis"] = 0
        kwargs["name"] = [f"{name} [{i}]" for i in range(meta.num_channels)]
        kwargs["metadata"] = [
            {KEY: {**kwargs["metadata"][KEY], "channel": i}} for i in range(meta.num_channels)
        ]
        if contrast_range is None:
            kwargs["contrast_limits"] = [_contrast(meta, [lv[i] for lv in levels]) for i in range(meta.num_channels)]
    else:
        kwargs["contrast_limits"] = list(contrast_range or _contrast(meta, levels))
    return (data, kwargs, "image")


def prepare_open(text: str, unit_zyx=None) -> OpenResult:
    """Read a Neuroglancer link or a precomputed path into layer data.

    unit_zyx is the coordinate unit of the viewer (from viewer_unit), so new
    layers line up with the ones already open. Without it, the link's own
    coordinate unit is used, or the first volume's resolution.
    """
    text = text.strip()
    if ng.is_neuroglancer_link(text):
        state = ng.parse_state(ng.load_state(text))
    else:
        path = vol.normalize_path(text)
        state = ng.ViewerState(layers=[ng.Layer(name=_name_from_path(path), type="", source=path)])

    result = OpenResult([], selected=state.selected_layer)
    metas: dict[str, vol.VolumeMeta] = {}
    layers = [l for l in state.layers if l.type != "annotation"]  # annotations are not carried over
    for layer in layers:
        if layer.source and layer.source not in metas:
            try:
                metas[layer.source] = vol.read_meta(layer.source)
            except Exception as exc:  # report and keep opening the other layers
                result.warnings.append(f"{layer.name}: could not open {layer.source} ({exc})")

    first = next(iter(metas.values()), None)
    unit = tuple(unit_zyx) if unit_zyx else tuple(
        u or (first.resolution_zyx[i] if first else 1.0) for i, u in enumerate(state.unit_nm)
    )
    result.unit_zyx = unit
    if state.position_nm is not None:
        result.position = tuple(p / u - HALF for p, u in zip(state.position_nm, unit))
    if state.nm_per_pixel:
        result.zoom = min(unit[1], unit[2]) / state.nm_per_pixel

    for layer in layers:
        if layer.source:
            meta = metas.get(layer.source)
            if meta is None:
                continue
            kind = layer.type if layer.type in ("image", "segmentation") else meta.layer_type
            name = layer.name or _name_from_path(meta.path)
            result.layers.append(volume_layer_data(meta, name, kind, unit, layer.visible, layer.contrast_range))
        else:
            result.warnings.append(f"{layer.name}: skipped (not a precomputed layer)")
    return result


def apply_open(viewer, result: OpenResult) -> list:
    added = []
    for data, kwargs, kind in result.layers:
        new = getattr(viewer, f"add_{kind}")(data, **kwargs)
        added.extend(new if isinstance(new, list) else [new])
    if result.position is not None:
        z, y, x = result.position
        if viewer.dims.ndim >= 3:
            viewer.dims.set_point(viewer.dims.ndim - 3, z)
        viewer.camera.center = (z, y, x) if viewer.dims.ndim >= 3 else (y, x)
    if result.zoom:
        viewer.camera.zoom = result.zoom
    if result.selected:
        for layer in added:
            if layer.name == result.selected:
                viewer.layers.selection.active = layer
    return added


# ------------------------------------------------------------------- save


def is_gcs_segmentation(layer) -> bool:
    md = (layer.metadata.get(KEY) or {}) if layer is not None else {}
    return md.get("kind") == "segmentation" and bool(md.get("source"))


def has_unsaved_changes(layer) -> bool:
    original = (layer.metadata.get(KEY) or {}).get("original")
    return original is None or not np.array_equal(np.asarray(layer.data), original)


@dataclass
class SaveJob:
    layer: object
    path: str
    start: vol.XYZ
    data: np.ndarray  # a snapshot, (z, y, x)
    original: np.ndarray | None = None
    reference: str | None = None  # for save-as: the volume whose grid to copy
    dtype: object = None
    resolution_zyx: tuple | None = None
    unit_zyx: tuple | None = None


def prepare_save(layer) -> SaveJob:
    """Snapshot a segmentation layer for saving back to where it was opened from."""
    if not is_gcs_segmentation(layer):
        raise ValueError("Select a segmentation layer opened from GCS")
    md = layer.metadata[KEY]
    data = np.array(layer.data, copy=True)
    if data.ndim == 2:
        data = data[None]
    original = md.get("original")
    if original is not None and original.size == data.size:
        original = original.reshape(data.shape)
    else:
        original = None  # unknown: upload every chunk
    return SaveJob(
        layer, md["source"], tuple(md["start"]), data, original,
        resolution_zyx=tuple(md["resolution_zyx"]), unit_zyx=tuple(md["unit_zyx"]),
    )


def run_save(job: SaveJob) -> int:
    return vol.write_region(job.path, job.data, job.start, job.original)


def prepare_save_as(viewer, layer, new_path: str) -> SaveJob:
    """Snapshot a Labels layer for saving to a new volume at new_path."""
    from napari.layers import Labels

    if not isinstance(layer, Labels) or getattr(layer, "multiscale", False):
        raise ValueError("Select a Labels layer to save")
    new_path = vol.normalize_path(new_path)
    data = np.array(layer.data, copy=True)
    md = layer.metadata.get(KEY) or {}
    if is_gcs_segmentation(layer):
        if data.ndim == 2:
            data = data[None]
        return SaveJob(
            layer, new_path, tuple(md["start"]), data, None, md["source"], None,
            tuple(md["resolution_zyx"]), tuple(md["unit_zyx"]),
        )

    refs = [l for l in viewer.layers if (l.metadata.get(KEY) or {}).get("source")]
    if not refs:
        raise ValueError("Open a GCS volume first: the new volume uses its grid")
    ref = refs[0].metadata[KEY]
    res = np.asarray(ref["resolution_zyx"], dtype=float)
    unit = np.asarray(ref["unit_zyx"], dtype=float)
    expected = res / unit  # the volume's voxel size in world units
    if data.ndim == 2:
        z = viewer.dims.point[viewer.dims.ndim - 3] if viewer.dims.ndim >= 3 else 0.0
        data = data[None]
        scale = np.r_[expected[0], np.asarray(layer.scale)[-2:]]
        translate = np.r_[z, np.asarray(layer.translate)[-2:]]
    else:
        scale = np.asarray(layer.scale)[-3:]
        translate = np.asarray(layer.translate)[-3:]
    if not np.allclose(scale, expected, rtol=1e-3):
        raise ValueError(f"Layer scale {tuple(scale)} does not match the volume's voxel size {tuple(expected)}")
    z0, y0, x0 = np.round((translate + HALF) / expected - 0.5).astype(int)
    dtype = data.dtype if data.dtype in (np.uint32, np.uint64) else np.uint32
    return SaveJob(
        layer, new_path, (int(x0), int(y0), int(z0)), data.astype(dtype), None, ref["source"], dtype,
        tuple(res), tuple(unit),
    )


def run_save_as(job: SaveJob) -> int:
    vol.create_like(job.reference, job.path, dtype=job.dtype)
    return vol.write_region(job.path, job.data, job.start, None)


def finish_save(job: SaveJob) -> None:
    """After a successful save: the layer now belongs to the saved path, with what was saved."""
    layer = job.layer
    saved = job.data.reshape(np.shape(layer.data))
    layer.metadata = {
        **layer.metadata,
        KEY: _segmentation_md(job.path, job.start, job.resolution_zyx, job.unit_zyx, saved),
    }


# ------------------------------------------------------------------- reload


def prepare_reload(layer) -> tuple:
    """What to read again for a layer: (path, start, shape) of a segmentation, or (path, None, None)."""
    md = (layer.metadata.get(KEY) or {}) if layer is not None else {}
    if not md.get("source"):
        raise ValueError("Select a layer opened from GCS to reload")
    if md.get("kind") == "segmentation":
        return md["source"], tuple(md["start"]), np.shape(layer.data)
    return md["source"], None, None


def run_reload(path: str, start=None, shape=None):
    """A segmentation's data read fresh, or a streamed image's metadata after clearing its cache."""
    if start is None:
        vol.flush_cache(path)
        return vol.read_meta(path)
    sz, sy, sx = (1, *shape) if len(shape) == 2 else shape
    stop = (start[0] + sx, start[1] + sy, start[2] + sz)
    return vol.read_region(path, start, stop)[0].reshape(shape)


def apply_reload(layer, fresh) -> None:
    md = layer.metadata.get(KEY) or {}
    if isinstance(fresh, np.ndarray):  # segmentation
        layer.data = fresh
        layer.metadata = {**layer.metadata, KEY: {**md, "original": fresh.copy()}}
        return
    levels = vol.lazy_levels(fresh)  # new dask names, so no stale napari cache
    channel = md.get("channel", 0) if fresh.num_channels > 1 else 0
    levels = [level[channel] for level in levels]
    layer.data = levels if len(levels) > 1 else levels[0]
    layer.refresh()


def reload_layer(layer) -> None:
    """Read a layer from the server again (after someone changed the data)."""
    apply_reload(layer, run_reload(*prepare_reload(layer)))


# ------------------------------------------------------------------- link


def _unique(name: str, used: set[str]) -> str:
    candidate, n = name, 2
    while candidate in used:
        candidate, n = f"{name} ({n})", n + 1
    used.add(candidate)
    return candidate


def build_link(viewer, base_url: str | None = None) -> tuple[str, list[str]]:
    """Neuroglancer link for what the viewer shows. Returns (url, warnings)."""
    from napari.layers import Labels

    unit = viewer_unit(viewer)
    if unit is None:
        raise ValueError("No GCS layers in the viewer to link")

    ng_layers: list[dict] = []
    by_path: dict[str, dict] = {}
    used: set[str] = set()
    warnings: list[str] = []
    for layer in viewer.layers:
        md = layer.metadata.get(KEY) or {}
        if md.get("source"):
            path = md["source"]
            if path in by_path:
                if layer.visible:
                    by_path[path].pop("visible", None)
                continue
            name = _unique(layer.name, used)
            if md.get("kind") == "segmentation":
                entry = ng.segmentation_layer(name, path, layer.visible)
            else:
                entry = ng.image_layer(name, path, layer.visible, getattr(layer, "contrast_limits", None))
            by_path[path] = entry
            ng_layers.append(entry)
        elif isinstance(layer, Labels):
            warnings.append(f"'{layer.name}' is not saved to GCS, so it is not in the link")
        else:
            warnings.append(f"'{layer.name}' has no GCS source, so it is not in the link")

    center = list(viewer.camera.center)[-2:]
    z = viewer.dims.point[viewer.dims.ndim - 3] if viewer.dims.ndim >= 3 else 0.0
    selected = None
    active = viewer.layers.selection.active
    if active is not None:
        md = active.metadata.get(KEY) or {}
        if md.get("source") in by_path:
            selected = by_path[md["source"]]["name"]
    position_nm = tuple((w + HALF) * u for w, u in zip((z, *center), unit))
    nm_per_pixel = min(unit[1], unit[2]) / viewer.camera.zoom
    state = ng.build_state(ng_layers, unit, position_nm, nm_per_pixel, selected)
    return ng.state_to_url(state, base_url), warnings
