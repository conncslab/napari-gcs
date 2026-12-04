"""Bridge between Neuroglancer states, precomputed volumes and napari layers.

Functions named prepare_* / run_* do network work and touch no viewer, so
they can run in a worker thread. Functions named apply_* / finish_* change
the viewer and must run in the main thread.

World coordinates in napari are nanometres, axes (z, y, x), matching
Neuroglancer's physical space.
"""

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass, field

import numpy as np

from . import neuroglancer as ng
from . import volume as vol

KEY = "napari_gcs"  # metadata key on layers this plugin manages
MAX_EDIT_VOXELS = 64 * 1024 * 1024  # largest region loaded for editing

LayerData = tuple  # (data, kwargs, layer_type), as napari readers return


# ------------------------------------------------------------------- open


@dataclass
class OpenResult:
    layers: list[LayerData]
    position_nm: tuple[float, float, float] | None = None
    nm_per_pixel: float | None = None
    selected: str | None = None
    warnings: list[str] = field(default_factory=list)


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


def volume_layer_data(
    meta: vol.VolumeMeta,
    name: str,
    kind: str,
    visible: bool = True,
    contrast_range=None,
) -> LayerData:
    levels = vol.lazy_levels(meta)
    if meta.num_channels == 1:
        levels = [level[0] for level in levels]
    multiscale = len(levels) > 1
    data = levels if multiscale else levels[0]
    kwargs = dict(
        name=name,
        scale=meta.resolution_zyx,
        translate=meta.translate_zyx,
        visible=visible,
        multiscale=multiscale,
        metadata={KEY: {"source": meta.path, "kind": kind, "resolution_zyx": meta.resolution_zyx}},
    )
    if kind == "segmentation":
        return (data, kwargs, "labels")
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


def _snap_z(z: float, reference: vol.VolumeMeta | None) -> float:
    """Move z to the centre of the voxel plane it falls in (napari shows that plane)."""
    if reference is None:
        return z
    rz = reference.resolution_zyx[0]
    return (math.floor(z / rz) + 0.5) * rz


def annotation_layer_data(layer: ng.Layer, reference: vol.VolumeMeta | None) -> list[LayerData]:
    res = reference.resolution_zyx if reference else (1.0, 1.0, 1.0)
    pixel = max(res[1], res[2])
    out = []
    points = [a for a in layer.annotations if a.kind == "point"]
    boxes = [a for a in layer.annotations if a.kind == "box"]
    if points:
        data = np.array([[_snap_z(p.points_nm[0][0], reference), *p.points_nm[0][1:]] for p in points])
        out.append(
            (
                data,
                dict(
                    name=layer.name,
                    features={"description": [p.description for p in points]},
                    text={"string": "{description}", "color": "yellow", "size": 10, "anchor": "upper_left"},
                    face_color="yellow",
                    border_color="black",
                    size=10 * pixel,
                    visible=layer.visible,
                    metadata={KEY: {"kind": "annotation"}},
                ),
                "points",
            )
        )
    if boxes:
        shapes = []
        for box in boxes:
            (z0, y0, x0), (z1, y1, x1) = box.points_nm
            z = _snap_z((z0 + z1) / 2, reference)
            shapes.append(np.array([[z, y0, x0], [z, y0, x1], [z, y1, x1], [z, y1, x0]]))
        out.append(
            (
                shapes,
                dict(
                    name=f"{layer.name} boxes" if points else layer.name,
                    shape_type="rectangle",
                    edge_color="cyan",
                    face_color="transparent",
                    edge_width=2 * pixel,
                    features={"description": [b.description for b in boxes]},
                    visible=layer.visible,
                    metadata={KEY: {"kind": "boxes", "boxes_nm": [b.points_nm for b in boxes]}},
                ),
                "shapes",
            )
        )
    return out


def prepare_open(text: str) -> OpenResult:
    """Read a Neuroglancer link or a precomputed path into layer data."""
    text = text.strip()
    if ng.is_neuroglancer_link(text):
        state = ng.parse_state(ng.load_state(text))
    else:
        path = vol.normalize_path(text)
        state = ng.ViewerState(layers=[ng.Layer(name=_name_from_path(path), type="", source=path)])

    result = OpenResult([], state.position_nm, state.nm_per_pixel, state.selected_layer)
    metas: dict[str, vol.VolumeMeta] = {}
    for layer in state.layers:
        if layer.source and layer.source not in metas:
            try:
                metas[layer.source] = vol.read_meta(layer.source)
            except Exception as exc:  # report and keep opening the other layers
                result.warnings.append(f"{layer.name}: could not open {layer.source} ({exc})")
    reference = next(iter(metas.values()), None)

    for layer in state.layers:
        if layer.source:
            meta = metas.get(layer.source)
            if meta is None:
                continue
            kind = layer.type if layer.type in ("image", "segmentation") else meta.layer_type
            name = layer.name or _name_from_path(meta.path)
            result.layers.append(volume_layer_data(meta, name, kind, layer.visible, layer.contrast_range))
        elif layer.type == "annotation":
            result.layers.extend(annotation_layer_data(layer, reference))
        else:
            result.warnings.append(f"{layer.name}: skipped (not a precomputed or annotation layer)")
    return result


def apply_open(viewer, result: OpenResult) -> list:
    added = []
    for data, kwargs, kind in result.layers:
        new = getattr(viewer, f"add_{kind}")(data, **kwargs)
        added.extend(new if isinstance(new, list) else [new])
    for layer in added:
        if layer.metadata.get(KEY, {}).get("kind") == "segmentation":
            layer.editable = False  # streamed view; use Edit to get an editable copy
    if result.position_nm is not None:
        z, y, x = result.position_nm
        if viewer.dims.ndim >= 3:
            viewer.dims.set_point(viewer.dims.ndim - 3, z)
        viewer.camera.center = (z, y, x) if viewer.dims.ndim >= 3 else (y, x)
    if result.nm_per_pixel:
        viewer.camera.zoom = 1.0 / result.nm_per_pixel
    if result.selected:
        for layer in added:
            if layer.name == result.selected:
                viewer.layers.selection.active = layer
    return added


# ------------------------------------------------------------------- edit


@dataclass
class EditSession:
    path: str
    start: vol.XYZ
    original: np.ndarray  # data as last loaded or saved, to upload only changed chunks


_sessions: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def session(layer) -> EditSession | None:
    return _sessions.get(layer)


def source_of(layer) -> str | None:
    md = layer.metadata.get(KEY) or {}
    return md.get("source") if md.get("kind") == "segmentation" else None


def is_editable_copy(layer) -> bool:
    return bool((layer.metadata.get(KEY) or {}).get("editable"))


def has_unsaved_changes(layer) -> bool:
    s = session(layer)
    return s is not None and not np.array_equal(np.asarray(layer.data), s.original)


def _box_from_shapes(viewer):
    """World bounds (z, y, x) of the selected rectangle, or of the first one."""
    from napari.layers import Shapes

    active = viewer.layers.selection.active
    candidates = [active] if isinstance(active, Shapes) else []
    candidates += [
        l for l in viewer.layers
        if isinstance(l, Shapes) and (l.metadata.get(KEY) or {}).get("kind") == "boxes" and l is not active
    ]
    for layer in candidates:
        if not len(layer.data):
            continue
        index = min(layer.selected_data) if layer.selected_data else 0
        verts = np.asarray(layer.data[index], dtype=float)
        nd = verts.shape[1]
        world = verts * np.asarray(layer.scale)[-nd:] + np.asarray(layer.translate)[-nd:]
        lo, hi = world.min(axis=0), world.max(axis=0)
        if nd == 2:
            z = viewer.dims.point[viewer.dims.ndim - 3] if viewer.dims.ndim >= 3 else 0.0
            lo, hi = np.r_[z, lo], np.r_[z, hi]
        return lo, hi
    return None


def _nm_box_to_voxels(lo, hi, meta: vol.VolumeMeta):
    res = np.asarray(meta.resolution_zyx)
    start = np.floor(np.asarray(lo) / res).astype(int)
    stop = np.maximum(np.ceil(np.asarray(hi) / res).astype(int), start + 1)
    (z0, y0, x0), (z1, y1, x1) = start, stop
    return (int(x0), int(y0), int(z0)), (int(x1), int(y1), int(z1))


@dataclass
class AreaRequest:
    """What the viewer shows, captured in the main thread to pick an edit region later."""

    box_nm: tuple | None  # (lo, hi) of the selected or first rectangle, (z, y, x)
    view_nm: tuple | None  # (lo, hi) of the visible area, if the canvas size is known


def area_request(viewer) -> AreaRequest:
    view = None
    canvas = getattr(viewer, "_canvas_size", None)
    if canvas:
        height, width = canvas
        nm = 1.0 / viewer.camera.zoom
        cy, cx = viewer.camera.center[-2:]
        z = viewer.dims.point[viewer.dims.ndim - 3] if viewer.dims.ndim >= 3 else 0.0
        view = ((z, cy - height / 2 * nm, cx - width / 2 * nm), (z, cy + height / 2 * nm, cx + width / 2 * nm))
    return AreaRequest(_box_from_shapes(viewer), view)


def resolve_area(request: AreaRequest, meta: vol.VolumeMeta) -> tuple[vol.XYZ, vol.XYZ, str]:
    """Region to load for editing: a drawn box, the whole volume if small, or the view."""
    if request.box_nm is not None:
        start, stop = vol.clip_box(meta, *_nm_box_to_voxels(*request.box_nm, meta))
        return start, stop, "box"
    if int(np.prod(meta.base.size)) <= MAX_EDIT_VOXELS:
        return meta.start, meta.stop, "volume"
    if request.view_nm is None:
        raise ValueError("The volume is large: draw a rectangle in a Shapes layer to choose the region to edit")
    start, stop = vol.clip_box(meta, *_nm_box_to_voxels(*request.view_nm, meta))
    if int(np.prod(np.subtract(stop, start))) > MAX_EDIT_VOXELS:
        raise ValueError("The visible region is too large to edit: zoom in or draw a rectangle")
    return start, stop, "view"


def work_area(viewer, meta: vol.VolumeMeta) -> tuple[vol.XYZ, vol.XYZ, str]:
    return resolve_area(area_request(viewer), meta)


def prepare_edit(path: str, start: vol.XYZ, stop: vol.XYZ) -> np.ndarray:
    """Download the region fresh from the server, (z, y, x)."""
    return vol.read_region(path, start, stop)[0]


def apply_edit(viewer, source_layer, path: str, start: vol.XYZ, stop: vol.XYZ, data: np.ndarray):
    """Show downloaded data as an editable Labels layer, or refresh an existing one."""
    res = tuple(source_layer.metadata[KEY]["resolution_zyx"])
    if is_editable_copy(source_layer):
        source_layer.data = data
        _sessions[source_layer] = EditSession(path, tuple(start), data.copy())
        return source_layer
    translate = tuple((s + 0.5) * r for s, r in zip((start[2], start[1], start[0]), res))
    layer = viewer.add_labels(
        data,
        name=f"{source_layer.name} (edit)",
        scale=res,
        translate=translate,
        metadata={
            KEY: {
                "source": path,
                "kind": "segmentation",
                "editable": True,
                "start": list(start),
                "stop": list(stop),
                "resolution_zyx": res,
            }
        },
    )
    _sessions[layer] = EditSession(path, tuple(start), data.copy())
    source_layer.visible = False  # the streamed copy underneath would hide erased labels
    viewer.layers.selection.active = layer
    layer.mode = "paint"
    return layer


# ------------------------------------------------------------------- save


@dataclass
class SaveJob:
    layer: object
    path: str
    start: vol.XYZ
    data: np.ndarray
    original: np.ndarray | None = None
    reference: str | None = None  # for save-as: the volume whose grid to copy
    dtype: object = None
    resolution_zyx: tuple | None = None
    meta: vol.VolumeMeta | None = None  # of the saved volume, read after saving


def prepare_save(layer) -> SaveJob:
    """Snapshot an editable copy for saving back to its own path."""
    if not is_editable_copy(layer):
        raise ValueError("Select an editable layer (use Edit first)")
    md = layer.metadata[KEY]
    s = session(layer)
    data = np.array(layer.data, copy=True)
    if data.ndim == 2:
        data = data[None]
    return SaveJob(
        layer=layer,
        path=md["source"],
        start=tuple(md["start"]),
        data=data,
        original=s.original.reshape(data.shape) if s else None,
        resolution_zyx=tuple(md["resolution_zyx"]),
    )


def run_save(job: SaveJob) -> int:
    count = vol.write_region(job.path, job.data, job.start, job.original)
    job.meta = vol.read_meta(job.path)
    return count


def prepare_save_as(viewer, layer, new_path: str) -> SaveJob:
    """Snapshot a Labels layer for saving to a new volume at new_path."""
    from napari.layers import Labels

    if not isinstance(layer, Labels) or getattr(layer, "multiscale", False):
        raise ValueError("Select a Labels layer to save (an edit copy or a new Labels layer)")
    new_path = vol.normalize_path(new_path)
    data = np.array(layer.data, copy=True)
    md = layer.metadata.get(KEY) or {}
    if md.get("editable"):
        return SaveJob(layer, new_path, tuple(md["start"]), data, None, md["source"], None, tuple(md["resolution_zyx"]))

    refs = [l for l in viewer.layers if (l.metadata.get(KEY) or {}).get("source")]
    if not refs:
        raise ValueError("Open a GCS volume first: the new volume uses its grid")
    ref = refs[0].metadata[KEY]
    res = np.asarray(ref["resolution_zyx"], dtype=float)
    if data.ndim == 2:
        z = viewer.dims.point[viewer.dims.ndim - 3] if viewer.dims.ndim >= 3 else 0.0
        data = data[None]
        scale = np.r_[res[0], np.asarray(layer.scale)[-2:]]
        translate = np.r_[z, np.asarray(layer.translate)[-2:]]
    else:
        scale = np.asarray(layer.scale)[-3:]
        translate = np.asarray(layer.translate)[-3:]
    if not np.allclose(scale, res, rtol=1e-3):
        raise ValueError(f"Layer scale {tuple(scale)} does not match the volume resolution {tuple(res)} (nm)")
    z0, y0, x0 = np.round(translate / res - 0.5).astype(int)
    dtype = data.dtype if data.dtype in (np.uint32, np.uint64) else np.uint32
    return SaveJob(layer, new_path, (int(x0), int(y0), int(z0)), data.astype(dtype), None, ref["source"], dtype, tuple(res))


def run_save_as(job: SaveJob) -> int:
    vol.create_like(job.reference, job.path, dtype=job.dtype)
    count = vol.write_region(job.path, job.data, job.start, None)
    job.meta = vol.read_meta(job.path)
    return count


def finish_save(viewer, job: SaveJob) -> None:
    """After a successful save: remember what was saved and reload streamed views."""
    layer = job.layer
    data = job.data[0] if job.data.ndim == 4 else job.data
    if job.reference is not None:  # saved as a new volume: the layer now edits that one
        stop = (job.start[0] + data.shape[-1], job.start[1] + data.shape[-2], job.start[2] + data.shape[-3])
        layer.metadata = {
            **layer.metadata,
            KEY: {
                "source": job.path,
                "kind": "segmentation",
                "editable": True,
                "start": list(job.start),
                "stop": list(stop),
                "resolution_zyx": job.resolution_zyx,
            },
        }
    _sessions[layer] = EditSession(job.path, job.start, np.array(data, copy=True).reshape(np.shape(layer.data)))
    for other in list(viewer.layers):
        md = other.metadata.get(KEY) or {}
        if md.get("source") == job.path and not md.get("editable"):
            apply_reload(other, job.meta or vol.read_meta(job.path))


def reload_target(layer) -> str:
    """Path of a streamed layer that can be reloaded."""
    md = (layer.metadata.get(KEY) or {}) if layer is not None else {}
    if not md.get("source") or md.get("editable"):
        raise ValueError("Select a streamed GCS layer to reload")
    return md["source"]


def run_reload(path: str, flush: bool = True) -> vol.VolumeMeta:
    if flush:
        vol.flush_cache(path)
    return vol.read_meta(path)


def apply_reload(layer, meta: vol.VolumeMeta) -> None:
    """Point a streamed layer at fresh lazy arrays (new dask names, so no stale cache)."""
    md = layer.metadata.get(KEY) or {}
    levels = vol.lazy_levels(meta)
    channel = md.get("channel", 0) if meta.num_channels > 1 else 0
    levels = [level[channel] for level in levels]
    layer.data = levels if len(levels) > 1 else levels[0]
    layer.refresh()


def reload_layer(viewer, layer, flush: bool = True):
    """Re-read a streamed layer from the server (after someone changed the data)."""
    apply_reload(layer, run_reload(reload_target(layer), flush))
    return layer


# ------------------------------------------------------------------- link


def _unique(name: str, used: set[str]) -> str:
    candidate, n = name, 2
    while candidate in used:
        candidate, n = f"{name} ({n})", n + 1
    used.add(candidate)
    return candidate


def _world(layer, coords: np.ndarray, viewer) -> np.ndarray:
    """Data coordinates of a Points/Shapes layer → world (z, y, x)."""
    coords = np.asarray(coords, dtype=float)
    nd = coords.shape[1]
    world = coords * np.asarray(layer.scale)[-nd:] + np.asarray(layer.translate)[-nd:]
    if nd == 2:
        z = viewer.dims.point[viewer.dims.ndim - 3] if viewer.dims.ndim >= 3 else 0.0
        world = np.c_[np.full(len(world), z), world]
    return world[:, -3:]


def build_link(viewer, base_url: str | None = None) -> tuple[str, list[str]]:
    """Neuroglancer link for what the viewer shows. Returns (url, warnings)."""
    from napari.layers import Labels, Points, Shapes

    volumes = [l for l in viewer.layers if (l.metadata.get(KEY) or {}).get("source")]
    if not volumes:
        raise ValueError("No GCS layers in the viewer to link")
    res = tuple(volumes[0].metadata[KEY]["resolution_zyx"])
    rz = res[0]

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
            name = _unique(layer.name.removesuffix(" (edit)"), used)
            if md.get("kind") == "segmentation":
                entry = ng.segmentation_layer(name, path, layer.visible)
            else:
                entry = ng.image_layer(name, path, layer.visible, getattr(layer, "contrast_limits", None))
            by_path[path] = entry
            ng_layers.append(entry)
        elif isinstance(layer, Points):
            if not len(layer.data):
                continue
            world = _world(layer, layer.data, viewer)
            notes = layer.features["description"] if "description" in layer.features else [""] * len(world)
            anns = [ng.Annotation("point", [tuple(p)], str(d) if d is not None else "") for p, d in zip(world, notes)]
            ng_layers.append(ng.annotation_layer(_unique(layer.name, used), anns, res, layer.visible))
        elif isinstance(layer, Shapes):
            if not len(layer.data):
                continue
            notes = layer.features["description"] if "description" in layer.features else [""] * len(layer.data)
            anns = []
            for verts, d in zip(layer.data, notes):
                world = _world(layer, verts, viewer)
                lo, hi = world.min(axis=0), world.max(axis=0)
                if hi[0] - lo[0] < rz:  # flat rectangle: span its voxel plane
                    lo[0] = math.floor(lo[0] / rz) * rz
                    hi[0] = lo[0] + rz
                anns.append(ng.Annotation("box", [tuple(lo), tuple(hi)], str(d) if d is not None else ""))
            ng_layers.append(ng.annotation_layer(_unique(layer.name, used), anns, res, layer.visible))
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
    state = ng.build_state(ng_layers, res, (z, *center), 1.0 / viewer.camera.zoom, selected)
    return ng.state_to_url(state, base_url), warnings
