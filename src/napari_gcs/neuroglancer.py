"""Read and write Neuroglancer viewer states.

Only the parts of a state that this plugin uses are interpreted: image and
segmentation layers, the global coordinate space, the position and the
cross-section zoom. Annotations are ignored. All coordinates are converted to
nanometres in (z, y, x) order, which is the world space the plugin uses in
napari.
"""

from __future__ import annotations

import json
import os
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Callable

DEFAULT_NEUROGLANCER_URL = "https://neuroglancer-demo.appspot.com/"

# Multipliers from a Neuroglancer length unit to nanometres.
_UNIT_TO_NM = {"m": 1e9, "mm": 1e6, "um": 1e3, "µm": 1e3, "nm": 1.0, "pm": 1e-3}

ZYX = tuple[float, float, float]


def default_base_url() -> str:
    """Neuroglancer app used for links, overridable with NAPARI_GCS_NEUROGLANCER_URL."""
    return os.environ.get("NAPARI_GCS_NEUROGLANCER_URL") or DEFAULT_NEUROGLANCER_URL


@dataclass
class Layer:
    name: str
    type: str  # "image", "segmentation" or another Neuroglancer type
    source: str | None  # CloudVolume path for precomputed sources, otherwise None
    visible: bool = True
    contrast_range: tuple[float, float] | None = None
    raw: dict = field(default_factory=dict)


@dataclass
class ViewerState:
    layers: list[Layer]
    position_nm: ZYX | None = None
    nm_per_pixel: float | None = None
    selected_layer: str | None = None
    raw: dict = field(default_factory=dict)
    unit_nm: tuple = (None, None, None)  # nm per coordinate unit (z, y, x), None if not given


# ---------------------------------------------------------------- reading


def is_neuroglancer_link(text: str) -> bool:
    """True for a Neuroglancer URL (``...#!...``) or a pasted JSON state."""
    text = text.strip()
    return "#!" in text or text.startswith("{")


def fetch_bytes(url: str) -> bytes:
    """Download a state file from gs://, s3://, http(s):// or file://."""
    from cloudfiles import CloudFile

    data = CloudFile(url).get()
    if data is None:
        raise FileNotFoundError(f"Could not read Neuroglancer state from {url}")
    return data


def load_state(text: str, fetch: Callable[[str], bytes] | None = None) -> dict:
    """Return the raw JSON state of a Neuroglancer link.

    Accepts a URL whose fragment holds the JSON state, a URL whose fragment
    points to a JSON state file (``#!gs://bucket/state.json``), or the JSON
    text itself.
    """
    text = text.strip()
    if not text:
        raise ValueError("Empty Neuroglancer link")
    if text.startswith("{"):
        return json.loads(text)
    if "#!" not in text:
        raise ValueError("Not a Neuroglancer link: expected '#!' in the URL")
    fragment = urllib.parse.unquote(text.split("#!", 1)[1]).strip()
    if fragment.startswith("{"):
        return json.loads(fragment)
    return json.loads((fetch or fetch_bytes)(fragment))


def precomputed_path(source: Any) -> str | None:
    """CloudVolume path of a layer source, or None if it is not precomputed.

    Handles ``precomputed://gs://...``, the newer ``gs://...|neuroglancer-precomputed:``
    form, and sources given as objects or lists.
    """
    if isinstance(source, list):
        source = source[0] if source else None
    if isinstance(source, dict):
        source = source.get("url")
    if not isinstance(source, str):
        return None
    url = source.strip()
    if url.startswith("precomputed://"):
        return url[len("precomputed://") :].rstrip("/")
    if "|" in url:
        base, *formats = url.split("|")
        if any(f.strip().startswith("neuroglancer-precomputed") for f in formats):
            return base.rstrip("/")
    return None


def _dimension_scales(dimensions: dict) -> dict[str, float]:
    """Nanometres per coordinate unit for each spatial dimension, in state order."""
    scales = {}
    for name, value in dimensions.items():
        try:
            scale, unit = value
        except (TypeError, ValueError):
            continue
        factor = _UNIT_TO_NM.get(unit)
        if factor is not None:
            scales[name] = float(scale) * factor
    return scales


def _to_zyx(coords: list[float], order: list[str], scales: dict[str, float]) -> ZYX:
    values = {}
    for name, value in zip(order, coords):
        if name in scales:
            values[name] = float(value) * scales[name]
    return (values.get("z", 0.0), values.get("y", 0.0), values.get("x", 0.0))


def _contrast_range(layer: dict) -> tuple[float, float] | None:
    control = (layer.get("shaderControls") or {}).get("normalized")
    if isinstance(control, dict) and isinstance(control.get("range"), list):
        lo, hi = control["range"][:2]
        return (float(lo), float(hi))
    return None


def parse_state(state: dict) -> ViewerState:
    """Interpret a raw Neuroglancer state."""
    dimensions = state.get("dimensions")
    if dimensions:
        order = list(dimensions.keys())
        scales = _dimension_scales(dimensions)
    else:  # legacy states: voxel coordinates with an explicit voxel size in nm
        pose = ((state.get("navigation") or {}).get("pose") or {}).get("position") or {}
        voxel = pose.get("voxelSize") or [1.0, 1.0, 1.0]
        order = ["x", "y", "z"]
        scales = dict(zip(order, map(float, voxel)))

    position = None
    if state.get("position") is not None:
        position = _to_zyx(state["position"], order, scales)
    elif not dimensions:
        pose = ((state.get("navigation") or {}).get("pose") or {}).get("position") or {}
        if pose.get("voxelCoordinates") is not None:
            position = _to_zyx(pose["voxelCoordinates"], order, scales)

    nm_per_pixel = None
    if state.get("crossSectionScale") is not None:
        planar = [scales[k] for k in ("x", "y") if k in scales] or [1.0]
        nm_per_pixel = float(state["crossSectionScale"]) * min(planar)
    elif (state.get("navigation") or {}).get("zoomFactor") is not None:
        nm_per_pixel = float(state["navigation"]["zoomFactor"])

    raw_layers = state.get("layers") or []
    if isinstance(raw_layers, dict):  # legacy {name: layer} form
        raw_layers = [dict(v, name=k) for k, v in raw_layers.items()]

    layers = []
    for raw in raw_layers:
        kind = raw.get("type", "")
        layers.append(
            Layer(
                name=raw.get("name", ""),
                type=kind,
                source=precomputed_path(raw.get("source")),
                visible=bool(raw.get("visible", True)) and not raw.get("archived", False),
                contrast_range=_contrast_range(raw) if kind == "image" else None,
                raw=raw,
            )
        )

    selected = (state.get("selectedLayer") or {}).get("layer")
    unit = tuple(scales.get(axis) for axis in ("z", "y", "x"))
    return ViewerState(layers, position, nm_per_pixel, selected, state, unit)


# ---------------------------------------------------------------- writing


def image_layer(name: str, path: str, visible: bool = True, contrast_range=None) -> dict:
    layer = {"type": "image", "source": f"precomputed://{path}", "name": name}
    if contrast_range is not None:
        lo, hi = (float(v) for v in contrast_range)
        layer["shaderControls"] = {"normalized": {"range": [lo, hi]}}
    if not visible:
        layer["visible"] = False
    return layer


def segmentation_layer(name: str, path: str, visible: bool = True) -> dict:
    layer = {"type": "segmentation", "source": f"precomputed://{path}", "name": name}
    if not visible:
        layer["visible"] = False
    return layer


def build_state(
    layers: list[dict],
    voxel_size_nm: ZYX,
    position_nm: ZYX | None = None,
    nm_per_pixel: float | None = None,
    selected_layer: str | None = None,
) -> dict:
    """A Neuroglancer state whose coordinate units are one voxel of voxel_size_nm."""
    vz, vy, vx = voxel_size_nm
    state: dict = {
        "dimensions": {"x": [vx * 1e-9, "m"], "y": [vy * 1e-9, "m"], "z": [vz * 1e-9, "m"]},
        "layers": layers,
        "layout": "xy",
    }
    if position_nm is not None:
        z, y, x = position_nm
        state["position"] = [x / vx, y / vy, z / vz]
    if nm_per_pixel:
        state["crossSectionScale"] = nm_per_pixel / min(vx, vy)
    if selected_layer:
        state["selectedLayer"] = {"layer": selected_layer, "visible": True}
    return state


def state_to_url(state: dict, base_url: str | None = None) -> str:
    base = (base_url or default_base_url()).rstrip("/")
    encoded = urllib.parse.quote(json.dumps(state, separators=(",", ":")), safe="")
    return f"{base}/#!{encoded}"
