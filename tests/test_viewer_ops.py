"""Open, edit, save and share with a real napari viewer (offscreen Qt)."""

import json
import urllib.parse

import numpy as np
import pytest

from napari_gcs import neuroglancer as ng
from napari_gcs import viewer_ops as ops
from napari_gcs import volume as vol


def link(image_path, seg_path, annotations=()):
    state = {
        "dimensions": {"x": [4e-9, "m"], "y": [4e-9, "m"], "z": [4e-8, "m"]},
        "position": [42.5, 44.5, 0.5],
        "crossSectionScale": 0.5,
        "layers": [
            {"type": "image", "source": f"precomputed://{image_path}", "name": "raw"},
            {"type": "segmentation", "source": f"precomputed://{seg_path}", "name": "work"},
            {
                "type": "annotation",
                "source": "local://annotations",
                "name": "review",
                "annotations": list(annotations),
            },
        ],
        "selectedLayer": {"layer": "work"},
    }
    return "https://neuroglancer-demo.appspot.com/#!" + urllib.parse.quote(json.dumps(state))


REVIEW = [
    {"type": "point", "point": [30, 40, 0.5], "id": "p", "description": "split this"},
    {"type": "axis_aligned_bounding_box", "pointA": [20, 30, 0], "pointB": [36, 50, 1], "id": "b"},
]


def open_link(viewer, image, seg, annotations=()):
    result = ops.prepare_open(link(image[0], seg[0], annotations))
    return ops.apply_open(viewer, result)


def test_prepare_open_layer_data(image, seg):
    result = ops.prepare_open(link(image[0], seg[0], REVIEW))
    kinds = [kind for _, _, kind in result.layers]
    assert kinds == ["image", "labels", "points", "shapes"]

    data, kwargs, _ = result.layers[0]
    assert kwargs["multiscale"] and len(data) == 2
    assert kwargs["scale"] == (40.0, 4.0, 4.0)
    assert kwargs["translate"] == pytest.approx((20.0, 82.0, 42.0))

    points, kwargs, _ = result.layers[2]
    np.testing.assert_allclose(points, [[20.0, 160.0, 120.0]])
    assert list(kwargs["features"]["description"]) == ["split this"]

    shapes, kwargs, _ = result.layers[3]
    np.testing.assert_allclose(shapes[0][:, 0], 20.0)  # on the voxel plane
    assert kwargs["metadata"][ops.KEY]["kind"] == "boxes"


def test_open_path(seg):
    result = ops.prepare_open(seg[0])
    (data, kwargs, kind), = result.layers
    assert kind == "labels" and kwargs["name"].endswith("seg")


def test_open_sets_view(viewer, image, seg):
    added = open_link(viewer, image, seg)
    assert [l.name for l in added] == ["raw", "work", "review"] or [l.name for l in added] == ["raw", "work"]
    assert viewer.camera.zoom == pytest.approx(0.5)  # 0.5 × 4 nm per screen pixel
    assert tuple(viewer.camera.center)[-2:] == pytest.approx((178.0, 170.0))
    assert viewer.layers.selection.active.name == "work"
    assert not viewer.layers["work"].editable


def test_edit_and_save(viewer, image, seg):
    open_link(viewer, image, seg)
    streamed = viewer.layers["work"]
    path = ops.source_of(streamed)

    start, stop, how = ops.work_area(viewer, vol.read_meta(path))
    assert how == "volume" and (start, stop) == ((10, 20, 0), (74, 68, 1))
    edit = ops.apply_edit(viewer, streamed, path, start, stop, ops.prepare_edit(path, start, stop))
    assert ops.is_editable_copy(edit) and not streamed.visible
    np.testing.assert_allclose(edit.translate, streamed.translate)

    assert not ops.has_unsaved_changes(edit)
    edit.data[0, 10, 50] = 42
    assert ops.has_unsaved_changes(edit)

    job = ops.prepare_save(edit)
    assert ops.run_save(job) == 1
    ops.finish_save(viewer, job)
    assert not ops.has_unsaved_changes(edit)
    assert vol.read_region(path, (60, 30, 0), (61, 31, 1))[0, 0, 0, 0] == 42
    assert np.asarray(streamed.data)[0, 10, 50] == 42  # streamed view reloaded


def test_box_work_area(viewer, image, seg):
    open_link(viewer, image, seg, REVIEW)
    path = ops.source_of(viewer.layers["work"])
    start, stop, how = ops.work_area(viewer, vol.read_meta(path))
    # box from (x, y) = (20, 30) to (36, 50) voxels
    assert how == "box" and (start, stop) == ((20, 30, 0), (36, 50, 1))


def test_save_as_from_new_labels(viewer, image, seg, tmp_path):
    open_link(viewer, image, seg)
    raw = viewer.layers["raw"]
    labels = viewer.add_labels(
        np.zeros((1, 48, 64), np.uint32), name="mine", scale=raw.scale, translate=raw.translate
    )
    labels.data[0, 0, 0] = 3
    new_path = f"file://{tmp_path / 'mine'}"

    job = ops.prepare_save_as(viewer, labels, new_path)
    assert job.start == (10, 20, 0)
    ops.run_save_as(job)
    ops.finish_save(viewer, job)
    assert ops.is_editable_copy(labels)
    meta = vol.read_meta(new_path)
    assert meta.layer_type == "segmentation"
    assert vol.read_region(new_path, (10, 20, 0), (11, 21, 1))[0, 0, 0, 0] == 3

    labels.data[0, 47, 63] = 8
    job = ops.prepare_save(labels)
    assert ops.run_save(job) == 1


def test_link_round_trip(viewer, image, seg):
    open_link(viewer, image, seg, REVIEW)
    viewer.layers["review"].add([20.0, 100.0, 90.0])
    url, warnings = ops.build_link(viewer, "https://ng.example.org")
    assert not warnings
    state = ng.parse_state(ng.load_state(url))

    by_name = {l.name: l for l in state.layers}
    assert by_name["raw"].source == image[0] and by_name["work"].source == seg[0]
    points = by_name["review"].annotations
    assert points[0].description == "split this"
    assert points[0].points_nm[0] == pytest.approx((20.0, 160.0, 120.0))
    assert points[1].points_nm[0] == pytest.approx((20.0, 100.0, 90.0))
    box = by_name["review boxes"].annotations[0]
    assert box.points_nm[0] == pytest.approx((0.0, 120.0, 80.0))
    assert box.points_nm[1] == pytest.approx((40.0, 200.0, 144.0))
    assert state.selected_layer == "work"
    assert state.position_nm[1:] == pytest.approx(tuple(viewer.camera.center)[-2:])


def test_unsaved_labels_are_reported(viewer, image, seg):
    open_link(viewer, image, seg)
    viewer.add_labels(np.zeros((1, 4, 4), np.uint32), name="draft")
    _, warnings = ops.build_link(viewer)
    assert any("draft" in w for w in warnings)
