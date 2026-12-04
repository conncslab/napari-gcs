import json
import urllib.parse

import pytest

from napari_gcs import neuroglancer as ng

STATE = {
    "dimensions": {"x": [4e-9, "m"], "y": [4e-9, "m"], "z": [4e-8, "m"]},
    "position": [20.5, 30.5, 0.5],
    "crossSectionScale": 2,
    "layers": [
        {
            "type": "image",
            "source": "precomputed://gs://lab/colon/raw/fov_01",
            "name": "raw",
            "shaderControls": {"normalized": {"range": [10, 200]}},
        },
        {
            "type": "segmentation",
            "source": "gs://lab/colon/gt/fov_01/work/alice/|neuroglancer-precomputed:",
            "name": "work",
            "visible": False,
        },
        {
            "type": "annotation",
            "source": "local://annotations",
            "name": "review",
            "annotations": [
                {"type": "point", "point": [10, 12, 0.5], "id": "a", "description": "merge here"},
                {"type": "axis_aligned_bounding_box", "pointA": [40, 30, 0], "pointB": [0, 0, 1], "id": "b"},
                {"type": "line", "pointA": [0, 0, 0], "pointB": [1, 1, 1], "id": "c"},
            ],
        },
    ],
    "selectedLayer": {"layer": "work", "visible": True},
}


def url_for(state):
    return "https://neuroglancer-demo.appspot.com/#!" + urllib.parse.quote(json.dumps(state))


def test_parse_url_encoded_state():
    state = ng.parse_state(ng.load_state(url_for(STATE)))
    assert state.position_nm == pytest.approx((20.0, 122.0, 82.0))
    assert state.nm_per_pixel == pytest.approx(8.0)
    assert state.selected_layer == "work"

    raw, work, review = state.layers
    assert (raw.type, raw.source, raw.contrast_range) == ("image", "gs://lab/colon/raw/fov_01", (10, 200))
    assert (work.type, work.source, work.visible) == ("segmentation", "gs://lab/colon/gt/fov_01/work/alice", False)
    assert review.source is None
    point, box = review.annotations  # the line is ignored
    assert point.kind == "point" and point.description == "merge here"
    assert point.points_nm[0] == pytest.approx((20.0, 48.0, 40.0))
    assert box.kind == "box"
    assert box.points_nm[0] == pytest.approx((0.0, 0.0, 0.0))
    assert box.points_nm[1] == pytest.approx((40.0, 120.0, 160.0))


def test_raw_json_and_state_file(tmp_path):
    assert ng.load_state(json.dumps(STATE)) == STATE
    path = tmp_path / "state.json"
    path.write_text(json.dumps(STATE))
    assert ng.load_state(f"https://example.org/#!file://{path}") == STATE


def test_not_a_link():
    assert not ng.is_neuroglancer_link("gs://bucket/volume")
    with pytest.raises(ValueError):
        ng.load_state("gs://bucket/volume")


@pytest.mark.parametrize(
    "source, expected",
    [
        ("precomputed://gs://b/v/", "gs://b/v"),
        ("gs://b/v|neuroglancer-precomputed:", "gs://b/v"),
        ({"url": "precomputed://s3://b/v"}, "s3://b/v"),
        ([{"url": "precomputed://gs://b/v"}], "gs://b/v"),
        ("zarr://gs://b/v", None),
        ("gs://b/v|zarr2:", None),
        (None, None),
    ],
)
def test_precomputed_path(source, expected):
    assert ng.precomputed_path(source) == expected


def test_legacy_state():
    legacy = {
        "layers": {"em": {"type": "image", "source": "precomputed://gs://b/em"}},
        "navigation": {
            "pose": {"position": {"voxelSize": [4, 4, 40], "voxelCoordinates": [10, 20, 3]}},
            "zoomFactor": 8,
        },
    }
    state = ng.parse_state(legacy)
    assert state.layers[0].name == "em" and state.layers[0].source == "gs://b/em"
    assert state.position_nm == pytest.approx((120.0, 80.0, 40.0))
    assert state.nm_per_pixel == 8


def test_build_round_trip():
    annotations = [
        ng.Annotation("point", [(20.0, 48.0, 40.0)], "check"),
        ng.Annotation("box", [(0.0, 0.0, 0.0), (40.0, 120.0, 160.0)]),
    ]
    layers = [
        ng.image_layer("raw", "gs://lab/raw", contrast_range=(1, 9)),
        ng.segmentation_layer("seg", "gs://lab/seg", visible=False),
        ng.annotation_layer("notes", annotations, (40.0, 4.0, 4.0)),
    ]
    state = ng.build_state(layers, (40.0, 4.0, 4.0), (20.0, 122.0, 82.0), 8.0, "seg")
    parsed = ng.parse_state(ng.load_state(ng.state_to_url(state, "https://ng.example.org")))

    assert parsed.position_nm == pytest.approx((20.0, 122.0, 82.0))
    assert parsed.nm_per_pixel == pytest.approx(8.0)
    assert parsed.selected_layer == "seg"
    raw, seg, notes = parsed.layers
    assert raw.source == "gs://lab/raw" and raw.contrast_range == (1, 9)
    assert seg.source == "gs://lab/seg" and not seg.visible
    assert notes.annotations[0].points_nm[0] == pytest.approx((20.0, 48.0, 40.0))
    assert notes.annotations[0].description == "check"
    assert notes.annotations[1].points_nm[1] == pytest.approx((40.0, 120.0, 160.0))
