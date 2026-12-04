"""Plugin wiring: manifest, reader, and the dock widget."""

from pathlib import Path

import npe2

import napari_gcs
from napari_gcs import _reader
from napari_gcs._widget import GCSWidget

from .test_viewer_ops import link


def test_manifest_is_valid():
    path = Path(napari_gcs.__file__).parent / "napari.yaml"
    manifest = npe2.PluginManifest.from_file(path)
    assert manifest.name == "napari-gcs"


def test_reader(image, seg):
    assert _reader.get_reader("/local/file.tif") is None
    assert _reader.get_reader("https://example.org/page") is None
    reader = _reader.get_reader(link(image[0], seg[0]))
    layers = reader(link(image[0], seg[0]))
    assert [kind for _, _, kind in layers] == ["image", "labels"]
    assert _reader.get_reader(seg[0]) is not None


def test_widget_open_edit_save(viewer, qtbot, image, seg):
    widget = GCSWidget(viewer)
    qtbot.addWidget(widget)

    widget.source.setText(link(image[0], seg[0]))
    widget.open()
    qtbot.waitUntil(lambda: widget._worker is None and len(viewer.layers) == 2, timeout=10000)
    assert widget.edit_button.isEnabled()  # "work" is selected by the link

    widget.edit()
    qtbot.waitUntil(lambda: widget._worker is None and len(viewer.layers) == 3, timeout=10000)
    edit = viewer.layers.selection.active
    assert edit.name == "work (edit)" and widget.save_button.isEnabled()

    edit.data[0, 1, 1] = 5
    widget.save()
    qtbot.waitUntil(lambda: widget._worker is None, timeout=10000)
    assert "Saved 1 changed chunk" in widget.status.text()

    widget.copy_link()
    assert "copied" in widget.status.text()


def test_widget_reload_and_reedit(viewer, qtbot, image, seg):
    widget = GCSWidget(viewer)
    qtbot.addWidget(widget)
    widget.source.setText(link(image[0], seg[0]))
    widget.open()
    qtbot.waitUntil(lambda: widget._worker is None and len(viewer.layers) == 2, timeout=10000)

    widget.reload()  # "work" is selected
    qtbot.waitUntil(lambda: widget._worker is None, timeout=10000)
    assert widget.status.text().startswith("Reloaded work")

    widget.edit()
    qtbot.waitUntil(lambda: widget._worker is None and len(viewer.layers) == 3, timeout=10000)
    assert viewer.layers.selection.active.name == "work (edit)"
    widget.edit()  # on an edit layer without changes: reload the same region
    qtbot.waitUntil(lambda: widget._worker is None, timeout=10000)
    assert "(same)" in widget.status.text() and len(viewer.layers) == 3
