"""viewer.open(...) with the plugin, as the README shows."""

import npe2

from .test_viewer_ops import link


def test_viewer_open_link(viewer, image, seg):
    # napari.Viewer discovers plugins on start; a bare ViewerModel does not.
    npe2.PluginManager.instance().discover()
    # napari only lets paths with a host (gs://bucket/..., https://...) skip its
    # file-exists check, so the local test volumes are opened through a link.
    viewer.open(link(image[0], seg[0]), plugin="napari-gcs")
    assert [layer._type_string for layer in viewer.layers] == ["image", "labels"]
