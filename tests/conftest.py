import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from cloudvolume import CloudVolume

RESOLUTION = (4, 4, 40)  # nm, (x, y, z)
OFFSET = (10, 20, 0)  # voxels, (x, y, z)


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("NAPARI_GCS_CACHE", str(tmp_path / "cache"))


@pytest.fixture
def seg(tmp_path):
    """64 × 48 × 1 segmentation, chunks of 16 × 16 × 1, two cells."""
    data = np.zeros((64, 48, 1), dtype=np.uint32)  # (x, y, z)
    data[5:20, 5:15, 0] = 7
    data[30:50, 20:40, 0] = 9
    path = f"file://{tmp_path / 'seg'}"
    CloudVolume.from_numpy(
        data,
        vol_path=path,
        resolution=RESOLUTION,
        voxel_offset=OFFSET,
        chunk_size=(16, 16, 1),
        layer_type="segmentation",
        encoding="raw",
        progress=False,
    )
    return path, data


@pytest.fixture
def image(tmp_path):
    """Image on the same grid as seg, with a second, 2× coarser mip."""
    data = (np.arange(64 * 48).reshape(64, 48, 1) % 251).astype(np.uint8)
    path = f"file://{tmp_path / 'img'}"
    cv = CloudVolume.from_numpy(
        data,
        vol_path=path,
        resolution=RESOLUTION,
        voxel_offset=OFFSET,
        chunk_size=(16, 16, 1),
        layer_type="image",
        encoding="raw",
        progress=False,
    )
    cv.add_scale((2, 2, 1), chunk_size=(16, 16, 1))
    cv.commit_info()
    coarse = CloudVolume(path, mip=1, progress=False)
    coarse[coarse.bounds.to_slices()] = data[::2, ::2, :]
    return path, data


@pytest.fixture
def viewer():
    """A napari viewer model: the full layer/camera/dims API without a canvas,
    so the tests run without OpenGL or a display."""
    from napari.components import ViewerModel

    return ViewerModel()
