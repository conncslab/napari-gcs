import numpy as np
import pytest
from cloudvolume import CloudVolume

from napari_gcs import volume as vol


def zyx(data_xyz):
    return data_xyz.transpose(2, 1, 0)


def test_read_meta(seg):
    path, _ = seg
    meta = vol.read_meta(f"precomputed://{path}/")
    assert meta.path == path
    assert meta.layer_type == "segmentation"
    assert meta.dtype == np.uint32 and meta.num_channels == 1
    assert meta.resolution_zyx == (40.0, 4.0, 4.0)
    assert meta.start == (10, 20, 0) and meta.stop == (74, 68, 1)
    assert meta.translate_zyx == pytest.approx((20.0, 82.0, 42.0))


def test_lazy_levels(image):
    path, data = image
    meta = vol.read_meta(path)
    fine, coarse = vol.lazy_levels(meta)
    assert fine.shape == (1, 1, 48, 64) and coarse.shape == (1, 1, 24, 32)
    np.testing.assert_array_equal(np.asarray(fine)[0], zyx(data))
    np.testing.assert_array_equal(np.asarray(coarse)[0], zyx(data[::2, ::2]))
    np.testing.assert_array_equal(np.asarray(fine[0, 0, 5:30, 7:41]), zyx(data)[0, 5:30, 7:41])


def test_save_uploads_only_changed_chunks(seg):
    path, data = seg
    meta = vol.read_meta(path)
    region = vol.read_region(path, meta.start, meta.stop)[0]
    np.testing.assert_array_equal(region, zyx(data))

    edited = region.copy()
    edited[0, 40, 60] = 3  # one voxel in one chunk
    assert vol.write_region(path, edited, meta.start, original=region) == 1
    np.testing.assert_array_equal(vol.read_region(path, meta.start, meta.stop)[0], edited)

    assert vol.write_region(path, edited, meta.start) == 12  # 4 × 3 chunks, no original


def test_save_unaligned_region_keeps_the_rest(seg):
    path, data = seg
    start, stop = (22, 25, 0), (40, 47, 1)  # not on chunk boundaries
    region = vol.read_region(path, start, stop)[0]
    edited = np.full_like(region, 5)
    vol.write_region(path, edited, start, original=region)

    expected = zyx(data).copy()
    expected[0, 25 - 20 : 47 - 20, 22 - 10 : 40 - 10] = 5
    meta = vol.read_meta(path)
    np.testing.assert_array_equal(vol.read_region(path, meta.start, meta.stop)[0], expected)


def test_cache_and_reload(seg):
    path, data = seg
    meta = vol.read_meta(path)
    before = np.asarray(vol.lazy_levels(meta)[0])

    # Someone else changes the volume on the server.
    CloudVolume(path, progress=False)[10:74, 20:68, 0:1] = np.zeros((64, 48, 1), np.uint32)

    cached = np.asarray(vol.lazy_levels(meta)[0])
    np.testing.assert_array_equal(cached, before)  # served from the disk cache

    vol.flush_cache(path)
    assert not np.asarray(vol.lazy_levels(meta)[0]).any()


def test_write_clears_cache(seg):
    path, data = seg
    meta = vol.read_meta(path)
    np.asarray(vol.lazy_levels(meta)[0])  # fill the cache
    region = vol.read_region(path, meta.start, meta.stop)[0]
    vol.write_region(path, np.zeros_like(region), meta.start, original=region)
    assert not np.asarray(vol.lazy_levels(meta)[0]).any()


def test_create_like(image, tmp_path):
    reference, _ = image
    path = f"file://{tmp_path / 'new'}"
    meta = vol.create_like(reference, path)
    ref = vol.read_meta(reference)
    assert meta.layer_type == "segmentation" and meta.dtype == np.uint32
    assert (meta.start, meta.stop, meta.resolution_zyx) == (ref.start, ref.stop, ref.resolution_zyx)
    assert len(meta.scales) == 1
    assert not vol.read_region(path, meta.start, meta.stop).any()  # empty until written
    with pytest.raises(FileExistsError):
        vol.create_like(reference, path)
