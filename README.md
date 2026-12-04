# napari-gcs

Open Neuroglancer links and [precomputed](https://github.com/google/neuroglancer/tree/master/src/datasource/precomputed)
volumes from Google Cloud Storage in napari, edit segmentations, save them
back, and share what you see as a Neuroglancer link.

- **Open a Neuroglancer link**: paste a link and its image, segmentation and
  annotation layers open at the same position and zoom.
- **Stream like Neuroglancer**: images and segmentations are read lazily,
  only the visible part, at the resolution that fits the zoom. Downloaded
  chunks are kept in a disk cache, so they are not downloaded twice.
- **Edit and save in place**: load a region of a segmentation as an editable
  Labels layer, paint, and save. Only the chunks you changed are uploaded.
- **Save as a new volume**: write a Labels layer to a new precomputed volume
  on the same grid as the data it was drawn on.
- **Copy a Neuroglancer link**: turn the current layers, position, points and
  rectangles back into a link to paste in Slack, an issue or a pull request.

Anything CloudVolume can read works as a path: `gs://`, `s3://`, `file://`,
`https://`.

## Install

```bash
pip install napari-gcs
```

napari needs a Qt backend. If you do not have one yet:

```bash
pip install "napari[pyqt6]" napari-gcs
```

### Google Cloud credentials

Public buckets need nothing. For private buckets, either:

- log in once with the Google Cloud CLI:
  ```bash
  gcloud auth application-default login
  ```
  CloudVolume then prints a notice that it is "Using default Google
  credentials"; that is expected.
- or put a service-account key at `~/.cloudvolume/secrets/google-secret.json`.

Saving needs write access to the bucket path you save to.

## Use

Open the widget from **Plugins → GCS / Neuroglancer**.

| Button | What it does |
|---|---|
| **Open** | Opens a Neuroglancer link or a `gs://…` path. Links to a state file (`#!gs://bucket/state.json`) work too. |
| **Edit selected layer** | Loads the selected segmentation as an editable Labels layer named `… (edit)` and hides the streamed one. The region is the selected rectangle in a Shapes layer; if there is none, the whole volume when it is small (up to 64 M voxels); otherwise the visible part of the view. On an edit layer, it reloads the region from the server. |
| **Save** | Uploads the chunks of the edit layer that changed since it was loaded or last saved, to the volume it came from. |
| **Save as…** | Writes the selected Labels layer to a new precomputed volume. For a Labels layer you created yourself, the grid comes from the first GCS layer in the viewer, so draw it at the same scale. After this, **Save** writes to the new volume. |
| **Reload selected layer** | Forgets the cached chunks of a streamed layer and reads it again, for when someone else changed the data. |
| **Copy Neuroglancer link** | Copies a link for the current GCS layers, Points layers (as point annotations, with a `description` feature as the text) and Shapes layers (as boxes), at the current position and zoom. Unsaved Labels layers are left out, with a notice. |

You can also open data without the widget:

```python
viewer.open("gs://bucket/project/raw/fov_01", plugin="napari-gcs")
viewer.open("https://neuroglancer-demo.appspot.com/#!{...}", plugin="napari-gcs")
```

`viewer.open` accepts paths with a host (`gs://bucket/…`, `s3://bucket/…`,
links). For local `file:///…` volumes, use the widget.

### Coordinates

Layers are placed in nanometres, axes (z, y, x), exactly where Neuroglancer
puts them: voxel *i* covers `[i, i+1) × resolution`, so napari's pixel centres
are shifted by half a voxel. Points and rectangles therefore round-trip
between the two viewers.

### What a link carries over

| Neuroglancer | napari |
|---|---|
| image layer (precomputed) | Image, streamed, with the `normalized` contrast range |
| segmentation layer (precomputed) | Labels, streamed and read-only until you press Edit |
| annotation points with descriptions | Points with text |
| annotation boxes | Shapes rectangles, usable as the edit region |
| position, zoom, selected layer, visibility | the same |

Custom shaders, meshes, skeletons and layouts are not carried over. Sources
other than precomputed (zarr, n5, …) are skipped with a notice.

## Settings

| Environment variable | Default | Meaning |
|---|---|---|
| `NAPARI_GCS_CACHE` | `~/.cache/napari-gcs` | Disk cache for downloaded chunks |
| `NAPARI_GCS_NEUROGLANCER_URL` | `https://neuroglancer-demo.appspot.com/` | Neuroglancer app used in copied links (also editable in the widget) |

## Notes and limits

- **Edits are read fresh**: Edit always downloads the region from the
  server, bypassing the cache, because a copy being edited may have changed.
- **Saved chunks are not cached by browsers**: chunks are uploaded with
  `Cache-Control: no-cache`, so Neuroglancer shows the latest save.
- **Only the finest resolution is saved**: if the volume you save into has
  coarser levels, they are not regenerated and show the old data when zoomed
  out.
- **Saving into sharded volumes is not supported**; reading them is.
- **The edit region is held in memory** (64 M voxels at most).

## Development

```bash
pip install -e ".[testing]"
pytest
```

The tests build small precomputed volumes on local disk (`file://`) and use
napari's viewer model, so they need neither cloud access nor a display.

### Releasing

`.github/workflows/release.yml` publishes to PyPI when a `v*` tag is pushed,
using PyPI trusted publishing. Set up the trusted publisher for the project
on PyPI first, bump `__version__` in `src/napari_gcs/__init__.py`, then tag:

```bash
git tag v0.1.0 && git push --tags
```

## License

BSD-3-Clause
