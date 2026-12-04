# napari-gcs

Open Neuroglancer links and [precomputed](https://github.com/google/neuroglancer/tree/master/src/datasource/precomputed)
volumes from Google Cloud Storage in napari, edit segmentations, save them
back, and share what you see as a Neuroglancer link.

- **Open a Neuroglancer link**: paste a link and its image and segmentation
  layers open at the same position and zoom.
- **Stream images like Neuroglancer**: images are read lazily, only the
  visible part, at the resolution that fits the zoom. Downloaded chunks are
  kept in a disk cache, so they are not downloaded twice.
- **Edit and save in place**: segmentations open as editable Labels layers.
  Paint where you are and save. Only the chunks you changed are uploaded.
- **Save as a new volume**: write a Labels layer to a new precomputed volume
  on the same grid as the data it was drawn on.
- **Copy a Neuroglancer link**: turn the current layers and position back
  into a link to paste in Slack, an issue or a pull request.

Anything CloudVolume can read works as a path: `gs://`, `s3://`, `file://`,
`https://`.

## Install

```bash
pip install git+https://github.com/conncslab/napari-gcs.git
```

pip needs [git](https://git-scm.com/downloads) on the PATH to install from GitHub.

napari needs a Qt backend. If you do not have napari yet, install both at once:

```bash
pip install "napari[pyqt6]" git+https://github.com/conncslab/napari-gcs.git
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
| **Save** | Uploads the chunks of the selected segmentation that changed since it was opened or last saved, to the volume it came from. |
| **Save as…** | Writes the selected Labels layer to a new precomputed volume. For a Labels layer you created yourself, the grid comes from the first GCS layer in the viewer, so draw it at the same scale. After this, **Save** writes to the new volume. |
| **Reload selected layer** | Reads the selected layer from the server again, for when someone else changed the data. For a segmentation with unsaved changes, it asks first. |
| **Copy Neuroglancer link** | Copies a link for the current GCS layers at the current position and zoom. Other layers are left out, with a notice. |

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
are shifted by half a voxel.

### What a link carries over

| Neuroglancer | napari |
|---|---|
| image layer (precomputed) | Image, streamed, with the `normalized` contrast range |
| segmentation layer (precomputed) | Labels, downloaded whole and editable |
| position, zoom, selected layer, visibility | the same |

Annotations, custom shaders, meshes, skeletons and layouts are not carried
over, in either direction. Sources other than precomputed (zarr, n5, …) are
skipped with a notice.

## Settings

| Environment variable | Default | Meaning |
|---|---|---|
| `NAPARI_GCS_CACHE` | `~/.cache/napari-gcs` | Disk cache for downloaded chunks |
| `NAPARI_GCS_NEUROGLANCER_URL` | `https://neuroglancer-demo.appspot.com/` | Neuroglancer app used in copied links (also editable in the widget) |

## Notes and limits

- **Opening the widget turns on napari's Render Layers Asynchronously**
  setting (Preferences → Experimental), so napari keeps responding while
  image chunks download; a part not yet downloaded is blank for a moment.
  The setting stays on after closing the widget; you can turn it off there.

- **Segmentations are read whole and fresh**: Open and Reload download the
  whole segmentation from the server at full resolution, bypassing the
  cache, because someone may have changed it. It is held in memory, so this
  is meant for volumes that fit in RAM.
- **Saved chunks are not cached by browsers**: chunks are uploaded with
  `Cache-Control: no-cache`, so Neuroglancer shows the latest save.
- **Only the finest resolution is saved**: if the volume you save into has
  coarser levels, they are not regenerated and Neuroglancer shows the old
  data when zoomed out.
- **Saving into sharded volumes is not supported**; reading them is.

## License

BSD-3-Clause
