"""Dock widget: open Neuroglancer links and GCS volumes, save edits, share."""

from __future__ import annotations

from typing import Callable

from napari.qt.threading import create_worker
from napari.utils.notifications import show_error
from napari.layers import Labels
from qtpy.QtWidgets import (
    QApplication,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from . import neuroglancer as ng
from . import viewer_ops as ops


class GCSWidget(QWidget):
    def __init__(self, napari_viewer):
        super().__init__()
        self.viewer = napari_viewer
        self._worker = None

        self.source = QLineEdit()
        self.source.setPlaceholderText("Neuroglancer link or gs://bucket/path")
        self.source.returnPressed.connect(self.open)
        self.open_button = QPushButton("Open")
        self.open_button.clicked.connect(self.open)

        self.save_button = QPushButton("Save")
        self.save_button.setToolTip("Write the changed chunks back to where the layer was opened from")
        self.save_button.clicked.connect(self.save)
        self.save_as_button = QPushButton("Save as…")
        self.save_as_button.setToolTip("Write the selected Labels layer to a new precomputed volume")
        self.save_as_button.clicked.connect(self.save_as)
        self.reload_button = QPushButton("Reload selected layer")
        self.reload_button.setToolTip("Read the layer from the server again, for when someone else changed it")
        self.reload_button.clicked.connect(self.reload)

        self.link_button = QPushButton("Copy Neuroglancer link")
        self.link_button.clicked.connect(self.copy_link)
        self.base_url = QLineEdit(ng.default_base_url())

        self.status = QLabel("")
        self.status.setWordWrap(True)

        open_box = QGroupBox("Open")
        row = QHBoxLayout(open_box)
        row.addWidget(self.source)
        row.addWidget(self.open_button)

        edit_box = QGroupBox("Edit")
        grid = QGridLayout(edit_box)
        grid.addWidget(self.save_button, 0, 0)
        grid.addWidget(self.save_as_button, 0, 1)
        grid.addWidget(self.reload_button, 1, 0, 1, 2)

        share_box = QGroupBox("Share")
        form = QFormLayout(share_box)
        form.addRow(self.link_button)
        form.addRow("Neuroglancer app", self.base_url)

        layout = QVBoxLayout(self)
        layout.addWidget(open_box)
        layout.addWidget(edit_box)
        layout.addWidget(share_box)
        layout.addWidget(self.status)
        layout.addStretch()

        self._buttons = [
            self.open_button,
            self.save_button,
            self.save_as_button,
            self.reload_button,
            self.link_button,
        ]
        self.viewer.layers.selection.events.active.connect(self._update_buttons)
        self._update_buttons()

    # ---------------------------------------------------------- helpers

    def _say(self, text: str) -> None:
        self.status.setText(text)

    def _fail(self, error: Exception) -> None:
        self._say(f"Error: {error}")
        show_error(f"napari-gcs: {error}")

    def _update_buttons(self, event=None) -> None:
        busy = self._worker is not None
        layer = self.viewer.layers.selection.active
        from_gcs = layer is not None and bool((layer.metadata.get(ops.KEY) or {}).get("source"))
        is_labels = isinstance(layer, Labels)
        self.open_button.setEnabled(not busy)
        self.save_button.setEnabled(not busy and ops.is_gcs_segmentation(layer))
        self.save_as_button.setEnabled(not busy and is_labels and not getattr(layer, "multiscale", False))
        self.reload_button.setEnabled(not busy and from_gcs)
        self.link_button.setEnabled(not busy)

    def _run(self, message: str, work: Callable, done: Callable) -> None:
        """Run work() in a thread, then done(result) in the main thread."""
        if self._worker is not None:
            return
        self._say(message)
        worker = create_worker(work, _start_thread=False, _ignore_errors=True)

        def on_returned(result):
            try:
                done(result)
            except Exception as exc:  # shown to the user, not raised into Qt
                self._fail(exc)

        def on_finished():
            self._worker = None
            self._update_buttons()

        worker.returned.connect(on_returned)
        worker.errored.connect(self._fail)
        worker.finished.connect(on_finished)
        self._worker = worker
        self._update_buttons()
        worker.start()

    def _confirm(self, question: str) -> bool:
        answer = QMessageBox.question(self, "napari-gcs", question)
        return answer == QMessageBox.StandardButton.Yes

    # ---------------------------------------------------------- actions

    def open(self) -> None:
        text = self.source.text().strip()
        if not text:
            self._say("Paste a Neuroglancer link or a gs:// path first.")
            return

        def done(result):
            added = ops.apply_open(self.viewer, result)
            lines = [f"Opened {len(added)} layer(s)."] + result.warnings
            self._say("\n".join(lines))

        self._run("Opening…", lambda: ops.prepare_open(text), done)

    def save(self) -> None:
        try:
            job = ops.prepare_save(self.viewer.layers.selection.active)
        except Exception as exc:
            self._fail(exc)
            return

        def done(count):
            ops.finish_save(job)
            self._say(f"Saved {count} changed chunk(s) to {job.path}." if count else "No changes to save.")

        self._run("Saving…", lambda: ops.run_save(job), done)

    def save_as(self) -> None:
        layer = self.viewer.layers.selection.active
        current = (layer.metadata.get(ops.KEY) or {}).get("source", "") if layer is not None else ""
        path, ok = QInputDialog.getText(
            self,
            "Save as new volume",
            "New precomputed path (for example gs://bucket/project/gt/fov_01/mine):",
            text=f"{current}_copy" if current else "",
        )
        if not ok or not path.strip():
            return
        try:
            job = ops.prepare_save_as(self.viewer, layer, path)
        except Exception as exc:
            self._fail(exc)
            return

        def done(count):
            ops.finish_save(job)
            self._say(f"Created {job.path} and wrote {count} chunk(s). Save now writes there.")

        self._run("Creating the new volume…", lambda: ops.run_save_as(job), done)

    def reload(self) -> None:
        layer = self.viewer.layers.selection.active
        try:
            target = ops.prepare_reload(layer)
        except Exception as exc:
            self._fail(exc)
            return
        if ops.is_gcs_segmentation(layer) and ops.has_unsaved_changes(layer):
            if not self._confirm("Discard unsaved changes and reload from the server?"):
                return

        def done(fresh):
            ops.apply_reload(layer, fresh)
            self._say(f"Reloaded {layer.name} from the server.")

        self._run("Reloading…", lambda: ops.run_reload(*target), done)

    def copy_link(self) -> None:
        try:
            url, warnings = ops.build_link(self.viewer, self.base_url.text().strip() or None)
        except Exception as exc:
            self._fail(exc)
            return
        QApplication.clipboard().setText(url)
        self._say("\n".join(["Neuroglancer link copied to the clipboard."] + warnings))
