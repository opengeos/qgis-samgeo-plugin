"""Background worker thread for tiled text segmentation.

Resamples the image if needed, runs ``SamGeo3.generate_masks_tiled`` and
converts the result to vectors, all in a separate thread to keep the QGIS UI
responsive. Nothing in here uses the QGIS API.
"""

import os
import shutil
import tempfile
import threading
import types

from qgis.PyQt.QtCore import QThread, pyqtSignal

from ..plugin_utils import failed_tile_messages

# Workers that outlive the plugin, see keep_until_finished().
_unfinished = set()


class TilesCancelled(Exception):
    """Raised between two tiles after the user has cancelled the run."""


class TiledSegmentationWorker(QThread):
    """Worker thread that segments a large GeoTIFF tile by tile.

    When the inherited ``finished`` signal arrives, ``error``, ``cancelled``,
    ``tiles_started``, ``failures`` and ``num_objects`` hold the outcome.

    Signals:
        status(str): Emitted with a message when a new step starts.
        progress(int, int): Emitted with (finished tiles, all tiles).
    """

    status = pyqtSignal(str)
    progress = pyqtSignal(int, int)

    def __init__(
        self,
        sam,
        source,
        scale,
        output,
        to_vector=None,
        temp_output=False,
        **tile_options,
    ):
        """Initialize the worker.

        Args:
            sam: The loaded ``SamGeo3`` model.
            source: Path of the source GeoTIFF.
            scale: Processing scale in percent of the native resolution.
            output: Path of the file to write.
            to_vector: ``raster_to_vector`` function of samgeo when ``output``
                is a vector file, or None to write a raster.
            temp_output: Whether ``output`` is a temporary file, which is
                removed if the run does not finish.
            **tile_options: Passed on to ``generate_masks_tiled``.
        """
        super().__init__()
        self._sam = sam
        self._source = source
        self._scale = scale
        self._output = output
        self._to_vector = to_vector
        self._temp_output = temp_output
        self._tile_options = tile_options
        self._cancel_requested = False
        self._saving = False
        self._lock = threading.Lock()

        self.error = None
        self.cancelled = False
        self.tiles_started = False
        self.failures = []
        self.num_objects = None

    def cancel(self):
        """Ask the run to stop after the current tile.

        Returns:
            False if it is too late because the result is being saved.
        """
        with self._lock:
            if not self._saving:
                self._cancel_requested = True
            return self._cancel_requested

    def keep_until_finished(self):
        """Hold a reference to the running thread until it has finished.

        Do not give it a Qt parent for that: the application deletes its
        children when QGIS quits, and Qt aborts if one is a running thread.
        """
        _unfinished.add(self)
        self.finished.connect(lambda: _unfinished.discard(self))
        # It may have finished just before the signal was connected.
        if self.isFinished():
            _unfinished.discard(self)

    def run(self):
        """Run the segmentation."""
        temp_files = []
        try:
            self._segment(temp_files)
        except Exception as e:
            # A cancelled GDAL resampling raises its own error.
            if self._cancel_requested:
                self.cancelled = True
            else:
                self.error = str(e) or type(e).__name__
        finally:
            for path in temp_files:
                try:
                    os.remove(path)
                except OSError:
                    pass
            if self._temp_output and (self.cancelled or self.error):
                self._remove_output()

    def _remove_output(self):
        """Remove the temporary output, for a shapefile with its folder."""
        if self._output.endswith(".shp"):
            shutil.rmtree(os.path.dirname(self._output), ignore_errors=True)
        elif os.path.exists(self._output):
            try:
                os.remove(self._output)
            except OSError:
                pass

    def _segment(self, temp_files):
        """Do the work of :meth:`run`.

        Args:
            temp_files: List that receives the files to remove afterwards.
        """
        source = self._source
        if self._scale != 100:
            self.status.emit(f"Resampling image to {self._scale}%...")
            source = _temp_tif(temp_files)
            self._resample(source)

        raster = _temp_tif(temp_files) if self._to_vector else self._output
        self._stop_if_cancelled()
        self.status.emit("Processing tiles...")
        self.tiles_started = True
        log = []
        self._generate_masks_tiled(
            log, source=source, output=raster, verbose=True, **self._tile_options
        )
        self.failures = failed_tile_messages("\n".join(log))

        if self._to_vector:
            self._start_saving()
            self.status.emit("Converting masks to polygons...")
            self._to_vector(raster, self._output)
        elif self._tile_options.get("unique"):
            objects = getattr(self._sam, "objects", None)
            if objects is not None:
                import numpy as np

                self.num_objects = int(np.count_nonzero(np.unique(objects)))

    def _stop_if_cancelled(self):
        if self._cancel_requested:
            raise TilesCancelled()

    def _start_saving(self):
        """Refuse to cancel from now on, since the output is written next."""
        with self._lock:
            self._stop_if_cancelled()
            self._saving = True

    def _generate_masks_tiled(self, log, **options):
        """Run ``generate_masks_tiled`` and follow its progress and messages.

        It has no callback. It loops over the tiles with ``tqdm`` and prints
        which tiles failed, so a copy of the function runs with its own version
        of both names. The samgeo module itself stays as it is.

        Args:
            log: List that receives the printed lines.
            **options: Passed on to ``generate_masks_tiled``.
        """

        def tiles(iterable, **_kwargs):
            total = len(iterable)
            for index, tile in enumerate(iterable):
                self._stop_if_cancelled()
                self.progress.emit(index, total)
                yield tile
            if self._to_vector:
                self._stop_if_cancelled()
            else:
                self._start_saving()
            self.progress.emit(total, total)

        def add_line(*args, **_kwargs):
            log.append(" ".join(str(arg) for arg in args))

        method = type(self._sam).generate_masks_tiled
        run = types.FunctionType(
            method.__code__,
            {**method.__globals__, "tqdm": tiles, "print": add_line},
            method.__name__,
            method.__defaults__,
            method.__closure__,
        )
        run.__kwdefaults__ = method.__kwdefaults__
        run(self._sam, **options)

    def _resample(self, output):
        """Write a copy of the source at the processing scale.

        Args:
            output: Path of the GeoTIFF to write.
        """
        from osgeo import gdal

        options = dict(
            format="GTiff",
            widthPct=self._scale,
            heightPct=self._scale,
            resampleAlg="average" if self._scale < 100 else "bilinear",
            creationOptions=["COMPRESS=DEFLATE", "TILED=YES", "BIGTIFF=IF_SAFER"],
            callback=lambda *_args: int(not self._cancel_requested),
        )
        # Raise GDAL errors as exceptions locally without changing the
        # process-wide setting that QGIS and other plugins rely on.
        if hasattr(gdal, "ExceptionMgr"):
            with gdal.ExceptionMgr(useExceptions=True):
                dataset = gdal.Translate(output, self._source, **options)
        else:
            dataset = gdal.Translate(output, self._source, **options)
        if dataset is None:
            raise RuntimeError(f"Could not resample {self._source} to {self._scale}%.")
        dataset = None  # Close and flush to disk.


def _temp_tif(temp_files):
    """Create an empty temporary ``.tif`` file and add it to ``temp_files``."""
    handle, path = tempfile.mkstemp(suffix=".tif")
    os.close(handle)
    temp_files.append(path)
    return path
