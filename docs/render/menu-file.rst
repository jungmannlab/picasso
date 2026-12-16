.. _render-menu-file:

File Menu
=========

.. _render-open:

Open
----

.. rst-class:: shortcut

Shortcut: :kbd:`Ctrl+O`

Open a localization file in render. Picasso ``.hdf5`` files are loaded
directly (a file written before Picasso 1.0 holds camera pixels and is converted to nm when it is opened, see :ref:`files-legacy`); ThunderSTORM ``.csv``, SMAP ``_sml.mat`` and PyME ``.h5r`` and ``.hdf`` files are imported, as are text tables of any other software (see :ref:`below <render-open-text>`). In both cases you may be asked for the camera pixel size in nm if the file does not record it. A SMAP or PyME file without localization precisions asks for one value for all localizations (nm), as Picasso needs a positive precision; localizations whose precision is 0 or below are not imported. Localization files can also be imported by dragging and dropping them onto the render window. A PyME file with several channels (``probe`` column) opens as one channel per probe, named ``<file>_probe<k>``. See :ref:`render-export-pyme` for how the columns are converted. MINFLUX localizations processed with `pyMINFLUX <https://github.com/bsse-scf/pyMINFLUX>`_ (``.pmx`` and its ``.csv`` export) are imported, too, as are other MINFLUX tables saved as ``.csv`` (columns ``tid``, ``t`` or ``tim``, ``x``, ``y`` and, optionally, ``z``). Render asks whether to load every MINFLUX localization or one per trace (photon-weighted mean), opens one channel per fluorophore, and moves the localizations next to the origin (the shift is stored in the metadata). See :func:`picasso.io.import_minflux` for how the columns are converted.

Files exported by Bruker's Vutara SRX software (particles ``.csv``) and
Abbelight's NEO Analysis (coordinate tables ``.csv``) are recognized by their
columns and imported, too. A Vutara file with several probes opens as one
channel per probe, named ``<file>_probe<k>``; each color of a NEO spectral
demixing is a file of its own. See :func:`picasso.io.import_vutara` and
:func:`picasso.io.import_abbelight` for how the columns are converted.

.. note::

   The Vutara and Abbelight NEO imports are **experimental**. Neither company
   publishes its file format, and the imports are based on a few public
   example files. Check the imported localizations, and please report
   problems on `GitHub <https://github.com/jungmannlab/picasso/issues>`__.

.. _render-open-text:

Text tables of any other software (``.csv``, ``.tsv``, ``.txt`` or ``.dat``)
open in an import dialog. It shows the first rows of the file and, for each Picasso
column (frame, x, y, z, the precisions, photons, background, PSF sigmas and
group), the column of the file it is taken from, detected from the column
names. Frame, x, y and the precisions x and y are required; if the file has no
column for the frame or the precisions, choose *One value* and enter one value
for all localizations (precisions must be positive). Choose the unit of each length (nm, µm or
camera pixels; lengths are converted to nm) and whether the frames in the file
count from 0 or 1. The range of x and y in the first rows helps to spot a
wrong unit. Delimiter, decimal separator (e.g., ``1,5`` written by
spreadsheets) and column names are detected, too (*Auto*), and can be changed. Other
numeric columns are kept. Render remembers the last mapping, and opening
several files with the same columns asks only once. Rows whose precision is 0
or negative are not imported. ThunderSTORM files with all their columns open
without the dialog. See :func:`picasso.io.import_text` for the details.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   ``io.import_text`` detects the columns from their names unless
   ``columns`` maps them; ``values`` gives one value for all localizations of
   ``frame``, ``lpx`` or ``lpy`` when the file has no such column; ``units``
   gives the unit of lengths (``"nm"``, ``"um"`` or ``"px"``, by default the
   unit in the column name, e.g., ``"x [um]"``, else nm).
   ``io.guess_text_columns`` shows the detected mapping and
   ``io.read_text_table`` reads the table as it is.

   .. code-block:: python

      print(io.guess_text_columns(io.read_text_table("table.csv").columns))
      locs, info = io.import_text(
          "table.csv",
          pixelsize=160,
          columns={"frame": "Frame", "x": "X", "y": "Y", "photons": "Photons"},
          values={"lpx": 15, "lpy": 15},  # no precision columns in the file
          units={"x": "um", "y": "um"},  # precisions: nm
          first_frame=1,  # frames in the file count from 1
      )
      io.save_locs("table_locs.hdf5", locs, info)

.. _render-open-rotated:

Open rotated localizations
--------------------------

.. rst-class:: shortcut

Shortcut: :kbd:`Ctrl+Shift+O`

Opens localizations that were saved via the 3D view, see
:doc:`3d`.

.. _render-save-localizations:

Save localizations
------------------

.. rst-class:: shortcut

Shortcut: :kbd:`Ctrl+S`

Save the localizations that are currently loaded in render to an hdf5 file.

With several channels, they can be saved one by one (with a suffix you enter)
or combined into one file. The combined file gets a new integer column
``channel`` with the index of the channel each localization comes from (see
:ref:`Table 1 <files-localization-columns>`), in the order of the
``Paths to combined files`` entry of its metadata, so the ichannels can stll be
told apart, e.g., by :ref:`rendering by property <render-properties>`
``channel`` when the file is opened. If a channel already has a ``channel``
column, e.g., a file that was combined before, its values are kept in the
column ``channel_input``. Columns that not all channels have are left out.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   ``lib.concat_locs`` combines channels; ``source_column`` adds the
   ``channel`` column.

   .. code-block:: python

      from picasso import io, lib

      io.save_locs("movie_locs_render.hdf5", locs, info)

      combined = lib.concat_locs([locs_0, locs_1], source_column="channel")
      io.save_locs("movie_locs_multi.hdf5", combined, info_0)


.. _render-save-picked-localizations:
.. _render-save-picks-in-metadata:

Save picked localizations
-------------------------

.. rst-class:: shortcut

Shortcut: :kbd:`Ctrl+Shift+S`

Save the localizations that are within the picks (see
:ref:`render-pick-shapes`). The localizations get a new
integer column ``group`` with the index of their pick (see
:ref:`Table 1 <files-localization-columns>`), so each pick is drawn in its own
color when the file is opened (see :ref:`render-coloring`). To display the group number in Render, select ``Annotate picks`` in
``Tools > Tools settings`` (see :ref:`render-tools-settings`).

If all picks are rectangular, the saved localizations file will contain new
columns ``x_pick_rot`` and ``y_pick_rot``, which are localization coordinates
into the coordinate system of the pick rectangle (coordinate (0,0) is where
the rectangle was started to be drawn, and ``y_pick_rot`` is in the direction
of the drawn line.) These columns can be used to plot density profiles of
localizations along the rectangle dimensions easily. With picks of other
shapes among them (see :ref:`render-pick-sizes`), the columns are left out,
since they are undefined for those picks.

With several channels, they can be saved one by one or combined into one file.
As with :ref:`render-save-localizations`, the combined file gets the
``channel`` column, with the channels in the order of the
``Channels combined`` entry of its metadata.

The picks themselves (shape, size and positions) are recorded in the metadata
of the saved file, so they can be recovered even if they were never saved with
``File > Save pick regions``: load them with ``File > Load pick regions``
(choose the ``.hdf5`` file) or right-click the ``Picks`` row in
``File > Show metadata...`` and select ``Load these picks``. The same holds
for every other step on picks that saves localizations, e.g.,
``Remove localizations in picks`` or ``Undrift from picked``. Since there can
be thousands of picks, the ``.yaml`` metadata file shows only their number,
shape and size and refers to the ``.hdf5`` file, which stores the positions
(see :ref:`files-recorded-picks`).

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   ``picked_locs`` adds the ``group`` column (``add_group=True``).

   .. code-block:: python

      import pandas as pd
      from picasso import postprocess

      picked = postprocess.picked_locs(
          locs, info, picks=picks, pick_shape="Circle", pick_size=diameter
      )
      io.save_locs("movie_locs_picked.hdf5", pd.concat(picked, ignore_index=True), info)


.. _render-save-picked-separately:

Save picked localizations separately
------------------------------------

Like *Save picked localizations*, but saves each pick to its own file
(``<name>_0.hdf5``, ``<name>_1.hdf5``, ...), e.g., to process single
structures individually. With more than 10 picks, Render asks for
confirmation first. With several channels, all channels can be saved one by
one (with a suffix you enter) or combined into one file per pick, which gets
the ``channel`` column (see :ref:`render-save-picked-localizations`).

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   .. code-block:: python

      for i, locs_in_pick in enumerate(picked):
          io.save_locs(f"movie_locs_pick{i}.hdf5", locs_in_pick, info)


.. _render-save-pick-properties:

Save pick/group properties
--------------------------

Calculates the properties and the binding kinetics of each pick, including
the qPAINT number of binding sites, and saves them as a ``.hdf5`` file with
one row per pick (``postprocess.pick_properties``). The file can be inspected
and plotted in :doc:`/filter`, like a localization file.

For each pick:

1. The localizations are linked into binding events: localizations separated
   by at most ``Ignore dark times <=`` frames (set in the
   :ref:`Info dialog <render-info-picks>`) form one event.
2. The bright time of each event and the dark time before it are measured.
   Picks without at least two binding events are left out.
3. The mean bright and dark times are fitted to their cumulative
   distributions, and the number of binding sites is
   :math:`1 / (\text{influx rate} \cdot \tau_d)`, with the
   ``Influx rate`` from the Info dialog.

The columns include ``group`` (the pick number), ``locs`` (number of localizations) and
``n_events`` (number of binding events) per pick, the mean and standard
deviation of every localization column over the binding events
(``x_mean``, ``photons_std``, ...), the fitted ``length_cdf`` and
``dark_cdf``, ``qpaint_idx_cdf`` and ``n_units``; see
:ref:`Table 3 <files-pick-property-columns>` for all of them.

Without picks, the localizations are grouped by their ``group`` column
instead (e.g., after clustering).

This is the per-pick output of qPAINT: calibrate the influx rate in the
:ref:`Info dialog <render-info-picks>` first (it also shows the mean and
standard deviation of the bright and dark times and of the number of units
over the picks), then save the pick properties to get ``n_units`` for every
pick, e.g., to plot its distribution in :doc:`/filter`.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   ``pick_areas`` (in µm²) are needed for the density columns; the circle
   size is the diameter in nm.

   .. code-block:: python

      from picasso import io, lib, postprocess

      areas = lib.pick_areas(picks, "Circle", diameter) * 1e-6  # nm² -> µm²
      props = postprocess.pick_properties(
          picked, info, max_dark_time=3, influx_rate=0.03, pick_areas=areas
      )
      io.save_datasets("movie_locs_pickprops.hdf5", info, groups=props)
      props = pd.read_hdf("movie_locs_pickprops.hdf5", key="groups")


.. _render-save-pick-regions:

Save pick regions
-----------------

Saves the picked regions (their shapes, sizes and positions) in a .yaml file.
It is possible to manually add regions or copy them from another pick regions
file with a text editor. The file always carries a ``Shape`` key and the
format marker ``picasso_format`` (see :ref:`files-format-versions`); the
remaining keys depend on the shape. All coordinates and all sizes are in nm:

- ``Circle``: ``Centers`` (a list of ``[x, y]``) and ``Diameter (nm)``.
- ``Square``: ``Centers`` and ``Side Length (nm)``.
- ``Rectangle``: ``Center-Axis-Points`` (a list of
  ``[[x_start, y_start], [x_end, y_end]]``) and ``Width (nm)``.
- ``Polygon``: ``Vertices`` (a list of vertex lists, each closed by repeating
  its first vertex).
- ``Box``: ``Corners`` (a list of ``[[x0, y0], [x1, y1]]``, two opposite
  corners). No size is stored, since each box has its own.
- ``Brush``: ``Strokes``, a flat list in painting order, each with its own
  ``Width (nm)`` and the ``Path`` the cursor swept. Which strokes form one
  pick is not stored: it follows from their geometry and is worked out again
  when the file is loaded, so overlapping strokes always come back as a single
  pick.

Picks of one shape but different sizes store a list with the size of each
pick, in the order of the positions, e.g., ``Diameter (nm): [100.0, 160.0]``.
Picks of different shapes (see :ref:`render-pick-sizes`) are stored with
``Shape: Mixed`` and a ``Picks`` list, in which each pick has its own
``Shape``, size (as above) and position: ``Center`` for a circle or square,
``Center-Axis-Points``, ``Vertices`` or ``Corners`` for a single rectangle,
polygon or box, and ``Strokes`` for the strokes of one brush pick.

For example:

.. code-block:: yaml

    Shape: Box
    picasso_format: '1.0'
    Corners:
    - [[1625.0, 3913.0], [5226.0, 7241.0]]
    - [[10400.0, 1300.0], [12415.0, 2899.0]]

.. code-block:: yaml

    Shape: Brush
    picasso_format: '1.0'
    Strokes:
    - Width (nm): 300.0
      Path:
      - [1313.0, 2652.0]
      - [1417.0, 2756.0]
    - Width (nm): 80.0
      Path:
      - [1950.0, 3250.0]

.. code-block:: yaml

    Shape: Mixed
    picasso_format: '1.0'
    Picks:
    - Shape: Circle
      Diameter (nm): 100.0
      Center: [1625.0, 3913.0]
    - Shape: Rectangle
      Width (nm): 80.0
      Center-Axis-Points: [[5200.0, 7200.0], [6100.0, 7650.0]]
    - Shape: Box
      Corners: [[10400.0, 1300.0], [12415.0, 2899.0]]

Pick regions saved before Picasso 1.0 (no ``picasso_format`` key) hold their
coordinates in camera pixels; they are converted when loaded, see
:ref:`files-legacy`.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   ``io.save_picks`` writes the file (positions and size in nm);
   ``io.picks_dict`` returns the same content as a dictionary.

   .. code-block:: python

      from picasso import io

      picks = [(15600.0, 11453.0), (17030.0, 12051.0)]  # centers, nm
      io.save_picks("movie_locs_picks.yaml", picks, "Circle", size=100.0)


.. _render-load-pick-regions:

Load pick regions
-----------------

Resets the current picked regions and loads regions from a .yaml file that
contains pick regions. The ``.yaml`` file can also be dropped in the Render window.
Picks can also be loaded from a localization file (``.hdf5``) saved from picks,
whose metadata records them (see :ref:`render-save-picked-localizations`); if
several steps recorded picks, Render asks which ones to load.
Every pick keeps the shape and size stored in the file. If the file holds
picks of one shape, the pick shape in ``Tools > Tools settings`` switches to
it, and so does the size if all picks share one, so that new picks match the
loaded ones.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   Positions and the size (a diameter for circles) come back in nm. Picks
   of different shapes or sizes come with a list of the shape or size of
   each pick, which every function taking picks accepts. ``pixelsize`` is
   needed only for files written before Picasso 1.0.

   .. code-block:: python

      picks, shape, size = io.load_picks("movie_locs_picks.yaml")
      # the picks recorded in a localization file saved from picks
      picks, shape, size = io.load_picks("movie_locs_picked.hdf5")


.. _render-undo:
.. _render-redo:

Undo and redo
-------------

``Undo`` (:kbd:`Ctrl+Z`)
   Takes back the last step that changed the localizations, the picks or
   the measurements. The button on the toolbar names the step when you
   hover over it.
``Redo`` (:kbd:`Ctrl+Shift+Z`, :kbd:`Ctrl+Y` on Windows)
   Redoes the last step undone by putting back its result rather than
   running it again, e.g., a drift correction is not computed again. A new
   step after an undo replaces the steps undone.

These actions are steps:

- moving channels with the :ref:`Move tool <render-move>`;
- drift correction: ``Undrift by AIM``, ``Undrift by RCC``,
  ``Undrift from picked`` and ``Apply drift from an external file``, also a
  drift file dropped onto the window (see :doc:`drift`);
- ``Apply expression to localizations`` (see :ref:`render-apply-expressions`);
  applied to all channels, it is one step;
- ``Remove localizations in picks``;
- ``Remove columns``, ``Synchronize groups across channels`` and
  ``Unfold groups/picks``;
- ``Link localizations``, ``Select central frames localizations`` and
  ``Combine localizations in picks``;
- ``Align channels``;
- ``Track particles`` (see :doc:`tracking`);
- picks: adding and removing them with the :ref:`Pick tool <render-pick>`
  (each click, each polygon vertex and each brush stroke is a step),
  ``Clear picks``, ``Load pick regions``, ``Subtract pick regions``,
  ``Pick similar``, ``Pick fiducials``, ``Filter picks by count``, the picks
  removed in ``Select picks`` and ``Cluster in pick``, ``Apply to all`` of the
  pick sizes, and moving the pick in the :doc:`3D view <3d>`;
- measurements: each point added with the :ref:`Measure tool
  <render-measure>`, removing the last set and ``Clear measurements``.

Undoing a step brings back the localizations of the channels it changed, with
their metadata and drift. If the step moved the canvas, e.g., a channel
dragged beyond the top left edge, the picks, the measured points and the view
move back with it. Otherwise, undoing a step that changed the localizations
leaves the picks as they are, except that undoing ``Unfold groups/picks``
brings back the picks it used.

.. _render-undo-history:

The history of steps
~~~~~~~~~~~~~~~~~~~~

Each Render window keeps its last 10 steps that changed the localizations
and, so that clicking picks does not push those out, its last 50 steps that
changed only the picks or the measurements. Steps older than the 10th last
step that changed the localizations are forgotten with it.

- Opening or closing a file clears the history.
- So does a change of a channel shared with a :ref:`linked window
  <render-new-linked-window>`, in the window that takes the change over; the
  window where the change was made keeps its history.
- Display settings, the view, opening and closing files, and ``Stitch
  tiles`` are not steps.
- The drift ``.txt`` files written by drift correction stay on disk after an
  undo.

A step keeps only what it changed, e.g., only the x and y coordinates after a
move, but the whole channel after ``Remove localizations in picks``. So that
large data sets do not take several times the memory, the history keeps at
most 200 MB in memory. Larger steps are moved to ``~/.picasso/spill``, as for
the :ref:`release of memory while idle <user-settings-file>`, and read back
when they are undone, which may take a moment. They are deleted when the
history no longer needs them and when Picasso closes.

.. _render-export-roi-imaris:

Export ROI for Imaris
---------------------

This function allows to export the current ROI for Imaris. Note that this is
only implemented for Windows.

1. Click on File / Export ROI for imaris and enter a filename for export.
   Picasso will export the current region of interest with the current display
   pixel size settings. If multiple channels are loaded it will export the
   channels with the same colors as set in Picasso (:kbd:`Ctrl+F` or
   View / Files to change, see :ref:`render-files`).
2. Depending on the size of the ROI, the export will take a couple of seconds.
   Once exporting is finished, the file will be saved at the set location.
3. The resulting file can be opened e.g. with ImarisViewer or Imaris. Note that
   the orientation is the same as in Picasso. If the localizations come from an
   ``.ims`` movie, the export is placed at the movie's position (including its
   focal plane in z), so it overlays the movie in Imaris.

.. _render-export-images:

Export images
-------------

The rendered image can be saved as ``.png``, ``.tif``, ``.pdf`` or ``.svg``
(``.pdf`` asks for the resolution in DPI). Next to every image, a ``.yaml``
file records the field of view (``FOV (X, Y, Width, Height; nm)``), the
zoom (``Zoom (nm per screen pixel)``, the nm covered by one screen pixel),
the display pixel size, the render method, the contrast, the colormap and the
scale bar length. When rendering by property, the color bar is saved as well
(see :ref:`render-colorbar-format`). Dropping such a ``.yaml`` file onto
Render restores the view; files written before Picasso 1.0 (keys ``FOV (X, Y,
Width, Height)`` in camera pixels and ``Zoom`` in screen pixels per camera
pixel) are read as well.

``Export current view...`` (:kbd:`Ctrl+E`)
   Saves the image as shown, including picks, measurements, scale bar and
   overlays. Without a scale bar shown, a second image with a scale bar
   (``_scalebar``) is saved as well.
``Export complete image...`` (:kbd:`Ctrl+Shift+E`)
   Renders and saves the whole field of view at the current display pixel
   size.
``Export view manually...``
   Renders a region typed in (top-left corner, width and height in nm)
   with a chosen display pixel size, minimum blur and render method,
   independent of the window. The contrast is scaled to the new pixel size.
``Export channels in grayscale...``
   Saves the current view of every channel as a separate grayscale image,
   named after the channel's file plus a suffix you enter (default
   ``_grayscale.png``).

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   See :ref:`render-opening-files` for the rendering options.

   .. code-block:: python

      import matplotlib.pyplot as plt
      from picasso import render

      n_locs, image = render.render(
          locs, info, disp_px_size=10, viewport=viewport, blur_method="gaussian"
      )
      plt.imsave("movie.png", image, vmin=0, vmax=0.2 * image.max(), cmap="magma")


.. _render-export-localizations:

Export localizations
--------------------

Select export for various other programs. Note that some exporters only work
for 3D files (with z coordinates).

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   .. code-block:: python

      locs.to_csv("movie_locs.csv", index=False)


.. _render-export-thunderstorm:

Export as .csv for ThunderSTORM
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Exports the localizations as a ``.csv`` file for ThunderSTORM, with the
following columns, in this order (lengths in nm, as in Picasso):

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - ThunderSTORM column
     - Picasso source
   * - ``id``
     - Running index of the localization.
   * - ``frame``
     - ``frame``
   * - ``x [nm]``, ``y [nm]``
     - ``x``, ``y``
   * - ``z [nm]`` (3D only)
     - ``z``
   * - ``sigma1 [nm]``, ``sigma2 [nm]`` (3D); ``sigma [nm]`` (2D)
     - ``sx``, ``sy``; in 2D, ``sx`` only
   * - ``intensity [photon]``
     - ``photons``, rounded down to an integer
   * - ``offset [photon]``
     - ``bg``, rounded down to an integer
   * - ``bkgstd [photon]``
     - Always 0 (not calculated by Picasso).
   * - ``uncertainty_xy [nm]``
     - Mean of ``lpx`` and ``lpy``.
   * - ``detections`` (linked localizations only)
     - ``len``, the duration of the binding event in frames, rather than the
       number ``n`` of linked localizations, which suits kinetic analysis
       better. Without gaps in the event, the two are equal.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   ``io.import_ts`` reads a ThunderSTORM file (and saves it as
   ``_locs.hdf5``). The coordinates stay in nm; ``pixelsize`` is the camera
   pixel size recorded in the metadata (``Pixelsize``), from which the field
   of view (``Width``, ``Height``) is derived.

   .. code-block:: python

      io.export_thunderstorm("movie_locs.csv", locs, info)
      locs, info = io.import_ts("thunderstorm.csv", pixelsize=130)


.. _render-export-imagej:

Export as .txt for ImageJ
~~~~~~~~~~~~~~~~~~~~~~~~~

Exports the localizations as a plain ``.txt`` file without a header, with the
columns ``frame``, ``x`` and ``y`` (in nm), for ImageJ.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   .. code-block:: python

      io.export_txt_imagej("movie_locs.txt", locs, info)


.. _render-export-chimera:

Export as .xyz for Chimera
~~~~~~~~~~~~~~~~~~~~~~~~~~

Export as .txt file to be used for Chimera import.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   .. code-block:: python

      io.export_xyz_chimera("movie_locs.chi.xyz", locs, info)


.. _render-export-visp:

Export as .3d for ViSP
~~~~~~~~~~~~~~~~~~~~~~

Export as .3d file to be used ViSP.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   .. code-block:: python

      io.export_3d_visp("movie_locs.visp.3d", locs, info)


.. _render-export-smap:

Export as .mat for SMAP
~~~~~~~~~~~~~~~~~~~~~~~

Export the dataset as a SMAP (`https://github.com/jries/SMAP
<https://github.com/jries/SMAP>`_) ``_sml.mat`` file that can be loaded in SMAP
via File > Load. The output is named ``<file>_sml.mat`` (the ``_sml`` suffix is
required for SMAP to recognize the file).

Coordinates, localization precisions, z and its precision (``lpz``) are
written in nm, as they are in Picasso; frames are made 1-based (SMAP
convention). ``lpx`` and ``lpy`` are combined into SMAP's single
``locprecnm`` field as their mean.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   On import, the coordinates stay in nm; ``pixelsize`` is the camera pixel
   size recorded in the metadata. ``precision`` (nm) is used for all
   localizations only if the file stores no precision; such a file raises
   ``io.MissingPrecisionError`` without it.

   .. code-block:: python

      io.export_smap("movie_locs_sml.mat", locs, info)
      locs, info = io.import_smap("smap_sml.mat", pixelsize=130)
      locs, info = io.import_smap("no_precision_sml.mat", 130, precision=10)


.. _render-export-pyme:

Export as .hdf for PyME
~~~~~~~~~~~~~~~~~~~~~~~

Export the dataset as a PyME (`python-microscopy
<https://python-microscopy.org>`_) ``.hdf`` file that can be opened in
PYMEVisualize. It has the format of PYMEVisualize's "Save filtered
localizations", i.e., a table ``Localizations`` with lengths in nm. When
exporting all channels, they are saved in one file and told apart by PyME's
``probe`` column (PYMEVisualize shows them as ``chan0``, ``chan1``, etc.). The
channels must have the same camera pixel size.

The columns are converted as follows:

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Picasso
     - PyME
     - Note
   * - ``x``, ``y``
     - ``x``, ``y``
     - nm in both
   * - ``frame``
     - ``t``
     -
   * - ``z``, ``lpz``
     - ``z``, ``error_z``
     - nm in both
   * - ``lpx``, ``lpy``
     - ``error_x``, ``error_y``
     - nm in both
   * - ``sx``, ``sy``
     - ``sigx``, ``sigy``
     - nm in both
   * - ``photons``
     - ``nPhotons``
     -
   * - ``bg``
     - ``bg``
     - photons per camera pixel
   * - channel index
     - ``probe``
     -

Other numeric columns (e.g., ``group``) are copied as they are. With several
channels, only the columns present in all of them are kept. The pixel size is
stored as ``voxelsize`` (in µm, as in PyME), and the Picasso metadata of each
channel is stored, too, so that importing the file back into Picasso restores
it.

.. note::

   PYMEVisualize filters the localizations by ``error_x`` and ``error_y``
   (below 30 nm) by default, i.e., localizations with a worse precision are
   hidden until the filter is changed. The PyME columns ``A`` and ``sig`` are
   not written, since PYMEVisualize's default filters on them (e.g., ``sig``
   between 95 and 200 nm) would hide localizations, too.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   .. code-block:: python

      io.export_pyme("movie_locs.hdf", locs, info)
      # several channels in one file
      io.export_pyme_multi("channels.hdf", [locs1, locs2], [info1, info2])

      # pixelsize (camera pixel size, for the metadata) is used only if the
      # file does not store it; the coordinates stay in nm; precision (nm)
      # only if the file stores no localization precision
      locs, info = io.import_pyme("pyme.hdf", pixelsize=130, precision=10)
      # one (path, locs, info) per probe value
      channels = io.split_pyme_channels("pyme.hdf", locs, info)


.. _render-show-metadata:

Show metadata
-------------

.. rst-class:: shortcut

Shortcut: :kbd:`Ctrl+Shift+M`

Shows the metadata of the loaded files: the camera, the localization
parameters and every processing step since. With several files, select the
file in the drop-down list. See :ref:`files-metadata-settings`.

.. _render-convert-files:

Convert files to nm
-------------------

``File > Convert files to nm...`` converts files written before Picasso 1.0,
whose lengths are in camera pixels, to the current format in nm:
localizations (with their ``.yaml``), pick regions, drift ``.txt`` files,
astigmatism and lateral calibrations, SPINNA masks and nanoTRON models. Add
the files to the list, enter the camera pixel size (prefilled from the first
file's metadata if it records it, else from the last loaded channel) and
choose whether to replace the original files or to write the converted ones
next to them with ``_nm`` appended to their names. Opening an old file
converts it in memory anyway; the dialog saves the converted files on disk. See :ref:`files-legacy` and, for the command
line, :ref:`cmd-convert-units`.

.. _render-remove-all-localizations:

Remove all localizations
------------------------

Removes all localizations loaded, restarts the Render window.

To be asked for confirmation first, set ``Confirm removing all
localizations`` to ``true`` in the :ref:`user settings <user-settings-file>`;
ticking *Don't ask again* in the question sets it back to ``false``.

.. _render-file-other:

Sound notifications, Picasso settings and Help
----------------------------------------------

- ``Sound notifications`` selects the sound played when a long task finishes,
  see :ref:`sound-notifications`.
- ``Picasso settings...`` opens the user settings file in an editor, see
  :ref:`user-settings-file`.
- ``Help`` opens this documentation.
