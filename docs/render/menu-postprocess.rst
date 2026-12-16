.. _render-menu-postprocess:

Postprocess Menu
================

.. _render-undrift-by-aim:

Undrift by AIM
--------------

.. rst-class:: shortcut

Shortcut: :kbd:`Ctrl+U`

Performs drift correction using the AIM algorithm (Ma, H., et al. Science
Advances. 2024). See :ref:`render-aim`.

.. _render-undrift-from-picked-3d:

Undrift from picked
-------------------

.. rst-class:: shortcut

Shortcut: :kbd:`Ctrl+Shift+U`

Performs drift correction using the picked localizations as fiducials, also in
z if the dataset has 3D information. See :ref:`render-marker-drift`.

.. _render-undrift-from-picked-2d:

Undrift from picked (2D)
------------------------

Performs drift correction using the picked localizations as fiducials, without
z even if the dataset has 3D information. See :ref:`render-marker-drift`.

.. _render-undrift-by-rcc:

Undrift by RCC
--------------

Performs drift correction by redundant cross-correlation. See
:ref:`render-rcc`.

.. _render-show-drift:

Show drift
----------

Displays the drift after drift correction. See :ref:`render-drift-tools`.

.. _render-apply-drift:

Apply drift from an external file
---------------------------------

Applies drift from a user-specified .txt file. See :ref:`render-drift-tools`.

.. _render-remove-columns:

Remove columns
--------------

Removes the selected columns from the localizations of a channel, e.g., the
``group`` column, so that a single file is drawn with the colormap again
instead of one color per group (see :ref:`render-coloring`). The required
columns (``frame``, ``x``, ``y``, ``lpx``, ``lpy`` and, for 3D data, ``z`` and
``lpz``) cannot be removed. The removed columns are recorded in the metadata;
save the localizations to keep the change.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   .. code-block:: python

      locs = locs.drop(columns=["group"])


.. _render-sync-groups:

Synchronize groups across channels
----------------------------------

If more than one channel is present, this function rejects localizations from
across the channels whose *group* field is not present in all channels. This
is useful for removing, for example, clustered localizations after their
cluster centers were filtered with frame analysis.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   .. code-block:: python

      from picasso import lib

      locs_ch1, locs_ch2 = lib.sync_groups([locs_ch1, locs_ch2])


.. _render-unfold-groups-square:

Unfold groups/picks (square grid)
---------------------------------

Arranges the groups (or picks) side by side on a square grid, so that many
structures can be viewed and compared at once. The user selects the number of elements per column and the
distance between them (250 nm by default).

With several channels, all of them are unfolded together: a group takes the
same tile in every channel, and the channels keep their positions relative to
each other. Picks are used unless every channel is grouped; grouped channels
must give the same structure the same group index in every channel (see also
:ref:`Synchronize groups <render-sync-groups>`).

.. figure:: /images/render-unfold.png
   :width: 420px
   :class: screenshot only-light
   :alt: Picasso Render window showing DNA origami structures arranged on a square grid, each in its own color

   Picked DNA origami structures unfolded on a square grid.

.. figure:: /images/render-unfold-dark.png
   :width: 420px
   :class: screenshot only-dark
   :alt: Picasso Render window showing DNA origami structures arranged on a square grid, each in its own color

   Picked DNA origami structures unfolded on a square grid.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   ``spacing`` is in nm (250 nm by default). The returned metadata has the
   new field of view.

   .. code-block:: python

      locs, info = lib.unfold_localizations_square(
          locs, info, n_square=10, spacing=250.0
      )

   For several channels, pass lists; the lists returned have one entry per
   channel:

   .. code-block:: python

      locs_list, info_list = lib.unfold_localizations_square(
          [locs1, locs2], [info1, info2], n_square=10, spacing=250.0
      )


.. _render-link-localizations:

Link localizations (binding events)
-----------------------------------

Merges the localizations of one binding event (one molecule seen in
consecutive frames) into a single localization. Localizations are linked when
they are closer than ``Max. distance (nm)`` (10 nm by default) and separated by
at most ``Max. transient dark frames`` (3 by default) frames without a
localization, which bridges short blinks.

Each linked localization has the precision-weighted mean position, the summed
photons and the combined (smaller) localization precision of its event, plus
the columns ``len`` (duration of the event in frames, gaps included) and ``n``
(number of localizations merged); see :ref:`Table 1 <files-localization-columns>`.

If the localizations have a ``group`` column (e.g., after picking or
clustering), only localizations of the same group are linked: two nearby
localizations from different groups always stay separate events.

With several channels loaded, choose *Apply to all sequentially* to link every
channel with the same parameters. Channels that are already linked are skipped.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   ``r_max`` is in nm (10 nm by default). ``compute_dark_times`` adds the
   ``dark`` column to linked localizations.

   .. code-block:: python

      from picasso import io, postprocess

      locs, info = io.load_locs("movie_locs.hdf5")

      linked, linked_info = postprocess.link(
          locs, info, r_max=10.0, max_dark_time=3
      )
      linked, linked_info = postprocess.compute_dark_times(linked, linked_info)
      print(linked["len"].mean(), linked["dark"].mean())   # frames
      io.save_locs("movie_locs_link.hdf5", linked, linked_info)


.. _render-select-central-frames:

Select central frames localizations
-----------------------------------

Groups localizations into binding events, exactly like *Link localizations*
(same dialog: maximum distance and maximum number of transient dark frames).
Instead of merging each binding event into a single localization, it keeps the
localizations that are not at the borders of the event, i.e., those in the
first and the last frame of each event are discarded, see
`Steen et al., Nature Methods 21, 1755-1762 (2024)
<https://doi.org/10.1038/s41592-024-02374-8>`_, Extended Data Fig. 1f.

The retained localizations of each binding event get the same value in the
``group`` column, one value per event. If the localizations already had a
``group`` column (e.g., after picking or clustering), it is moved to
``group_input``, and only localizations of the same input group are joined
into an event: two nearby localizations from different picks or clusters
always end up in separate events.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   .. code-block:: python

      cores, cores_info = postprocess.select_binding_event_cores(
          locs, info, r_max=10.0, max_dark_time=3, min_n_locs=3
      )


.. _render-align-channels:

Align channels
--------------

Aligns channels to each other when several datasets are loaded; the first
channel stays in place. Choose the ``Method``:

- ``Cross-correlation of images (RCC)``: redundant cross-correlation of the
  rendered images (see :ref:`render-rcc`), 2D only. Chosen if there are no
  picks.
- ``Picked structures``: the centers of mass of the localizations of each
  channel in the picks, e.g., of gold particles or DNA origami, in 2D or 3D.
  Chosen if there are picks.
- ``Displacements between localizations``: for each pair of channels, the
  displacements from every localization of one channel to every localization
  of the other within ``Max. shift (nm)`` are histogrammed. Structures imaged
  in both channels give a peak at the shift between them, which is fitted
  with a 2D Gaussian; unlike RCC, it is not limited by the pixels of rendered
  images. The uncertainty of each shift (standard error, from fitting the
  peak again with the localizations of each region of the field of view left
  out in turn) is saved in the metadata, and the shifts of all pairs are
  combined weighted by their uncertainties. A pair of channels without such
  a peak (no common structures) is left out; if the channels cannot be
  aligned, a message says so. 2D only.

.. _render-align-non-overlapping:

.. rubric:: Localizations outside the overlap

Large shifts can move parts of a channel to where the other channels have no
localizations By default, all localizations are kept. To remove the localizations
outside the region where all aligned channels overlap, set ``Keep
non-overlapping after alignment`` to ``False`` in the ``Render`` section of
the :ref:`user settings <user-settings-file>`. The overlap is the
intersection of the rectangles spanned by the x and y coordinates of each
channel's localizations; z is not considered. If the aligned channels do not
overlap at all, all localizations are kept and a warning is shown.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   ``align`` finds the shifts by RCC (``method="rcc"``, the default), from
   picked localizations (``method="picked"``) or from the displacements
   between the localizations (``method="points"``, see
   ``align_from_points``), like the menu entry; the circle size is the
   diameter. Pass ``keep_non_overlapping=False`` to remove
   the localizations outside the overlap of the aligned channels;
   ``remove_non_overlapping_locs`` does the same for channels aligned
   otherwise, and ``overlap_region`` returns the overlap. The metadata of
   each aligned channel records the shift subtracted from it.

   .. code-block:: python

      aligned, aligned_infos = postprocess.align(
          [locs_ch1, locs_ch2], [info_ch1, info_ch2]
      )  # RCC
      aligned, aligned_infos = postprocess.align(
          [locs_ch1, locs_ch2], [info_ch1, info_ch2],
          method="picked", picks=picks, pick_shape="Circle", pick_size=2 * radius,
      )
      aligned, aligned_infos = postprocess.align(
          [locs_ch1, locs_ch2], [info_ch1, info_ch2],
          method="points", max_shift=500.0,  # nm
      )
      aligned_infos[1][-1]["Shift x uncertainty (nm)"]
      # remove the localizations outside the overlap of the channels and
      # get the shift of each channel (nm)
      aligned, aligned_infos, (shift_x, shift_y) = postprocess.align(
          [locs_ch1, locs_ch2], [info_ch1, info_ch2],
          keep_non_overlapping=False, return_shifts=True,
      )


.. _render-stitch-tiles:

Stitch tiles
------------

Stitches tiles recorded at different stage positions into one dataset. A
large field of view is often imaged as a grid of tiles, all with the same
camera, so the localizations of every tile are in the same camera frame: loaded
together, the tiles lie on top of each other, although neighboring tiles only
share a few microns. Stitching translates each tile to its place and merges
the tiles.

#. Load the tiles (one file per tile and target) and run ``Postprocess`` >
   ``Stitch tiles...``.
#. The table lists the loaded channels with their stage positions (µm), read
   from the Micro-Manager metadata (``XPositionUm`` and ``YPositionUm``) by
   default. If you know the positions, e.g., for data acquired with other
   software, you can enter or correct them in the table. Channels
   recorded at the same stage position, e.g., the targets of an
   Exchange-PAINT experiment, get the same **Tile** number and are aligned
   together. The **Target** number says which channels of different tiles
   are merged into one channel (by default, the n-th channel of each tile).
   Untick **Align** to leave a channel out of the alignment, e.g., a sparse
   target.
#. Choose the **Initial positions**:

   - *Stage positions*: from the metadata. The **Stage orientation** says
     how the stage axes run in the image, see
     :ref:`render-stitch-stage-orientation`; *Automatic* tries all eight
     possibilities and takes the one whose overlaps match best. Moves made
     with the Move tool are undone, i.e., the stage positions alone place
     the tiles.
   - *Current positions*: where the channels are now, e.g., after placing
     them roughly with the :ref:`Move tool <render-move>`. **Use this if the
     files contain no stage positions from Micro-Manager**, see
     :ref:`render-stitch-without-stage-positions`.

#. Click ``OK``. Each pair of overlapping tiles is matched by
   cross-correlating the overlap within the **Search radius** (the stage
   positions are typically off by a few microns) and refined to sub-pixel
   precision by pairing nearest neighbors. The offsets of all pairs are
   combined, and pairs that disagree with the others are dropped.

The tiles are replaced by one stitched channel per target, named
``<first tile>_stitched.hdf5``; save them with ``File`` > ``Save
localizations``. A summary lists the stage orientation found and, for each
pair of overlapping tiles, whether it was used and how well it agrees with
the final positions (residual, nm).

.. _render-stitch-without-stage-positions:

.. rubric:: Without stage positions

If the files contain no stage positions, *Stage positions* cannot be chosen
in the dialog. This happens when the data were not acquired with
Micro-Manager, or when the Micro-Manager metadata were not saved with the
localizations (see the user setting *Save Micro-Manager metadata*).

If you know the stage positions (e.g., from the acquisition software), you
use them rather than relying on the manual pre-alignment. Enter the stage
positions in the **Stage x** and **Stage y** columns of the table (µm). Once every
channel has one, *Stage positions* is chosen and stitching works as with
Micro-Manager data.

Otherwise, the tiles lie on top of each other. Stitching only searches within
the **Search radius** around the current positions, so it cannot find the
tiles' places on its own. Place the tiles by hand first:

#. Select the :ref:`Move tool <render-move>` (:kbd:`G`).
#. In ``Tools settings`` (:kbd:`Ctrl+T`), select the channels of one tile.
   With several targets per tile, select all of them so that they move
   together.
#. Drag the tile to its approximate place next to its neighbors. An accuracy
   of a few microns is enough, as long as it is within the search radius.
   Repeat for every tile except one, which stays where it is.
#. Run ``Postprocess`` > ``Stitch tiles...`` with *Current positions*. Check
   the **Tile** numbers in the table: without stage positions, every channel
   is its own tile, so give the channels of one tile the same number.

.. note::

   Only moves made with the Move tool count as the current positions. Shifts
   applied otherwise, e.g., by ``Apply expression to localizations`` or
   ``Align channels``, are not taken into account.


.. _render-stitch-stage-orientation:

.. rubric:: Stage orientation

The stage reports its position in its own X and Y axes, while the tiles are
placed in the image's x and y axes (x to the right, y down). How the two
relate depends on how the camera is mounted: the image may be mirrored or
rotated by 90° relative to the stage. The orientation tells in which
direction of the image a tile lies whose stage X (or Y) position is larger
than its neighbor's. For example, with *stage X → left, stage Y → up*, of two
tiles side by side the one at the larger stage X is the left one, and of two
tiles above each other the one at the larger stage Y is the upper one.

*Automatic* (the default) tries all eight orientations and takes the one
whose overlaps match best; the summary after stitching shows the one found.
Choose one only if this fails, e.g., when the tiles overlap little or contain
few localizations, and keep it for later data from the same microscope.

.. list-table::
   :header-rows: 1
   :widths: 40 20

   * - Orientation in Render
     - ``picasso stitch --orientation``
   * - stage X → right, stage Y → down
     - ``"x, y"``
   * - stage X → left, stage Y → down
     - ``"-x, y"``
   * - stage X → right, stage Y → up
     - ``"x, -y"``
   * - stage X → left, stage Y → up
     - ``"-x, -y"``
   * - stage X → down, stage Y → right
     - ``"y, x"``
   * - stage X → down, stage Y → left
     - ``"-y, x"``
   * - stage X → up, stage Y → right
     - ``"y, -x"``
   * - stage X → up, stage Y → left
     - ``"-y, -x"``


Options:

- **Correct z offsets** (3D data): each tile is also shifted in z to match
  its neighbors in the overlaps.
- **Cut overlaps at the seams**: each overlap keeps the localizations of only
  the tile whose center is closest, so no molecule is counted twice.
  Otherwise, overlaps contain the localizations of all tiles at double
  density.
- **Offset frames per tile**: the frames of each tile are offset by the
  frames of the tiles acquired before it (in the order of the Micro-Manager
  acquisition times), so frames stay unique.

.. note::

   Stitching assumes that the tiles are only translated relative to each
   other, which holds for one camera at different stage positions. Undrift
   the tiles before stitching.

Also available as the command :ref:`picasso stitch <cmd-stitch>`.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   ``stitch.stitch`` returns one localization table and metadata per target,
   and a report with the tile positions and the pairwise offsets.

   .. code-block:: python

      from picasso import io, stitch

      paths = ["tile1.hdf5", "tile2.hdf5", "tile3.hdf5", "tile4.hdf5"]
      locs, infos = zip(*[io.load_locs(path) for path in paths])
      stitched, stitched_infos, report = stitch.stitch(
          list(locs), list(infos), search_radius_um=10, paths=paths
      )
      io.save_locs("stitched.hdf5", stitched[0], stitched_infos[0])
      print(report["orientation"], report["positions"])


.. _render-combine-locs-in-picks:

Combine localizations in picks
------------------------------

Replaces the localizations of each pick with a single localization. Internally, all localizations of a pick are linked into one event, as in :ref:`render-link-localizations` but without any
distance or dark-time limit.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   The circle size is the diameter.

   .. code-block:: python

      combined, combined_info = postprocess.combine_locs_in_picks(
          locs, info, picks=picks, pick_shape="Circle", pick_size=2 * radius
      )


.. _render-apply-expressions:

Apply expression to localizations
---------------------------------

.. rst-class:: shortcut

Shortcut: :kbd:`Ctrl+A`

This tool allows you to apply expressions to localizations, for example:

- ``x += 100`` will shift all localizations by 100 nm to the right
- ``x += 100; y += 100`` will shift all localizations by 100 nm to the right and 100 nm up.
- ``flip x z`` will exchange the x-axis with y-axis if z localizations are
  present (side projection), similar for ``flip y z``.
- ``spiral r n`` will plot each localization over the time of the movie in a
  spiral with radius r and n number of turns (e.g., to detect repetitive
  binding).

``File > Undo`` (:kbd:`Ctrl+Z`) takes an expression back, see
:ref:`render-undo`.

.. note::

   Using two variables in one statement is not supported (e.g. ``x = y``). To
   filter localizations use Picasso: Filter.

Localizations moved outside the image by an expression are kept: the canvas is
fitted to them as described for the Move tool (see :ref:`render-move`).
Invalid localizations (e.g., NaN or negative localization precision) are
removed.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   Expressions are plain column arithmetic on the DataFrame; ``x``, ``y``
   and ``z`` are all in nm, so a flip is a plain swap.

   .. code-block:: python

      locs["x"] += 100                                     # nm
      locs["y"] += 100
      locs["x"], locs["z"] = locs["z"].copy(), locs["x"].copy()   # flip x z


.. _render-menu-clustering:

Clustering
----------

The ``Clustering`` submenu holds the clustering algorithms, described in
:ref:`render-clustering`.

DBSCAN
~~~~~~

Cluster localizations with the dbscan clustering algorithm, see
:ref:`render-dbscan`.

HDBSCAN
~~~~~~~

Cluster localizations with the hdbscan clustering algorithm, see
:ref:`render-hdbscan`.

SMLM clusterer
~~~~~~~~~~~~~~

Cluster localizations with the custom algorithm designed for SMLM, see
:ref:`render-smlm-clusterer`.

Test clustering
~~~~~~~~~~~~~~~

Checks different clustering parameters on a single pick, see
:ref:`render-test-clusterer`.

.. _render-menu-spt:

Single-particle tracking
------------------------

The ``Single-particle tracking`` submenu links localizations into tracks and
analyzes them, see :doc:`tracking`.

Track particles
~~~~~~~~~~~~~~~

Links the localizations of consecutive frames into tracks by nearest-neighbor
tracking, see :ref:`render-spt-track`.

Analyze tracks (MSD, jump distances)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Measures diffusion coefficients from the mean squared displacement and the
jump distances of a tracked channel, see :ref:`render-spt-analysis`.

Calculate nearest neighbor distances
------------------------------------

Calculates distances to the ``k``-th nearest neighbors between two channels,
see :ref:`render-nearest-neighbor-analysis`.

Coordinate-based colocalization (CBC)
-------------------------------------

Scores the colocalization of each localization of one channel with another
channel, for one pair or all pairs of channels, see :ref:`render-cbc`.

RESI
----

Resolution Enhancement by Sequential Imaging, see :ref:`render-resi`.

Molecular mapping (G5M)
-----------------------

Molecular mapping with G5M, see :ref:`render-g5m`.

.. _render-menu-spatial-statistics:

Spatial statistics
------------------

The ``Spatial statistics`` submenu analyzes how the molecules of one channel
are distributed in space, or how those of two channels are distributed with
respect to each other (see :ref:`render-cross-functions`).

Ripley's H function
~~~~~~~~~~~~~~~~~~~

Shows whether the molecules are clustered, randomly distributed or dispersed,
and on which length scales, in picks, the current view or the whole field of
view, see :ref:`render-ripley-h`.

Radial distribution function (RDF)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The density of neighbors at each distance from a molecule, relative to the
mean density, in picks, the current view or the whole field of view, see
:ref:`render-rdf`.

Nearest neighbor distances (all channels)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The distributions of the first nearest neighbor distances within and between
channels, compared with random simulations, see
:ref:`render-nnd-distributions`.

Density from k nearest neighbors
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The density fitted to the distances to the k nearest neighbors, and whether
the molecules are randomly distributed, see :ref:`render-knn-density`.
