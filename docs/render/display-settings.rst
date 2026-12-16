.. _render-dialogs:

Display Settings and Info
=========================

This page describes two dialogs of the ``View`` menu:

- :ref:`Display settings <render-display-settings>` (:kbd:`Ctrl+D`) control
  how the localizations are rendered: zoom, contrast and colormap, render
  method, scale bar and rendering by property.
- :ref:`Info <render-show-info>` (:kbd:`Ctrl+I`) reports on the loaded data:
  the current field of view, the localization precision and NeNA, the FRC
  and decorrelation resolutions and statistics of the picks.

Click the header of a section to collapse or expand it. Picasso remembers
which sections are open, also in the 3D view's display settings, in
``Tools Settings``, so the dialogs keep the layout you set up (``Expanded sections`` in the :ref:`user-settings-file`). The checkbox in the header of ``Scale bar`` and
``Grid`` turns them on or off.

.. _render-display-settings:

Display Settings
----------------

Open via ``View > Display settings...`` (:kbd:`Ctrl+D`). The dialog sets how
the image is rendered and applies every change immediately, to all channels. Linked windows can share
these settings, see :ref:`render-link-settings`. The 3D view has its own dialog, see :ref:`render-3d-display-settings`.

.. figure:: /images/render-display-settings.png
   :width: 360px
   :class: screenshot only-light
   :alt: The Display Settings dialog of Picasso Render with the General, Contrast, Render method and Scale bar sections expanded and the Grid and Render properties sections collapsed

   The ``Display Settings`` dialog, with the ``Grid`` and ``Render
   properties`` sections collapsed.

.. figure:: /images/render-display-settings-dark.png
   :width: 360px
   :class: screenshot only-dark
   :alt: The Display Settings dialog of Picasso Render with the General, Contrast, Render method and Scale bar sections expanded and the Grid and Render properties sections collapsed

   The ``Display Settings`` dialog, with the ``Grid`` and ``Render
   properties`` sections collapsed.

.. _render-display-general:

General
~~~~~~~

Adjust the general display settings.

Display width (µm)
   The width of the region of the sample shown in the window, i.e., the zoom:
   smaller values zoom in. The value follows every zoom in the window; typing
   in a new one zooms to it. Before Picasso 1.0, the zoom was given as a
   factor (``Zoom``, screen pixels per camera pixel).
Display pixel size (nm)
   Set the size of the pixel in the rendered image. Choose ``dynamic`` to
   automatically adjust to current window size when zooming (one rendered
   pixel per screen pixel). A rendered pixel cannot be smaller than a screen
   pixel: without ``dynamic``, a value below one screen pixel at the current
   zoom is raised to that minimum, for example when you zoom out. To render
   finer pixels, zoom in first.
Minimap
   Click ``show minimap`` to display a minimap in the upper left corner to
   see where the current field of view is within the whole image.

.. _render-colormap-setting:

Contrast
~~~~~~~~

``Min. Density`` and ``Max. Density`` set the number of localizations per
display pixel that are mapped onto the lowest and the highest color of the
colormap; they can also be dragged on the slider below them. ``Colormap``
offers over 100 colormaps. The last option, ``Custom``, loads a ``.npy`` file
with a numpy array of shape (256, 4) and values between 0 and 1.

The slider runs from zero to the brightest pixel of the image, or to a higher
``Max. Density`` typed in. Dragging does not change its length, so a finer
range is set by typing a lower ``Max. Density``. Double-clicking the slider
fits it to the brightest pixel (or to ``Max. Density``, if higher) without
changing the contrast; panning or zooming does so, too.

With several channels loaded, the contrast of each channel can be adjusted
relative to this one in ``View > Files...``, see
:ref:`Per-channel contrast <render-channel-contrast>`.

.. _render-contrast-slider:

The same slider can be shown at the bottom of the main window, below the
image, so that the contrast can be dragged without opening the dialog. It
takes the background color of the image (e.g., black, or white with
inverted colors), so it continues the image. Its ``Auto`` button sets the
contrast automatically, as when a file is opened.
It is hidden by default; to show it, set ``contrast_slider: true`` in the
``Render`` section of ``~/.picasso/settings.yaml``, e.g., via
``File > Picasso settings`` (see :ref:`user-settings-file`). The change
applies as soon as the settings are saved. The setting also shows the slider of
the 3D view, see :ref:`3D contrast slider <render-3d-contrast-slider>`.

The selected colormap will be saved when closing render, under ``Colormap`` in
the ``Render`` section of ``~/.picasso/settings.yaml`` (see
:ref:`user-settings-file`), and restored the next time Render starts.

.. note::

   This colormap is used only when a single localization file is loaded
   (without a ``group`` column and without rendering by property, see
   :ref:`render-coloring`). With
   several files, each channel is drawn in its own color or colormap, chosen
   in ``View > Files...`` (see :ref:`render-files`; custom colormaps for
   channels are built there, see :ref:`render-custom-colormaps`). The
   colormap here is then not used.

.. _render-blur:

Render method
~~~~~~~~~~~~~

Select how the localizations are drawn into the image: as a histogram,
blurred with a Gaussian, adaptively binned or triangulated. ``Min. blur (nm)``
sets the smallest Gaussian width the precision-based methods draw. Available
options are:

None
   Each localization adds one count to the display pixel it falls in (a
   histogram).
One-Pixel-Blur
   The histogram blurred with a Gaussian of :math:`\sigma = 1` display pixel
   in x and y.
Global Localization Precision
   Every localization is drawn with the same Gaussian :math:`\sigma` equal to the median precision of
   the whole channel.
Individual Localization Precision
   Each localization is drawn as a Gaussian whose width is its own
   localization precision (``lpx``, ``lpy``).
   Note that this blurs the data a second time by the localization error
   already contained in the positions, which costs a factor of about 1.4 in
   resolution (`Baddeley, Cannell and Soeller, Microscopy and Microanalysis, 2010 <https://doi.org/10.1017/S143192760999122X>`__).
Individual Localization Precision, iso
   As above, with a round Gaussian whose width is the mean of ``lpx`` and
   ``lpy``.
Adaptive Histogram (Quad-Tree)
   The quad-tree adaptive histogram
   (`Baddeley, Cannell and Soeller, Microscopy and Microanalysis, 2010 <https://doi.org/10.1017/S143192760999122X>`__). A bin is split into four while it holds more localizations than the *leaf
   capacity*, so every bin has about the same signal-to-noise ratio whatever
   the local density:

   - Bin counts are Poisson distributed and bins hold between about a quarter
     of the capacity and the capacity, so the mean SNR is the square root of
     half the capacity (the paper's estimate; the dialog shows it).
   - The bin size shows the local sampling: large bins where localizations are
     sparse, small ones where they are dense.
   - Choose the capacity below the number of localizations of the smallest
     structure you want to see; structures with fewer than about half the
     capacity are merged into their surroundings, which suppresses spurious
     detail in undersampled regions.
   - The default of 10 (SNR about 2.2) suits DNA-PAINT data with tens of
     localizations per binding site; the original paper used 5 for STORM data.
   - A bin is never smaller than one display pixel. When zoomed out, a
     display pixel often holds more localizations than the leaf capacity, so
     most bins are single pixels and the image approaches the plain histogram
     (``None`` above).
   - The mode renders on the CPU from the spatial index of each channel (see
     :ref:`files <spatial-index>`), which makes it fast at any zoom.
   - In the 3D view the same method is applied to the projected
     localizations: the tree is rebuilt from the rows in view for every
     orientation (a sort of those rows per frame, so whole large channels
     rotate more slowly than with the other methods; drag previews use a
     subset as usual).
Jittered Triangulation
   The adaptively jittered, averaged Delaunay triangulation
   (`Baddeley, Cannell and Soeller, Microscopy and Microanalysis, 2010 <https://doi.org/10.1017/S143192760999122X>`__). The localizations in view are triangulated and
   every triangle is drawn with an intensity inverse to its area, which is
   linear in the local density:

   - To blur to the local sampling limit, every localization is displaced by a
     random jitter whose width is its mean distance to its neighbors (times the
     **Jitter** factor: 1, the paper's choice, or 0.5 for known periodic
     structures).
   - The images of **Passes** many such triangulations are averaged (25 by
     default).
   - Dense regions therefore keep their resolution while isolated
     localizations are dimmed instead of shown as confident dots, and there is
     no second blur by the localization precision.
   - It is computed on the CPU (the passes in parallel) and quite
     computationally expensive, so it is a mode for zoomed-in views: above
     **Max. localizations in view** (100,000 by default) the histogram is
     rendered instead, and a note below the triangulation settings says how many localizations are in view.
   - While panning and zooming a single unjittered triangulation is previewed
     and the average follows when the mouse pauses.
   - In the 3D view the projected localizations are triangulated for every
     orientation. The limit there is ``Max. localizations`` in the 3D view's
     display settings (copied from the main window when the 3D view opens),
     and it counts all localizations loaded into the 3D view, not only those
     in view (see :ref:`render-3d-display-settings`).

The method selected when Render closes is selected again in the next session
(``Render method`` in the :ref:`user settings <user-settings-file>`).

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   The render methods are the ``blur_method`` of ``render.render``;
   ``min_blur_width`` is in nm.

   .. code-block:: python

      from picasso import io, render

      locs, info = io.load_locs("movie_locs.hdf5")
      n_locs, image = render.render(
          locs, info, disp_px_size=10,
          blur_method="gaussian",       # None, "gaussian", "gaussian_iso", "smooth", "convolve"
          min_blur_width=0.0,
      )


.. _render-scale-bar:

Scale bar
~~~~~~~~~

Tick ``Scale bar`` to show a scale bar of ``Length (nm)``; its settings are
grayed out while it is unticked. ``Automatic length`` keeps it at roughly 1/8
of the window width as you zoom; typing a length switches it off.

The other settings set the look of the scale bar:

- ``Position``: one of the four corners or centered at the top or bottom
  (default ``Bottom right``).
- ``Margin x`` and ``Margin y``: the distance from the nearest side and from
  the top or bottom edge, in screen pixels. The vertical margin includes the
  printed length. The centered positions do not use ``Margin x``.
- ``Thickness`` of the bar, in screen pixels.
- ``Color`` of the bar and its length; ``Auto`` (default) is white on a dark
  and black on a white background.
- ``Background``: the opacity of a box behind the scale bar that keeps it
  readable over bright localizations, black behind a light and white behind
  a dark scale bar. ``None`` (default) draws no box.
- ``Print length`` prints the length of the scale bar, in ``nm``, ``µm`` or,
  with ``Automatic``, in µm from 1 µm on and nm below. ``Label`` places it
  ``Above the bar`` or ``Below the bar``, and ``Font``, ``Font size``,
  ``Bold`` and ``Italic`` set its font. These settings are grayed out while the length is
  not printed.

``Reset`` restores the default look and keeps the length. The look of the
scale bar and ``Print length`` are restored at the next start (``ScaleBar``
in the :ref:`user-settings-file`); each start shows the automatic length and
a hidden scale bar. Exported images show the
scale bar as set here; when it is hidden, ``File > Export current view`` saves
a second image with it (``_scalebar``).

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   ``render.optimal_scalebar_length`` is the rounded length (nm) that
   ``Automatic length`` picks for a view of a given width in nm.

   .. code-block:: python

      from picasso import render

      length_nm = render.optimal_scalebar_length(width_nm=8320)

   ``render.draw_scalebar`` draws a scale bar onto a rendered image (a
   ``QImage``, e.g., from ``render.render_scene``) of the field of view
   ``viewport`` (nm), with the same settings as the dialog;
   ``render.SCALEBAR_POSITIONS`` lists the positions.

   .. code-block:: python

      from PyQt6 import QtGui
      from picasso import render

      image = render.draw_scalebar(
          image,
          viewport=((0, 0), (8320, 8320)),  # (y_min, x_min), (y_max, x_max)
          scalebar_length_nm=1000,
          display_length=True,
          color=QtGui.QColor("white"),
          display_height=6,  # thickness (px)
          margin=(20, 20),  # (x, y) (px)
          text_fontsize=24,
          position="top left",
          label_position="below",
          units="auto",  # "nm", "um" or "auto"
          font_family="Arial",
          bold=True,
          italic=False,
          background_opacity=0.5,
      )

.. _render-grid:

Grid
~~~~

Tick ``Grid`` to draw a reference grid fixed to the data; its settings are
grayed out while it is unticked. ``Show`` draws the ``Full grid`` (default)
or ``Axes only``: an x axis along the bottom and a y axis along the left edge
of the window, with a tick mark at each grid line, like the axes of a plot. The lines sit at whole multiples of ``Spacing (nm)``
in the localizations' coordinates, so they stay in place as you pan and zoom.
``Automatic`` keeps the spacing at roughly 1/10 of the window width, rounded
like the automatic scale bar length; typing a spacing switches it off.

``Draw`` places the grid ``Behind localizations`` (the default): it shows
where there are no localizations and is covered the more, the brighter they
are, so it never dims the data. ``Over localizations`` draws it on top.
``Color`` (``Auto``: white on a dark, black on a light background), ``Line``,
``Width`` and ``Opacity`` set the look of the lines; ``Reset`` restores the
defaults. Lines closer together than 4 screen pixels are not drawn.

``Labels`` (ticked by default) prints the coordinates of the lines along the
top and left edges, in nm, or in µm for a spacing of at least 1 µm or
coordinates beyond 10 µm. They are drawn in the line color, fully opaque and
over the localizations, on a translucent background; ``Label size`` sets their
size. When the labels of neighboring lines would overlap, only every second
(third, ...) line is labeled, counted from the coordinate origin so the labels
stay put as you pan. With ``Axes only``, the labels sit next to the ticks and
the axes are named with their unit, e.g., ``x (µm)``.

The grid is part of ``Export current view``, ``Export complete image`` and
``Export view manually``, and its spacing is saved in the exported ``.yaml``
file. Its settings, except whether it is shown, are saved under ``Grid`` in
the ``Render`` section of ``~/.picasso/settings.yaml`` (see
:ref:`user-settings-file`).

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   .. code-block:: python

      from picasso import render

      grid = render.GridOverlay(
          spacing_nm=500,
          style=render.OverlayStyle(color="gray", opacity=0.5),
          blend="Behind localizations",
          labels=True,                  # print the coordinates
          kind="grid",                  # or "axes" for axes with ticks
      )
      # qimage shows the rendered viewport ((y_min, x_min), (y_max, x_max)) in nm
      qimage = render.draw_grid(qimage, viewport, grid)

.. _render-tracks:

Tracks
~~~~~~

Tick ``Tracks`` to draw the tracks of channels tracked with
``Postprocess > Single-particle tracking > Track particles`` as lines
through their localizations. ``Max. tracks drawn`` limits the number of tracks
drawn in one view, and ``Color``, ``Line``, ``Width`` and ``Opacity`` set the
look of the lines; see :ref:`render-spt-overlay`.

.. _render-properties:

Render properties
~~~~~~~~~~~~~~~~~

Colors the localizations by one of their columns (only for single-channel
data): choose the ``Parameter``, its ``Min.`` and ``Max.``, the number of
``Colors`` and the ``Colormap``, and tick ``Render``. The colormap chosen here is kept
separately from the channel colormap above, under ``Colormap Property`` in the
``Render`` section of ``~/.picasso/settings.yaml`` (default ``gist_rainbow``,
see :ref:`user-settings-file`), and restored the next time a property is
rendered. The help button next to ``Parameter`` lists the columns of the
loaded localizations with what each holds (see
:ref:`Table 1 <files-localization-columns>`).

.. figure:: /images/render-z-color.png
   :width: 500px
   :class: screenshot only-light
   :alt: Picasso Render window showing 3D nuclear pore complexes colored by z with the gist_rainbow colormap, rings in different colors for different heights, and a 200 nm scale bar

   Nuclear pore complexes rendered by the property ``z``: the color shows the
   height of each localization.

.. figure:: /images/render-z-color-dark.png
   :width: 500px
   :class: screenshot only-dark
   :alt: Picasso Render window showing 3D nuclear pore complexes colored by z with the gist_rainbow colormap, rings in different colors for different heights, and a 200 nm scale bar

   Nuclear pore complexes rendered by the property ``z``: the color shows the
   height of each localization.

.. _render-colorbar-format:

Color bar (LUT)
^^^^^^^^^^^^^^^

When rendering by property is active, exporting an image additionally saves
the color bar (LUT) next to it, named after the image with the suffix
``_colorbar`` (e.g., ``locs_view.png`` and ``locs_view_colorbar.png``) - for
instance, to annotate z color-coding in a figure. It displays the colors that
localizations are rendered with, one band per color as set by ``Colors``, and
the property values along the bar.

This applies to ``Export current view``, ``Export complete image`` and
``Export view manually``, as well as to ``Export current view`` in the
3D view. The property, its limits, the number of colors and the
colormap are additionally written to the ``.yaml`` file that accompanies the
exported image.

The color bar is saved as a ``.png`` by default. To save it as a vector
graphic instead - whose bands, ticks and text stay editable in figure
software - set ``Colorbar format`` to ``.svg`` under ``Render`` in
``~/.picasso/settings.yaml`` (also available under File > Picasso settings in
any module):

.. code-block:: yaml

    Render:
      Colorbar format: .svg

The setting applies to the color bar only; the image itself keeps the format
chosen in the save dialog.

.. _render-show-info:

Show Info
---------

Open via ``View > Show info...`` (:kbd:`Ctrl+I`). The dialog reports on the
loaded data, the current view, pick properties and qPAINT.

.. _render-info-display:

Display
~~~~~~~

``Image width`` and ``Image height``
   The size of the image area of the window, in screen pixels.
``View X / Y`` and ``View width / height``
   The top-left corner and the size of the current field of view, in nm.
``Renderer``
   Whether the image is rendered on the GPU (with the GPU's name) or by CPU
   threads.
``Change field of view``
   Opens a dialog to type in the field of view (``X``, ``Y``, ``Width``,
   ``Height`` in nm).
``Save FOV`` and ``Load FOV``
   Save the current field of view to a ``.txt`` file and restore it later,
   e.g., to show the same region of several datasets. The file holds the
   four values ``X``, ``Y``, ``Width``, ``Height`` in nm, one per line, after
   the comment line ``# picasso_format 1.0 (nm)``; a file without that line
   was saved before Picasso 1.0, in camera pixels, and is converted with the
   pixel size of the first channel when it is loaded. A saved ``.txt`` file can also be
   dropped onto the main window.
   Also in the View menu (:kbd:`Ctrl+Shift+B` and :kbd:`Ctrl+B`), see
   :ref:`render-save-load-fov`.

.. _render-info-precision:

Precision and resolution
~~~~~~~~~~~~~~~~~~~~~~~~

With several channels loaded, ``Channel`` chooses the channel whose values
are shown and calculated. Each channel keeps its own results, so switching
back shows them again. ``NeNA`` and the median precision use all
localizations of the channel; ``FRC (FOV)`` and ``Decorrelation (FOV)`` use
those in the current field of view. Each row's ``Calculate`` computes the
value and ``Plot`` shows its curve (calculating it first if needed).

.. _render-nena:

Precision
^^^^^^^^^

``Median localization precision`` shows the mean of the medians of ``lpx``
and ``lpy`` (in nm).

The ``NeNA precision`` row estimates the average localization precision via
the NeNA (nearest neighbor based analysis) approach, and ``Plot`` displays
its fit (`Endesfelder et al., Histochemistry and Cell Biology, 2014
<https://doi.org/10.1007/s00418-014-1192-3>`__). The NeNA value is added to
the metadata of the channel, so it is saved with the localizations.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   NeNA is returned in nm.

   .. code-block:: python

      from picasso import io, postprocess

      locs, info = io.load_locs("movie_locs.hdf5")

      result, nena = postprocess.nena(locs, info)
      print(f"NeNA: {nena:.1f} nm")
      fig = postprocess.plot_nena(result)


.. _render-info-frc:

FRC
^^^

Estimates the resolution by Fourier ring correlation (`Nieuwenhuizen et al.,
Nature Methods, 2013 <https://doi.org/10.1038/nmeth.2448>`__):

- ``Calculate`` in the ``FRC resolution (FOV)`` row first links the
  localizations of the **current field of view** (cropped to a square) into
  binding events (see :ref:`Link <render-link-localizations>`), so that the
  localizations of one binding event do not end up in both halves and
  correlate them. It then splits the binding events randomly into two
  halves, renders an image of each with the bin size (pixel size, see
  below), and correlates them. The
  resolution is where the FRC curve drops below 1/7. Zoom to a region of
  interest first; a large field of view takes long. If the images would be
  larger than 16,384 pixels on a side, Picasso asks whether to go ahead.
- ``Bin size (nm)`` sets the pixel size of the images, for the FRC of the
  field of view and in ROIs. *Auto* (0, the default) uses half the NeNA.
- Localizations that are already linked (with the columns ``len`` and ``n``)
  are used as they are. NeNA needs unlinked localizations, so *Auto* uses
  half their median localization precision instead, which is smaller than
  the NeNA of the unlinked localizations: the same data linked before or
  by the FRC can give a different resolution. Set ``Bin size (nm)`` to
  compare them. *Auto* also uses the median localization precision if the
  NeNA fit fails.
- ``Save FRC images`` also saves the two images as ``_1.tif`` and
  ``_2.tif``.
- ``Plot`` shows the FRC curve.
- Linking removes the repeated localizations within one binding event. The
  Q factor correction for repeated binding events of the same molecule
  (blinking, DNA-PAINT rebinding) is not applied, so the value reported may
  still be optimistic.

``FRC in several ROIs`` (collapsed by default) estimates the uncertainty of
the FRC resolution:

- ``Calculate FRC in ROIs`` places up to ``Number of ROIs`` (30)
  non-overlapping random square ROIs of ``ROI side length (µm)`` (5 µm)
  across the whole image, not only the current field of view. ROIs with fewer
  than ``Min. localizations per ROI`` (1,000) are not used. ROIs whose
  images would be larger than 16,384 pixels on a side are refused, with the
  largest ROI side length that fits.
- Unlinked localizations are linked once, over the whole image, before the
  FRC is calculated in each ROI with the same pixel size, and
  ``FRC resolution, ROIs (nm)`` shows their mean ± standard deviation. The
  review window shows the bin size used.
- ``Review ROIs`` opens a window listing the ROIs with their positions,
  localization counts and resolutions, an overview of where they lie (used:
  green, excluded: gray, selected: red) and the FRC curve of the selected
  ROI. Untick an ROI, e.g., one on a cell edge or background, to exclude it
  from the mean.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   ``frc`` works on one viewport (``((y_min, x_min), (y_max, x_max))`` in
   nm), ``frc_rois`` on random ROIs (``roi_size`` in nm) over the whole
   image. Both link unlinked localizations first: ``r_max`` (nm; ``"auto"``,
   the default, is 3 x the median localization precision) and
   ``max_dark_time`` (frames, 3 by default) set the linking as in
   ``postprocess.link``. ``bin_size`` (nm) sets the pixel size instead of
   half the NeNA, as does ``lp`` (nm, a known NeNA; pixel size
   ``lp / 2``); pass one of them. Images larger than ``max_image_size`` pixels on a side
   (``postprocess.FRC_MAX_IMAGE_SIZE``, 16384, by default; None for no
   limit) raise ``postprocess.FRCImageTooLargeError`` before anything is
   linked or rendered.

   .. code-block:: python

      frc = postprocess.frc(locs, info, viewport=((0, 0), (8320, 8320)))
      print(frc["resolution"], frc["bin_size"])       # nm
      fig = postprocess.plot_frc(frc)

      rois = postprocess.frc_rois(
          locs, info, viewport=((0, 0), (66560, 66560)),   # nm
          n_rois=30, roi_size=5000.0, min_locs=1000,  # roi_size in nm
      )
      print(rois["resolutions"].mean(), rois["resolutions"].std())

      # set the linking explicitly, e.g., for long dark times
      frc = postprocess.frc(
          locs, info, viewport=((0, 0), (8320, 8320)),
          r_max=30.0, max_dark_time=5,  # nm, frames
      )

.. _render-info-decorrelation:

Decorrelation
^^^^^^^^^^^^^

Estimates the resolution by decorrelation analysis (`Descloux et al., Nature
Methods, 2019 <https://doi.org/10.1038/s41592-019-0515-7>`__) from all
localizations at once, unlike the FRC, which splits them in two:

- ``Calculate`` in the ``Decorrelation (FOV)`` row first links the
  localizations of the **current field of view** into binding events, as
  for the :ref:`FRC <render-info-frc>`, and renders them as a bilinear
  histogram (each localization spread on its
  four nearest pixels) and correlates the image with its Fourier transform
  normalized to unit amplitude, low-pass filtered at increasing frequencies.
  The correlation peaks where higher frequencies add more noise than signal;
  repeating it on high-pass filtered images finds the highest frequency with
  signal, the cut-off, whose period is the resolution.
- The result depends on the pixel size: large pixels limit the resolution to
  about twice the pixel size, small pixels leave gaps between sparse
  localizations. With ``Pixel size (nm)`` at ``Scan``, the localizations are
  rendered at pixel sizes from 2 to 64 nm and the smallest resolution is
  reported (`Descloux et al., Communications Biology, 2021
  <https://doi.org/10.1038/s42003-021-02086-1>`__); the pixel size used is shown next to ``Pixel size (nm)``. Pixel
  sizes that give an image larger than 8,192 pixels on a side are skipped, so
  zoom in for the smallest pixel sizes. If the resolution is close to twice
  the smallest pixel size rendered (below three times it), Picasso says that
  it may be limited by the pixel size: smaller pixels may give a better value.
- ``Plot`` shows the decorrelation functions at the pixel
  size of the resolution (without and with high-pass filters, their peaks and
  the cut-off) and the resolution at each pixel size.
- The estimate needs enough localizations: Descloux et al. (2021) found it
  reliable above about 1-4 x 10^4 localizations per µm² of sample; below,
  it improves with more localizations. The plot reports this density, of
  binding events once they are linked.
- Linking removes the repeated localizations within one binding event, which
  correlate and make the resolution appear better than it is. Localizations
  that are already linked are used as they are, and localizations without
  ``frame``, ``lpx`` or ``lpy`` cannot be linked (with a warning). As for
  the FRC, repeated binding events of the same molecule (blinking,
  DNA-PAINT rebinding) are not corrected for, so the value reported may
  still be optimistic.

The same analysis runs from the command line over the whole field of view,
see :ref:`cmd-decorrelation`.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   ``decorrelation`` renders the localizations in a viewport (by default the
   whole field of view) at each pixel size; ``imageprocess.decorrelation``
   analyzes any image.

   .. code-block:: python

      from picasso import imageprocess, postprocess

      result = postprocess.decorrelation(
          locs, info, viewport=((0, 0), (8320, 8320))  # nm
      )
      print(result["resolution"], result["pixel_size"])  # nm
      result["resolutions"]  # at each of result["pixel_sizes"]
      fig = postprocess.plot_decorrelation(result)

      image_result = imageprocess.decorrelation(image, pixel_size=65.0)
      print(image_result["resolution"])  # nm


.. _render-info-fov:

Field of view
~~~~~~~~~~~~~

``No. of localizations in FOV`` shows the number of localizations in the
current field of view.

.. _render-info-picks:

Picks, kinetics and qPAINT
~~~~~~~~~~~~~~~~~~~~~~~~~~

Statistics of the picks and qPAINT (counting binding sites from the binding
kinetics, `Jungmann et al., Nature Methods, 2016
<https://doi.org/10.1038/nmeth.3804>`__). ``Number of picks`` is updated as
you pick. Press ``Calculate info below`` to fill in the mean and standard
deviation over the picks of:

- ``No. of localizations`` and ``No. of events`` (binding events) per pick;
- ``RMSD to COM (nm)``, the root mean square distance of the localizations to
  the pick's center of mass, and ``RMSD in z (nm)`` for 3D data;
- ``Bright time (frames)`` and ``Dark time (frames)``, the mean bright and
  dark times of each pick, fitted to their cumulative distributions;
- ``SBR``, ``Localization drop (%)`` and ``Destroyed sites (%)``, the
  performance of the dye, see :ref:`render-info-dye-performance`.

``Ignore dark times <=`` sets the longest gap (in frames) within one binding
event: localizations separated by at most this many frames are linked into
one event. It is used for all the values above and for the pick properties
saved from the ``File`` menu.

qPAINT:

1. Pick structures with a known number of binding sites, enter it in
   ``No. of units per pick``, press ``Calculate info below`` and then
   ``Calibrate influx``. The ``Influx rate (1/frames)`` (the qPAINT index of
   one binding site) is computed from the pooled dark times:
   :math:`1 / (\bar{\tau}_d \cdot n_\mathrm{units})`. It can also be typed
   in.
2. Pick the structures to count and press ``Calculate info below``.
   ``Number of units`` shows, for each pick, :math:`1 / (\text{influx rate}
   \cdot \tau_d)` with its dark time :math:`\tau_d`, as mean and standard
   deviation over the picks.

``Show fitted binding kinetics`` plots the distributions of the bright and dark
times with their fits, the histogram of the ratios :math:`r` (see below) with
the fitted exponential and the cut-off, and the picked localizations over time.

.. _render-info-dye-performance:

Dye performance: SBR, localization drop and destroyed docking sites
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Three values characterize the dye and the imaging conditions, following `Steen
et al., Nature Methods, 2024 <https://doi.org/10.1038/s41592-024-02374-8>`__.
Pick single docking sites, e.g., on DNA origami, so that each pick holds one
docking site.

- ``SBR``, the signal-to-background ratio: the photons of the fitted PSF within
  one camera pixel around the localization, divided by the background per
  pixel. Only the localizations in the centers of binding events of at least
  three frames are used, since the first and the last frame record only a part
  of a binding (see :ref:`render-select-central-frames`). Mean and standard
  deviation over these localizations. It needs a Gaussian fit (``sx`` and
  ``sy``).
- ``Localization drop (%)``, the decrease of the number of picked
  localizations from the first to the last 20% of the frames, e.g., as the
  docking sites are damaged.
- ``Destroyed sites (%)``, the estimated percentage of docking sites destroyed
  during the measurement. For each pick, :math:`r = t_\mathrm{end} /
  \tau_d` is the time from its last localization to the end of the
  measurement over its mean dark time. An intact docking site keeps binding
  until the end, so :math:`r` follows an exponential distribution with mean
  1; a destroyed one stops binding, so its :math:`r` is large. An exponential
  with mean :math:`\mu` is fitted to the histogram of :math:`r`;
  :math:`\mu` is above 1 if the binding slows down over the measurement. The
  percentage of picks with :math:`r > 4\mu`, minus the 1.83%
  (:math:`e^{-4}`) expected for an exponential distribution, is reported.
  Picks with fewer than three binding events are left out. The mean dark
  time of each pick is fitted to the cumulative distribution of its dark
  times without an amplitude and an offset, as in the paper, so it can differ
  slightly from ``Dark time (frames)``.

``Ignore dark times <=`` also sets the binding events here; Steen et al. link
only localizations in consecutive frames (0).

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   ``dye_performance`` computes all three from the localizations of each
   docking site, e.g., from ``picked_locs``; ``signal_to_background``,
   ``localization_rate_drop`` and ``docking_site_damage`` compute each one.
   The same is available on the command line as ``picasso dye-performance``
   (see :ref:`cmd-dye-performance`).

   .. code-block:: python

      import numpy as np
      from picasso import io, postprocess

      locs, info = io.load_locs("origami_locs.hdf5")
      picks, shape, size = io.load_picks("sites_picks.yaml")
      picked = postprocess.picked_locs(
          locs, info, picks=picks, pick_shape=shape, pick_size=size
      )

      result = postprocess.dye_performance(picked, info)  # max_dark_time=0
      print(np.nanmean(result["sbr"]), result["localization_drop"])
      damage = result["damage"]
      print(damage["fraction_destroyed"], damage["mu"])
      fig = postprocess.plot_docking_site_damage(damage)
      fig = postprocess.plot_localization_rate(result["locs"], info)

Dark times are counted as the number of frames without signal between two
binding events in a pick; see "HDF5 Pick Property Files" in the file format
documentation (:doc:`/files`) for the exact convention.

.. important::

   Since Picasso 0.11.3, dark times are one frame shorter than in earlier
   versions, so influx rates calibrated with earlier versions should be
   recalibrated.
