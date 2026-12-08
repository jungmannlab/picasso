.. _render-menu-view:

View Menu
=========

.. _render-menu-display-settings:

Display settings
----------------

.. rst-class:: shortcut

Shortcut: :kbd:`Ctrl+D`

Opens the Display Settings Dialog, see :ref:`render-display-settings`.

.. _render-files:

Files
-----

.. rst-class:: shortcut

Shortcut: :kbd:`Ctrl+F`

Opens the **Datasets** dialog, which lists every loaded channel in a table and
lets you control its title, visibility, color (or colormap), and contrast. The
number on the left of each row is the channel index (1 is the first loaded
channel). A small horizontal gradient next to each channel previews what that
channel will look like at intensity 0 → intensity 1.

To **reorder the channels**, drag a channel's index up or down, or right click
the index and choose ``Move to top``, ``Move up``, ``Move down`` or ``Move to
bottom``. The channel keeps its title, color, contrast and visibility, and
everything that refers to channels by their index follows, e.g., the legend,
the channel lists in the other dialogs and the 3D window.

**Left click** on a channel's checkbox ticks/unticks it, i.e., shows or hides
that channel. **Right click** on a checkbox displays that channel only - it is
ticked and all other channels are unticked at once, which is convenient for
quickly inspecting individual channels in multiplexed data.

Each channel's *Color* dropdown is organized into three sections:

* **Solid colors** — the 14 default named colors (``red``, ``cyan``,
  ``green``, …). You can also type a hexadecimal code such as ``#FF5733``
  directly into the dropdown. Solid colors are rendered as a black → color
  ramp.
* **Built-in colormaps** — one 3-stop *black → color → white* gradient per
  default solid color, named ``<color>_gradient`` (e.g. ``blue_gradient``,
  ``red_gradient``).
* **Custom** — any user-defined colormaps (see
  :ref:`render-custom-colormaps` below). This section only appears once at
  least one custom colormap has been defined.

Channels are blended additively in the final image and clipped to 1.0, so
overlapping high-intensity regions saturate toward the sum of the channel
colors.

.. _render-channel-contrast:

The *Contrast (% of global)* column balances the channels against each other.
Each channel has a lower and an upper contrast limit, set with the two spin
boxes or dragged on the slider between them. The limits are given in percent
of the global contrast window, i.e., of ``Min. density`` and ``Max. density``
in :ref:`Display settings <render-colormap-setting>`: 0% is the minimum and
100% the maximum density. For example, with a global contrast of 0 to 10
localizations per display pixel:

- 0–100% (the default) uses the global contrast, 0 to 10;
- 0–40% brightens the channel, which saturates at 4 already;
- 0–200% dims the channel, which saturates only at 20;
- 10–100% hides the channel's faintest pixels, those below 1.

The global contrast stays in charge: changing ``Min. density`` or ``Max.
density`` moves every channel's window along, so the balance between the
channels is kept. ``Reset contrast`` sets all channels back to 0–100%. The 3D
window (see :ref:`render-3d`) applies the same percentages to its own minimum and
maximum density. Linked windows can share the per-channel contrast, see
:ref:`render-link-settings`. The per-channel contrast is saved in the
``.yaml`` file written with exported images and restored when such a file is
dropped onto Render.

The ``Automatic coloring`` checkbox overrides per-channel selections with
HSV-spaced colors for as long as it's ticked; meanwhile, the color dropdowns
and color pickers are grayed out. ``Save colors`` /
``Load colors`` write / read a one-identifier-per-line ``.txt`` file — any
name from the three dropdown sections (or a hex code) is valid. The colors
are given to the channels in order; extra names in the file are ignored, and
channels beyond the names in the file keep their colors.

.. _render-default-colors:

Newly loaded channels are colored in the order of the *default colors*:
``red``, ``cyan``, ``green``, ``yellow``, and so on, unless you change it.
Click ``Default colors`` > ``Save current colors as default`` to use the
colors of the loaded channels, in their order, for the next channels you load
(also after restarting Picasso); the remaining built-in colors follow. For
example, with three channels colored ``blue``, ``yellow`` and ``magenta``, the
next files you load are blue, yellow, magenta, red, cyan, green, and so on.
``Default colors`` > ``Restore built-in default colors`` goes back to the
original order. The default colors are saved as ``Channel colors`` in the
user settings (see :ref:`user-settings-file`), where you can also edit them.

Tick ``Colorblind-safe colors`` to color the channels in an order that people
with red-green color blindness (protanopia and deuteranopia) can tell apart:
``magenta``, ``green``, ``cyan``, ``blue``, followed by the remaining built-in
colors. Unticking it recolors the loaded channels with the default
colors. Up to four channels stay distinguishable; beyond that, no set of
colors does, so show fewer channels at a time where colors matter. Clicking
``Default colors`` > ``Save current colors as default`` or ``Restore built-in
default colors`` unticks the checkbox so that the new default colors take
effect; the loaded channels keep their colors.

``Background color`` sets the color of pixels without localizations in
multichannel images (black by default). ``Invert colors / white background``
gives multichannel images a white background and inverts the colormap of a
single channel.

The color, contrast and automatic coloring apply only when several
channels are loaded. With a single channel they are grayed out, and a note at
the bottom of the dialog says how the channel is rendered instead:

- Without a ``group`` column and without rendering by property, it is drawn
  with the colormap from :ref:`Display settings <render-colormap-setting>`,
  so the background color does not apply either.
- With a ``group`` column, the groups are colored automatically, all with
  the same intensity.
- When rendering by property (see :ref:`render-coloring`), the localizations
  are colored with the property colormap.

.. _render-custom-colormaps:

Edit custom colormaps
~~~~~~~~~~~~~~~~~~~~~

Opens a small editor where you can create, rename, duplicate, or delete your
own colormaps. Each custom colormap is a list of 2-5 *stops*; each stop has a
position in [0, 1] and an RGB color. Stops are linearly interpolated into the
256-row look-up table (LUT) used at render time.

- Click any of the R / G / B cells to type a value, or **double-click** the
  row to pick the stop color from a standard color dialog.
- Use ``Add stop`` / ``Remove stop`` to grow or shrink the gradient.

.. _render-overlay-image:

Overlay image
-------------

Overlays a PNG or TIFF image (``.png``, ``.tif``, ``.tiff``), e.g., a
widefield or a bright-field image of the same field of view, on the rendered
localizations.

- Grayscale images of any data type (e.g., 8- or 16-bit integers or 32-bit
  floats) and RGB images are supported, with or without an alpha channel; RGB
  images with more than 8 bits per channel are scaled to 8 bits.
- For a multi-page TIFF, e.g., a raw movie, the first page is shown and the
  *Page* box selects another one; the contrast is kept when changing pages.
- Opening the dialog without a loaded image asks for one right away; an image
  can also be dropped onto the Render window.

.. figure:: /images/render-overlay-image.png
   :width: 100%
   :class: screenshot only-light
   :alt: Picasso Render window showing DNA origami localizations over a pixelated gray mean image of the raw movie, next to the Overlay image dialog with the scaling, placement and display settings

   The mean image of the raw movie, overlaid behind the localizations of the
   DNA origami it was localized from.

.. figure:: /images/render-overlay-image-dark.png
   :width: 100%
   :class: screenshot only-dark
   :alt: Picasso Render window showing DNA origami localizations over a pixelated gray mean image of the raw movie, next to the Overlay image dialog with the scaling, placement and display settings

   The mean image of the raw movie, overlaid behind the localizations of the
   DNA origami it was localized from.

.. _render-overlay-placement:

Placement
~~~~~~~~~

The dialog shows the size of the image and the size of the camera chip given
by the localizations' metadata (``Width`` and ``Height`` camera pixels of
``Pixelsize`` nm each), states whether they match, and reports the resulting
size of one image pixel in nm. The image is placed on the camera chip using
one of the following scalings:

* **Fit to camera (keep aspect ratio)** (default) - the largest uniform
  scaling at which the whole image fits on the chip; the image is centered.
  For an image with the chip's size, this places each image pixel onto one
  camera pixel.
* **Stretch to camera** - width and height are scaled independently so that
  the image covers the whole chip. The image is distorted if its aspect ratio
  differs from the chip's.
* **Image pixel size** - each image pixel is scaled to the given pixel size
  (nm); the top left corners of the image and the chip coincide.

In every mode, the image can additionally be shifted by a given distance
(``Shift x/y (nm)``), e.g., to correct a known offset between the cameras.

The placement follows the localization coordinates: a localization at
``x = 0`` lies at the center of the first camera pixel, so the chip spans from
-0.5 to ``Width`` - 0.5 camera pixels, i.e., from -0.5 × ``Pixelsize`` to
(``Width`` - 0.5) × ``Pixelsize`` nm. An image acquired on the same camera
region thus registers with the localizations to the sub-pixel level.

The ``.yaml`` file written with exported images records the placement as
``Overlay shift (x, y; nm)`` and ``Overlay extent (X, Y, Width, Height;
nm)``.

.. _render-overlay-display:

Display
~~~~~~~

Under *Display*, the overlay can be hidden, its opacity is set, and the
blending with the localizations is chosen:

*Additive* (default)
   Sums image and localizations.
*Over localizations*
   Paints the image over the localizations.
*Behind localizations*
   Paints the localizations over the image, so that the image shows where
   there are no localizations and shows through dim ones. A pixel is opaque at
   the maximum contrast and transparent without localizations; in between, its
   opacity is its color's distance from the color of empty pixels relative to
   the color at the maximum contrast, both given by the colormap, the
   background color and whether the background is white.
*Multiply*
   Multiplies the colors of image and localizations, like two overlapping
   prints: white leaves the other layer unchanged, dark colors darken it.

A grayscale image is shown in the chosen color between the minimum and maximum
intensity (by default, the image's full range; *Reset contrast* restores it).
RGB images are shown with their own colors.

.. _render-color-vision-preview:

Color vision preview
--------------------

Shows the image as people with color blindness see it, to check that the
channels of a figure stay apart for them:

*Deuteranopia (red-green)*
   No green-sensitive cones; the most common form.
*Protanopia (red-green)*
   No red-sensitive cones; reds also look darker.
*Tritanopia (blue-yellow)*
   No blue-sensitive cones; rare.

*Normal vision* turns the preview off. The whole window is simulated,
including the legend, picks and other overlays, and a label at the top shows
that the preview is on. The 3D window (see :ref:`render-3d`) follows the same
setting, which can be changed from its ``View`` menu, too. The preview is not
saved: saved and exported images keep their colors, and Render starts with
normal vision.

.. figure:: /images/render-color-vision.png
   :width: 100%
   :class: screenshot only-light
   :alt: Four Render windows showing the same nuclear pore complexes colored by z: with normal vision and with the deuteranopia, protanopia and tritanopia previews, each labeled at the top

   Nuclear pore complexes colored by z with normal vision (top left) and the
   deuteranopia (top right), protanopia (bottom left) and tritanopia (bottom
   right) previews.

.. figure:: /images/render-color-vision-dark.png
   :width: 100%
   :class: screenshot only-dark
   :alt: Four Render windows showing the same nuclear pore complexes colored by z: with normal vision and with the deuteranopia, protanopia and tritanopia previews, each labeled at the top

   Nuclear pore complexes colored by z with normal vision (top left) and the
   deuteranopia (top right), protanopia (bottom left) and tritanopia (bottom
   right) previews.

The simulation shows the complete forms of these deficiencies (Machado,
Oliveira & Fernandes, *IEEE Trans. Vis. Comput. Graph.* 2009), so it marks the
colors that the most affected viewers confuse; people with the milder forms
see more of the difference. Grays are unchanged. To color the multichannel data
so they stay apart, see ``Colorblind-safe colors`` under :ref:`Default colors <render-default-colors>`.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   ``render.simulate_color_vision`` simulates an RGB image, e.g., a saved
   figure; ``render.COLOR_VISION_DEFICIENCIES`` lists the deficiencies.

   .. code-block:: python

      import imageio.v2 as imageio
      from picasso import render

      image = imageio.imread("figure.png")[..., :3]  # drop alpha, if any
      for deficiency in render.COLOR_VISION_DEFICIENCIES:
          simulated = render.simulate_color_vision(image, deficiency)
          imageio.imwrite(f"figure_{deficiency}.png", simulated)

.. _render-fit-image:

Fit image to window
-------------------

.. rst-class:: shortcut

Shortcut: :kbd:`Ctrl+W` or :kbd:`Home`

Fits the reconstructed image to be fully displayed in the window.

.. _render-save-load-fov:

Save/Load FOV
-------------

.. rst-class:: shortcut

Shortcut: :kbd:`Ctrl+Shift+B` (save) and :kbd:`Ctrl+B` (load)

``Save FOV...`` saves the current field of view as a ``.txt`` file
(``<name>_fov.txt`` next to the first channel's file is suggested) and
``Load FOV...`` shows the field of view of such a file, e.g., to come back to
a region or to show the same region of several datasets. These are the
``Save FOV`` and ``Load FOV`` buttons of ``View > Show info...``, see
:ref:`render-info-display` for the file format.

.. _render-slice:

Slice
-----

Shows only the localizations within a range of a property, e.g., to look
through a 3D image layer by layer.

- ``Property`` selects the localization property to slice by: z if the data
  have it, otherwise the frame. Any numeric property that all channels share
  can be chosen, e.g., the photons or the localization precision.
- The range starts with all values. Set it with the two-handle slider, or type
  its ends in ``Min`` and ``Max``. Drag the bar between the handles to move the
  range and keep its width; the main window follows while dragging.
- ``Width`` resizes the range around its center. The arrow buttons move the
  range up or down by its width, i.e., to the next or previous slice.
- The histogram shows the distribution of the property for each channel in
  the channel's color, with the selected range shaded.
- ``Slice Dataset`` (ticked when the dialog opens) renders only the
  localizations in the range in the main window and in the 3D view (see
  :ref:`render-3d-clipping`). The lower end of the range
  is included, the upper end is not, unless it is the largest value. Closing
  the dialog shows all localizations again.
- ``Apply`` removes the localizations outside the range from every channel
  that has the property, e.g., to save only a part of a cell. The range is
  recorded in the metadata as a filter step, as in :doc:`../filter`. *File >
  Undo* takes it back.
- ``Export Slices`` saves consecutive slices of the set width, from the lowest
  value to the largest one, as ``.tif`` images (``<name>_Z000_CH001.tif``,
  ...; for a property other than z, its name replaces the ``Z``), rendered
  with the current display settings. ``Export full image`` saves the whole
  field of view instead of the current view, and ``Export channels separate``
  saves one image per channel.

Until ``Apply`` is clicked, slicing only changes what is rendered; picking,
saving and the analyses use all localizations. Linked windows can share the sliced property and range,
see :ref:`render-link-settings`.

.. figure:: /images/render-slice.png
   :width: 100%
   :class: screenshot only-light
   :alt: Picasso Render window showing a slice of 3D nuclear pore complexes next to the Slicer dialog with the z histogram and the selected range shaded

   A slice in z of 3D nuclear pore complexes; the histogram shows the
   distribution of z with the selected range shaded.

.. figure:: /images/render-slice-dark.png
   :width: 100%
   :class: screenshot only-dark
   :alt: Picasso Render window showing a slice of 3D nuclear pore complexes next to the Slicer dialog with the z histogram and the selected range shaded

   A slice in z of 3D nuclear pore complexes; the histogram shows the
   distribution of z with the selected range shaded.

.. _render-3d-view:

3D view
-------

.. rst-class:: shortcut

Shortcut: :kbd:`Ctrl+Shift+R`

Opens/updates the 3D view, see :doc:`3d`: with a single picked region
of interest it shows that pick, otherwise the current field of view. Requires
localizations with z coordinates.

.. _render-menu-show-info:

Show info
---------

.. rst-class:: shortcut

Shortcut: :kbd:`Ctrl+I`

Shows info for the current dataset. See :ref:`render-show-info`.

.. _render-new-linked-window:

New linked window
-----------------

Opens another, complete Render window with its own channels, for example to
compare channels side by side.

- A dialog asks which of the current window's channels the new window starts
  with. They are taken as they are, including unsaved changes such as
  filtering or drift correction.
- By default both windows share them in memory: filtering, drift correction,
  the Move tool, etc. in either window update both.
- More files can be opened in the new window later; they belong to that window
  only.
- By default the linked windows pan and zoom together; windows of different
  sizes show the same center at the same scale.
- Closing a linked window leaves the others open; closing the first window
  closes all of them.

.. figure:: /images/render-linked.png
   :width: 100%
   :class: screenshot only-light
   :alt: Two linked Picasso Render windows showing the same nuclear pore complexes, the left one in the default colormap, the right one colored by z

   Two linked windows show the same channel: the first one in the default
   colormap, the second one colored by z. They pan and zoom together.

.. figure:: /images/render-linked-dark.png
   :width: 100%
   :class: screenshot only-dark
   :alt: Two linked Picasso Render windows showing the same nuclear pore complexes, the left one in the default colormap, the right one colored by z

   Two linked windows show the same channel: the first one in the default
   colormap, the second one colored by z. They pan and zoom together.

.. _render-link-settings:

Link settings
-------------

Chooses which attributes the linked windows share:

- the localizations of shared channels (switching this off gives each window
  its own copy of them),
- pan, zoom (the nm per screen pixel), and a crosshair marking the cursor
  position of the window the mouse is in,
- the active tool,
- render settings, contrast, per-channel contrast (see
  :ref:`Per-channel contrast <render-channel-contrast>`; a channel takes the contrast of the channel
  of the same file in the other windows), colormap, render by property, scale
  bar, grid, minimap, background and legend,
- the shape and size of new picks, and the picks themselves (each with its
  own shape and size),
- slicing (the sliced property and its range, clipped to each window's
  values).

Channel colors and visibility are never shared.

When an attribute is switched on, the other windows take it from the window
the dialog was opened from; shared localizations, however, apply only to
channels taken into a linked window while the option is on.

The dialog also lists the linked windows and can bring one to the front or
unlink it; an unlinked window keeps copies of the channels it shared. The
choice is saved for the next session.
