Settings and Customization
==========================

.. _sound-notifications:

Sound notifications
-------------------
Picasso supports sound notifications for processes running longer than 1
minute (``min_duration`` in the ``Sound_notification`` section of the
:ref:`user settings <user-settings-file>`). In Localize, Render, SPINNA, Average and Simulate, the sound is
selected in ``File > Sound notifications``; the choice applies to all of them.
Sounds added to the folder appear in the menu the next time it is opened.
To stop a sound that is playing, e.g., a long sound file, press ``Esc`` in any
Picasso window or click ``File > Sound notifications > Stop sound``.

- The available files are read from ``~/.picasso/notification_sounds``.
  ``.mp3`` and ``.wav`` files are supported.
- The default sound notification is saved automatically when manually
  changed, under ``filename`` in the ``Sound_notification`` section of
  ``~/.picasso/settings.yaml`` (see :ref:`user-settings-file`); the default is
  no sound (``None``).

.. _custom-notifications:

Custom notifications
~~~~~~~~~~~~~~~~~~~~
To add custom notification sounds, copy the sound files (``.mp3`` or
``.wav``) to ``~/.picasso/notification_sounds`` in your home directory.
Picasso creates the folder the first time it looks for sounds. The location
is the same for every installation type (one-click installer, PyPI or a
cloned repository) and is kept when Picasso is uninstalled or updated.

.. _play-a-minigame:

Play a minigame
---------------
Picasso can offer a short game while a long task runs, e.g., fitting in
Localize or clustering in Render. It is off by default: to switch it on, set
``Offer during long tasks`` to ``True`` in the ``Minigame`` section of the
:ref:`user settings <user-settings-file>` (``File > Picasso settings``); it
applies from the next task on.

The progress display then offers *Play a minigame*: a button in the progress
dialog and, in Localize, in the status bar next to the progress bar. It opens
Serpentine: steer a line with :kbd:`W`, :kbd:`A`, :kbd:`S` and :kbd:`D` or
the arrow keys to the dots; each dot makes it longer and faster, and the game
ends when it runs into a wall or into itself. :kbd:`Space` starts a game and
pauses it, as does switching to another window. The progress of the task
is displayed above the game.

*Customize...* below the field changes how the game looks: the line can be a
plain line, a DNA double helix (with base pairs colored by their bases, if you
like) or a string of beads, and you choose its colors, the color of the dots
and of the field, and whether the head has eyes. The field shows your choice
at once; *OK* keeps it (in the ``Minigame`` section of the user settings),
*Cancel* goes back to the previous look.

.. _progress-turtle:

Turtle on progress bars
-----------------------
A turtle can walk along the progress bars, at the front of the progress;
when a task goes fast, a rabbit hops along instead. It is off by default: to
switch it on, set ``Turtle on progress bars`` to ``True`` in the
:ref:`user settings <user-settings-file>` (``File > Picasso settings``); it
applies from the next progress bar on.

.. _appearance:

Appearance
----------
``File > Appearance...`` in any module sets the look of the Picasso windows:

- **Theme**: *System* (default) is light or dark like the operating system and follows it when it changes; *Light* and *Dark* fix it; *Native* is the platform's own PyQt style, the look of Picasso before version 1.0.
- **Contrast**: *High* shows black text on white (or white on black in the dark theme) and draws the frames of buttons, input fields, check boxes and tables in the color of the text; the accent color is darkened or lightened where needed to stand out. *System* (default) is high when the operating system asks for it (macOS: *Increase contrast* in the Accessibility settings; Windows: a contrast theme) and follows it when it changes; *Normal* never is.
- **Accent color**: the color of selections, checked and default buttons, sliders and focus frames; a preset or any color (*Custom...*).
- **Font size**: the size of the text in percent of the system's (30–300 %). It also enlarges, on screen, the text of the charts (axis and tick labels, titles, legends) and the scale bar, legend and rotation angles on rendered images in Render and its 3D view, and the scale bars of Localize and SPINNA. Saved charts and exported images keep the sizes set in the plot settings and the font size of the scale bar set in its display settings and the usual size of the legend, whatever the font size.
- **Density**: *Compact* reduces the spacing of the controls, e.g., for small laptop screens.
- **Toolbar**: how the toolbars of ``Picasso: Render`` (also its 3D view), ``Picasso: Localize``, ``Picasso: Filter`` and ``Picasso: Average`` show their buttons: *Icons and text* (default), *Icons*, *Text* or *Hidden*. Which actions they hold is set in :ref:`toolbars`.
- **Menus**: *Show icons in menus* (default on) shows the icons next to the actions of the menus.

Changes apply immediately to the module that is open and are saved in the
``Appearance`` section of ``~/.picasso/settings.yaml`` (see
:ref:`user-settings-file`); other modules take them on when they are started
next.

.. figure:: /images/appearance-dialog.png
   :width: 260px
   :class: screenshot only-light
   :alt: Appearance dialog with the Theme, Contrast, Accent color, Font size, Density, Toolbar and Menus settings

   The ``Appearance`` dialog.

.. figure:: /images/appearance-dialog-dark.png
   :width: 260px
   :class: screenshot only-dark
   :alt: Appearance dialog with the Theme, Contrast, Accent color, Font size, Density, Toolbar and Menus settings

   The ``Appearance`` dialog.

The theme does not change the colors of the image content (rendered
localizations, picks); the background and labels of Design's canvas follow
it. Charts (e.g., Filter's histograms, Render's plot windows, Simulate's
previews) are light or dark like the windows unless another theme is chosen in
their plot settings.

.. _toolbars:

Toolbars
--------
The toolbars of ``Picasso: Render`` and its 3D view (see :ref:`render-3d`),
``Picasso: Localize``, ``Picasso: Filter`` and ``Picasso: Average`` hold
actions of the menus, by default the most used ones, e.g., opening and saving,
the tools of Render and identifying and fitting in Localize. They can be dragged by their handle to
any side of the window; the side is remembered for the next start.

*Customize toolbar...* in ``File > Appearance...``, or a right-click on the
toolbar, chooses the buttons. The left side lists the actions of the menus,
grouped by menu, with a search field; the right side lists the toolbar's
buttons from left to right (or top to bottom).

- **Add** (or a double-click) puts the actions selected on the left after the selected button; actions that are on the toolbar already are grayed out.
- **Remove** takes the selected button off the toolbar.
- **Separator** adds a separator after the selected button.
- **Up** and **Down**, or dragging, change the order.
- **Label** gives the selected button a shorter text than its action's, e.g., *RCC* for *Undrift by RCC*; empty for the action's own.
- **Icon** gives it another icon, or *No icon* to show only its label. The
  menus show the chosen icon too.

  *Choose file...* takes an icon of your own: an SVG, or a PNG or ICO with a
  transparent background. Only its shape is used, drawn in the colors of the
  theme like Picasso's icons, so single-color line icons (e.g., from
  `Lucide <https://lucide.dev>`_) fit best. The file is copied to
  ``~/.picasso/icons``; images put in that folder are offered too.
- **Restore Defaults** shows the default buttons again, after asking for confirmation.

*OK* applies the toolbar to every open window of the module and saves it in
the ``Toolbars`` section of ``~/.picasso/settings.yaml`` (see
:ref:`user-settings-file`). Whether the buttons show icons, text or both is
set in :ref:`appearance`.

Plugin actions (see :doc:`plugins`) can be on the toolbar too; a button whose
action is not in the menus, e.g., of a plugin that is disabled, is kept and
shown in italics in the dialog, and returns with its plugin.

.. _keyboard-shortcuts:

Keyboard shortcuts
------------------
Every action in the menus of a Picasso window can have keyboard shortcuts,
also one without a shortcut by default, and an action can have several, e.g.,
both :kbd:`Ctrl+W` and :kbd:`Home` for *Fit image to window* in Render. To
change them, open ``File > Keyboard shortcuts...`` in Render (also its 3D
view), Localize, Filter, Average, Simulate, SPINNA, Design or nanoTRON.

The dialog lists the actions grouped by menu, with their shortcuts; shortcuts
that differ from the defaults are in bold. Besides the menus, **Keyboard
only** lists the actions without a menu entry, i.e., moving and zooming the
view in Render, rotating and zooming in its 3D view and zooming in Localize.

.. figure:: /images/shortcuts-dialog.png
   :width: 420px
   :class: screenshot only-light
   :alt: Keyboard shortcuts dialog of Localize listing the actions of the File menu with their shortcuts, a search field and the editor of the selected action's shortcuts

   The keyboard shortcuts of ``Picasso: Localize``.

.. figure:: /images/shortcuts-dialog-dark.png
   :width: 420px
   :class: screenshot only-dark
   :alt: Keyboard shortcuts dialog of Localize listing the actions of the File menu with their shortcuts, a search field and the editor of the selected action's shortcuts

   The keyboard shortcuts of ``Picasso: Localize``.

The search field finds actions by name or by shortcut, e.g., ``ctrl+e``.

To change the shortcuts of an action, select it in the list. Below the list:

- **Add a shortcut**: click into the field and press the key combination,
  e.g., :kbd:`Ctrl+Shift+K`. It is added to the shortcuts of the action. If
  another action has that shortcut already, Picasso asks whether to move it to
  the selected action, as two actions with the same shortcut block each other.
- **Remove**: select a shortcut of the action and click *Remove*. An action
  can be left without any shortcut.
- **Reset**: gives the selected action its default shortcuts again, which are
  shown below the field.
- **Restore Defaults** gives all actions their default shortcuts, after asking
  for confirmation.

*OK* applies the shortcuts to every open window of the module and saves them
in the ``Shortcuts`` section of ``~/.picasso/settings.yaml`` (see
:ref:`user-settings-file`), so they are used at the next start; *Cancel*
discards the changes. Each module has its own shortcuts, e.g., Render's 3D
view is set separately from Render. The tooltips of the toolbar buttons show
the current shortcuts.

On macOS, :kbd:`Ctrl` in the shortcuts listed in this documentation is
:kbd:`Cmd`; the dialog shows the keys with the symbols of the platform.

Plugin actions (see :doc:`plugins`) can have shortcuts too. The shortcuts of a
plugin that is not loaded are kept and apply once it is back.

.. _accessibility:

Accessibility
-------------
- **Screen readers** (VoiceOver, Narrator, Orca) announce the input fields of
  all Picasso windows by the label next to them, the fields in tables (e.g.,
  ``View > Files`` in Render) by their column, and buttons that show only an
  icon by their tooltip.
- **Color blindness**: ``Colorblind-safe colors`` in Render's ``View > Files``
  colors the channels so that people with red-green color blindness can tell
  them apart (see :ref:`Default colors <render-default-colors>`), and
  ``View > Color vision preview`` shows the image as people with color
  blindness see it (see :ref:`render-color-vision-preview`). Buttons that
  show a state, e.g., a loaded file, carry an icon besides their color.
- **Text size and contrast**: the font size, the light or dark theme and high
  contrast are set in :ref:`appearance`; high contrast also follows macOS's
  *Increase contrast* and Windows' contrast themes.
- **Keyboard**: Render's view is moved with the arrow keys (or :kbd:`W`,
  :kbd:`A`, :kbd:`S`, :kbd:`D`), zoomed with :kbd:`Ctrl` +/- and fitted
  to the window with :kbd:`Home`, see :ref:`render-navigation`. Every
  shortcut can be changed, and actions without one given one, see
  :ref:`keyboard-shortcuts`.

.. _user-settings-file:

User settings file
------------------
Picasso keeps its user settings in ``~/.picasso/settings.yaml``
(``C:\Users\<you>\.picasso\settings.yaml`` on Windows): the last directory
used, the Render colormap, the Localize parameters, the CPU and GPU budgets of
rendering, the sound notification, and so on. Each module owns a section of
the file (``Render``, ``Localize``, ...).

The file can be edited with any text editor or via ``File > Picasso settings``
in any module, and changes apply the next time the setting is read - for most
settings immediately, without restarting Picasso. The search field above the
editor (:kbd:`Ctrl+F`) highlights every occurrence of a text, e.g., a
setting's name; :kbd:`Enter` and :kbd:`Shift+Enter` step through them.

A setting that is missing from the file is written into it with its default
the first time it is needed, so every setting a module uses is visible and
editable in the file; ``Picasso: Render``, for example, writes all of its
``Render`` keys when it starts. Optional keys that are off unless present
(such as ``Render: max_workers``) are the exception.

Every module loads the file, changes its own keys and writes the whole file back, so the file is guarded against mistakes:

- before it is rewritten, the previous version is kept as
  ``settings.yaml.bak``, so the last good version is always at hand;
- a file that cannot be parsed (a stray tab or a misplaced colon is enough) is
  never overwritten silently: a copy is kept as ``settings.yaml.broken``, a
  warning goes to the :ref:`error log <error-log>` and default settings are
  used - ``Picasso: Render`` also tells you so when it starts.

.. tip::

   To get your settings back after a parsing error, fix the YAML in the kept
   ``settings.yaml.broken`` copy and paste it into
   ``File > Picasso settings``, which validates the YAML before saving.

Reference: every key
~~~~~~~~~~~~~~~~~~~~
The tables below list every key Picasso reads from or writes to ``settings.yaml``, grouped by the section (top-level, or a module) that owns it.

Top level
^^^^^^^^^

.. list-table::
   :widths: 22 10 68
   :header-rows: 1

   * - Key
     - Default
     - Description
   * - ``Save metadata in .yaml``
     - ``True``
     - Also write a sidecar ``.yaml`` metadata file next to saved localizations, in addition to the metadata already embedded in the ``.hdf5`` file. See :ref:`files-metadata-settings`.
   * - ``Save Micro-Manager metadata``
     - ``True``
     - Keep the (often large) MicroManager property block when copying a movie's metadata into the localizations fitted from it. See :ref:`files-metadata-settings`.
   * - ``Release memory after idle (min)``
     - ``30``
     - Minutes without input (clicks, keys, scrolling) after which an open module releases the memory it rebuilds on demand - in Render the cached renders and the GPU memory, in Localize the frames cached for the identification preview - and hands freed memory back to the operating system. Render and Filter also move their localizations (200 MB or more) to ``~/.picasso/spill`` and read them back on the next action that needs them, while the rendered image and the rows of Filter's table stay on screen; linked Render windows keep sharing their channels. Nothing closes or changes on screen; the first action afterwards may take a moment longer (e.g., the first render starts the GPU again). A running task, such as clustering, counts as activity. ``0`` never releases memory.
   * - ``Turtle on progress bars``
     - ``False``
     - Whether a turtle walks along the progress bars (a rabbit when the task goes fast). See :ref:`progress-turtle`.
   * - ``ScaleBar``
     - *(last used)*
     - The look of the scale bars of Localize and SPINNA (position, margins, thickness, color, background, unit, label position and font), set with ``View`` > ``Scale bar settings...`` in Localize or the button next to a scale bar in SPINNA. Saved at each change. Render's scale bars have their own settings, see ``ScaleBar`` in the ``Render`` section.

``Sound_notification``
^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :widths: 22 10 68
   :header-rows: 1

   * - Key
     - Default
     - Description
   * - ``filename``
     - ``None`` (no sound)
     - The sound file (from ``~/.picasso/notification_sounds``) played on long-running jobs, e.g., in Localize, Render, SPINNA, Average and Simulate. See :ref:`sound-notifications` above.
   * - ``min_duration``
     - ``60``
     - Minimum duration of a job, in seconds, for its end to play the sound; shorter jobs finish silently. ``0`` plays it after every job.

``Minigame``
^^^^^^^^^^^^

.. list-table::
   :widths: 22 10 68
   :header-rows: 1

   * - Key
     - Default
     - Description
   * - ``Offer during long tasks``
     - ``False``
     - Whether long tasks offer the minigame (*Play a minigame*). See :ref:`play-a-minigame`.
   * - ``Best score``
     - *(unset)*
     - The best score of the minigame so far.
   * - ``Shape``
     - ``Line``
     - How the line looks: ``Line``, ``Double helix`` or ``Beads``. Set with *Customize...* in the game, as are the keys below.
   * - ``Line color``
     - ``Auto``
     - Color of the line, e.g., ``#FF0000``; ``Auto`` is the accent color of the :ref:`theme <appearance>`.
   * - ``Second color``
     - ``Auto``
     - Color of the second strand of the double helix and of every other bead; ``Auto`` is a lighter line color.
   * - ``Dot color``
     - ``#FFC460``
     - Color of the dots.
   * - ``Field color``
     - ``#1A1F28``
     - Color of the field.
   * - ``Colored base pairs``
     - ``True``
     - Whether the base pairs of the double helix are colored by their bases (A, T, G, C).
   * - ``Eyes``
     - ``True``
     - Whether the head of the line has eyes.

``Appearance``
^^^^^^^^^^^^^^

.. list-table::
   :widths: 22 10 68
   :header-rows: 1

   * - Key
     - Default
     - Description
   * - ``mode``
     - ``System``
     - Theme of the windows: ``System``, ``Light``, ``Dark`` or ``Native``. See :ref:`appearance`.
   * - ``accent``
     - ``#2A78D6``
     - Accent color as a hexadecimal code.
   * - ``font_scale``
     - ``100``
     - Font size in percent of the system's, 30 to 300.
   * - ``density``
     - ``Comfortable``
     - Spacing of the controls: ``Comfortable`` or ``Compact``.
   * - ``toolbar``
     - ``Icons and text``
     - Buttons of the toolbars of Render (also its 3D view), Localize, Filter and Average: ``Icons``, ``Icons and text``, ``Text`` or ``Hidden``.
   * - ``menu_icons``
     - ``True``
     - Show the icons of the actions in the menus.

``Toolbars``
^^^^^^^^^^^^

.. list-table::
   :widths: 22 10 68
   :header-rows: 1

   * - Key
     - Default
     - Description
   * - ``Render toolbar``, ``Render 3D toolbar``, ``Localize toolbar``, ``Filter toolbar``, ``Average toolbar``
     - not set (the default buttons, on top)
     - The toolbar of the module (see :ref:`toolbars`), with the keys:

       - ``items``: the buttons from left to right, as the paths of the menu
         actions, e.g., ``File > Open``, and ``---`` for a separator;
       - ``labels`` and ``icons``: the custom label and icon of a button by
         its path; an icon is the name of one of Picasso's,
         ``user:<file name without extension>`` for one in
         ``~/.picasso/icons``, or ``none``;
       - ``area``: the side of the window, ``Top``, ``Bottom``, ``Left`` or
         ``Right``.

``Shortcuts``
^^^^^^^^^^^^^

.. list-table::
   :widths: 22 10 68
   :header-rows: 1

   * - Key
     - Default
     - Description
   * - ``Render``, ``Render 3D``, ``Localize``, ``Filter``, ``Average``,
       ``Simulate``, ``SPINNA``, ``Design``, ``nanoTRON``
     - not set (the default shortcuts)
     - The keyboard shortcuts of the module that differ from the defaults
       (see :ref:`keyboard-shortcuts`), by the path of the action, e.g.,
       ``File > Open`` or ``Keyboard only > Move left``: a list of key
       combinations, e.g., ``[Ctrl+O, F2]`` (``Ctrl`` is :kbd:`Cmd` on
       macOS), or ``[]`` for no shortcut.

``Render``
^^^^^^^^^^

.. list-table::
   :widths: 22 10 68
   :header-rows: 1

   * - Key
     - Default
     - Description
   * - ``Colormap``
     - ``magma`` (GUI), ``viridis`` (command line)
     - The last colormap selected for the loaded channels, restored on the next Render session or ``picasso render`` run. See :ref:`render-colormap-setting`.
   * - ``Colormap Property``
     - ``gist_rainbow``
     - The colormap used when rendering by property. Kept separately from ``Colormap`` above.
   * - ``Render method``
     - ``convolve``
     - The render method selected when Render was closed last, restored on the next session: ``none``, ``smooth``, ``convolve``, ``gaussian``, ``gaussian_iso``, ``quadtree`` or ``triangulation`` (the methods of :ref:`render-blur`, in order).
   * - ``CustomColormaps``
     - *(none)*
     - User-defined colormaps created with the custom colormap editor, keyed by name; each is a list of color stops. See :ref:`render-colormap-setting`.
   * - ``Channel colors``
     - ``red``, ``cyan``, ``green``, … (the 14 solid colors)
     - Colors given to newly loaded channels, in order: names, hexadecimal codes or colormaps from the *Color* dropdown of ``View > Files``. Channels beyond the list get the remaining built-in colors. See :ref:`Default colors <render-default-colors>`.
   * - ``Colorblind-safe colors``
     - ``False``
     - Color the channels in an order that people with red-green color blindness can tell apart, instead of ``Channel colors``. See :ref:`Default colors <render-default-colors>`.
   * - ``PWD``
     - *(last used)*
     - Remembered last value: the directory used in Render's file dialogs.
   * - ``contrast_slider``
     - ``False``
     - Show the contrast slider at the bottom of the main window, below the image. See :ref:`Contrast slider <render-contrast-slider>`.
   * - ``Keep non-overlapping after alignment``
     - ``True``
     - Keep all localizations after ``Postprocess > Align channels``. ``False`` removes the localizations outside the region where all aligned channels overlap. See :ref:`render-align-non-overlapping`.
   * - ``Confirm removing all localizations``
     - ``False``
     - ``True`` asks for confirmation before ``File > Remove all localizations``. Ticking *Don't ask again* in the question sets it to ``False``. See :ref:`render-remove-all-localizations`.
   * - ``Dropped localizations warning (%)``
     - ``5``
     - Render warns when it drops localizations while loading a file (missing or infinite values, outside the field of view or negative values) only if more than this percentage of the file's localizations was dropped. ``0`` warns whenever a localization is dropped.
   * - ``Show Ctrl+Z notice``
     - ``True``
     - Pressing :kbd:`Ctrl+Z` in Render shows a notice that tells that it undoes the last step rather than selecting the Zoom tool (now :kbd:`Z`), as before Picasso 1.0, and asks whether to undo the step or select the Zoom tool. Ticking *Don't show again* in the notice sets it to ``False``. The notice is shown only for :kbd:`Ctrl+Z` itself, not for other shortcuts given to ``File > Undo``, and no longer once :kbd:`Ctrl+Z` is taken from ``File > Undo`` in :ref:`keyboard-shortcuts`, e.g., to give it back to the Zoom tool.
   * - ``Colorbar format``
     - ``.png``
     - Format of the exported colorbar/LUT image next to a "render by property" export - ``.png`` or ``.svg``. See :ref:`render-colorbar-format`.
   * - ``ToolStyles``
     - *(last used)*
     - Remembered last value: the appearance of the picks, the Measure tool and the Move tool's shift label, set in Render's ``Tools > Tools Settings``. Saved when Render is closed.
   * - ``Grid``
     - *(last used)*
     - Remembered last value: the grid of the main window (spacing, automatic spacing, drawn behind or over the localizations, labels, line and label appearance), not whether it is shown. Saved when Render is closed. See :ref:`render-grid`.
   * - ``Grid3D``
     - *(last used)*
     - Remembered last value: the grid of the 3D view, as ``Grid`` plus its planes and position. See :ref:`render-3d-grid`.
   * - ``ScaleBar``
     - *(last used)*
     - Remembered last value: the scale bar of the main window (printed length, position, margins, thickness, color, background, unit, label position and font, bold, italic), not whether it is shown or its length, which is automatic at each start. Saved when Render is closed. See :ref:`render-scale-bar`.
   * - ``ScaleBar3D``
     - *(last used)*
     - Remembered last value: the scale bar of the 3D view, as ``ScaleBar``.
   * - ``Tracks``
     - *(last used)*
     - Remembered last value: the maximum number of tracks drawn and the look of the lines of single-particle tracks (``Display Settings > Tracks``), not whether they are shown. See :ref:`render-spt-overlay`.
   * - ``SPT``
     - *(last used)*
     - Remembered last values of the single-particle tracking dialogs: max. jump, max. gap, min. track length, frame time, MSD lags and fit points, localization error and the max. jump correction. See :ref:`render-spt`.
   * - ``Expanded sections``
     - all expanded, except *FRC in several ROIs* and the tools' *Appearance*
     - Which sections of ``Display Settings``, ``3D Display Settings`` (the 3D window's), ``Info``, ``Tools Settings`` and ``Track analysis`` are expanded (``true``) or collapsed (``false``), keyed by the dialog and the section title. Saved whenever a section is expanded or collapsed by clicking its header.
   * - ``cpu_utilization``
     - ``0.5``
     - Fraction of CPU cores rendering's worker pool may use. See :ref:`render-cpu-usage`.
   * - ``max_workers``
     - *(unset = no cap)*
     - Absolute cap on rendering worker threads, overriding ``cpu_utilization``. See :ref:`render-cpu-usage`.
   * - ``interaction_subsample``
     - ``auto``
     - Target number of localizations rendered during live pan/zoom previews. See :ref:`render-cpu-usage`.
   * - ``max_blur_width``
     - ``100`` (nm)
     - Localizations whose precision (``lpx``/``lpy``) exceeds this are skipped by the per-localization render methods. See :ref:`render-cpu-usage`.
   * - ``gpu: enabled``
     - ``auto``
     - Whether/when rendering uses the GPU backend - ``auto``, ``on`` or ``off``. See :ref:`render-gpu-rendering`.
   * - ``gpu: adapter``
     - ``high-performance``
     - Which GPU to use on a computer with several. See :ref:`render-gpu-rendering`.
   * - ``gpu: vram_budget_mb``
     - ``8192``
     - GPU memory budget (MB) for resident localization uploads; ``0`` removes the cap. See :ref:`render-gpu-rendering`.

``Localize``
^^^^^^^^^^^^

.. list-table::
   :widths: 22 10 68
   :header-rows: 1

   * - Key
     - Default
     - Description
   * - ``contrast_slider``
     - ``True``
     - Show the contrast slider at the bottom of the window, below the frame slider. See :ref:`localize-identification`.
   * - ``cpu_utilization``
     - ``0.8``
     - Fraction of CPU cores used by the spot identification/fitting worker pool. See :ref:`localize-cpu-fitting`.
   * - ``PWD``
     - *(last used)*
     - Remembered last value: the directory used in Localize's file dialogs.
   * - ``box_size``
     - *(last used)*
     - Remembered last value: the ``Box side length`` in the ``Parameters`` dialog.
   * - ``gradient``
     - *(last used)*
     - Remembered last value: the ``Min. net gradient`` in the ``Parameters`` dialog.
   * - ``temporal_median``
     - *(last used)*
     - Remembered last value: the temporal median filter window.
   * - ``temporal_median_on``
     - *(last used)*
     - Remembered last value: whether the temporal median filter was ticked.
   * - ``gaussian_filter_sigma``
     - *(last used)*
     - Remembered last value: the Gaussian pre-filter sigma.
   * - ``edge_spots``
     - *(last used)*
     - Remembered last value: whether ``Identify spots at the frame edge`` was ticked. See :ref:`localize-edge-spots`.
   * - ``identification_method``
     - *(last used)*
     - Remembered last value: the identification ``Method`` (net gradient or B-spline wavelet).
   * - ``wavelet_threshold``
     - *(last used)*
     - Remembered last value: the ``Wavelet threshold``. See :ref:`localize-wavelet`.
   * - ``wavelet_noise``
     - *(last used)*
     - Remembered last value: the wavelet ``Noise estimate``.
   * - ``wavelet_min_area``
     - *(last used)*
     - Remembered last value: the wavelet ``Min. region area``.
   * - ``fit_model``
     - *(last used)*
     - Remembered last value: the PSF fit **Model**.
   * - ``fit_optimizer``
     - *(last used)*
     - Remembered last value: the fit **Optimizer** (least squares / MLE).
   * - ``fit_mode``
     - *(last used)*
     - Remembered last value: the **Fit mode** selection.
   * - ``magnification_calculator``
     - *(last used)*
     - Remembered last values of the dialog behind ``Calculate...`` next to the ``Magnification factor``: ``na``, ``n_immersion``, ``n_sample``, ``wavelength`` (nm), ``depth`` (nm) and ``near_surface`` (``midpoint`` or ``full-aperture``). See :ref:`localize-magnification-factor`.
   * - ``Columns to save``
     - *(all columns)*
     - Which localization columns are ticked in ``File`` > ``Select columns to save...`` when saving fit results.
   * - ``Expanded sections``
     - all expanded
     - Which sections of the ``Parameters`` dialog are expanded (``true``) or collapsed (``false``), keyed by the section title. Saved whenever a section is expanded or collapsed by clicking its header.
   * - ``Save aberration plot``
     - ``True``
     - Whether a fit that estimated the field-dependent aberrations (VectorFit) saves a figure of them next to the localizations, ``<movie>_aberrations.png``. See :ref:`localize-vectorfit-estimate`.
   * - ``Print scale bar length``
     - ``True``
     - Whether the length of the scale bar (``View`` > ``Show scale bar``) is printed, set in ``View`` > ``Scale bar settings...``. Its look is ``ScaleBar`` at the top level.

``Filter``
^^^^^^^^^^

.. list-table::
   :widths: 22 10 68
   :header-rows: 1

   * - Key
     - Default
     - Description
   * - ``PWD``
     - *(last used)*
     - Remembered last value: the directory used in Filter's file dialogs.

``SPINNA``
^^^^^^^^^^

.. list-table::
   :widths: 22 10 68
   :header-rows: 1

   * - Key
     - Default
     - Description
   * - ``PWD``
     - current working directory
     - Remembered last value: the directory used in SPINNA's file dialogs.
   * - ``Fitting mode``
     - *(last used)*
     - The fitting method (``bayesian``, ``coarse to fine`` or ``brute force``) chosen in the "Optional settings" dialog. See :doc:`spinna`.
   * - ``NND fonts``
     - *(widget defaults)*
     - Font family and size for the title, axis labels and ticks of the NND plot, set in *Plot settings*. See :doc:`spinna`.
   * - ``Print scale bar length (mask)``
     - ``True``
     - Whether the length of the scale bar of the mask preview is printed, set with the button next to its length. Its look is ``ScaleBar`` at the top level.
   * - ``Print scale bar length (structures)``
     - ``False``
     - Whether the length of the scale bar of the structure preview is printed, set with the button next to *Show scale bar*.

``Updates``
^^^^^^^^^^^
Written and read only by the update-notification feature, not by any module's own GUI. Picasso checks for a new version at most once a day, also when a check fails, e.g., without an internet connection. The same check tells about updates of installed plugins (see :ref:`plugins-registry`); which plugins are notified and the plugin versions skipped are stored with the installed plugins, not here.

.. list-table::
   :widths: 22 10 68
   :header-rows: 1

   * - Key
     - Default
     - Description
   * - ``Last update check``
     - *(unset)*
     - Timestamp (ISO format) of the last update check; a new check is due again 24 hours after it.
   * - ``Skipped version``
     - *(unset)*
     - A release version the user chose "skip this version" for; suppresses notifications for that version only.
   * - ``Snoozed until``
     - *(unset)*
     - Timestamp (ISO format) until which "remind me later" suppresses notifications.
   * - ``Disabled``
     - ``False``
     - Update checks are switched off entirely, e.g., for batch jobs on a computing cluster.
   * - ``Installing``
     - *(unset)*
     - The version that *Install Now* closed Picasso to install (one-click installers); at the next start, Picasso removes it and tells if that version is not the one running. See :ref:`faq-update`.
