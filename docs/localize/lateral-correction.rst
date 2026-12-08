.. _localize-lateral-corrections:

Lateral Corrections (x, y)
==========================

Two things distort the lateral coordinates of a measurement:

- a cylindrical lens inserted for astigmatic 3D imaging may shift, rotate and stretch the image relative to the unmodified light path;
- chromatic aberration displaces one color channel relative to another.

Both are corrected the same way, by a geometric transform fitted from two bead images (or entered as a matrix, see :ref:`localize-lateral-entering-a-matrix`) and applied to ``x`` / ``y`` after fitting.

.. _localize-lateral-calibrating:

Calibrating a lateral transform
-------------------------------

Open ``Calibration`` > ``Calibrate lateral transform (astigmatism / chromatic)...`` and choose what to correct:

- **Astigmatism (cylindrical lens)** — a reference image of in-focus beads *without* the cylindrical lens, and an image of the same beads *with* it.
- **Chromatic aberration** — an image of in-focus beads in the reference color channel, and an image of the same beads in the channel to be corrected.

The transform is then fitted as follows:

1. Beads are detected with the current ``Box side length`` and ``Min. net gradient`` (use ``Show`` to tune them on either image with a live preview).
2. The beads are refined by a 2D Gaussian fit and matched by mutual nearest neighbor. Every mirror orientation is tried first, so a channel that a second camera mirrors, or one that sits far off, is matched too; images that already overlap keep the unmirrored orientation when both match equally well. A mirror appears as ``mirrored`` in the title of the diagnostic figure, and needs the affine or a more flexible model.
3. A transform mapping the second image onto the reference is fitted by least squares.
4. Bead pairs whose residual is far from the median are dropped and the transform is refitted, so a single mismatched bead cannot warp the result.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   ``fit_lateral_transform`` appends the transform to a calibration
   dictionary: a loaded 3D calibration, or ``{}`` for a standalone file.
   ``transform_type`` is ``"astigmatism"`` or ``"chromatic"``.

   .. code-block:: python

      from picasso import io, localize

      movie_ref, _ = io.load_movie("beads_without_lens.tif")
      movie_target, _ = io.load_movie("beads_with_lens.tif")

      calibration = io.load_calibration("beads_3d_calib.yaml")   # or {}
      calibration, qc = localize.fit_lateral_transform(
          movie_ref, movie_target, calibration=calibration,
          box=7, identification_method=localize.NetGradient(5000), pixelsize=130,
          transform_type="astigmatism", model="affine",
      )
      localize.plot_lateral_calibration(qc, save_path="lateral_check.png")
      io.save_any_calibration("beads_3d_calib.yaml", calibration)


.. _localize-lateral-entering-a-matrix:

Entering a matrix
-----------------

A transform measured with another program can be entered instead of fitted: choose ``Source`` > ``Enter matrix`` in the same dialog. Type or paste an affine (2 × 3 or 3 × 3) or a projective transform (3 × 3); rows are separated by line breaks or ``;``, values by spaces, commas or tabs, and brackets are ignored, so a matrix copied from MATLAB, Python or a text file can be pasted as it is. Programs write the same transform in different conventions, so say how the matrix is meant:

- **Unit** — nm, or camera pixels (converted with ``Camera pixel size``).
- **Direction** — Picasso maps the image to be corrected (target) into the reference. A matrix mapping the reference into the target is inverted.
- **Layout** — column vectors, ``[x' y' 1]ᵀ = M [x y 1]ᵀ`` (Picasso, NumPy, OpenCV), or row vectors, ``[x' y' 1] = [x y 1] M`` (the ``T`` of MATLAB's ``affine2d`` and ``projective2d``).
- **First pixel center** — the coordinate the other program gives the center of the first pixel: 0 in Picasso and Python, 1 in MATLAB's image coordinates, 0.5 where the corner of the image is the origin.

``In Picasso`` shows what the transform does once converted (rotation, scale, shear, shift in nm and whether it mirrors), so a wrong choice is visible before saving; a transform that scales areas by more than a factor of 2 is flagged, which usually means a wrong unit or layout. ``Save`` appends it to the selected calibration file, where it is stored and applied exactly like a fitted one, along with the matrix as entered.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   .. code-block:: python

      from picasso import io, localize

      calibration = localize.lateral_transform_from_matrix(
          "[1.0012 0.0021 0; -0.0019 1.0008 0; 2.31 -1.07 1]",
          calibration={},                  # or a loaded calibration
          transform_type="chromatic",
          unit="px", pixelsize=130,
          layout="row", first_pixel_center=1,   # as MATLAB writes it
      )
      io.save_any_calibration("chromatic.yaml", calibration)

.. _localize-lateral-transform-models:

Transform models
----------------

``Transform model`` chooses how the two frames are related:

**Translation** (2 DOF, at least 1 bead pair)
   A shift in x and y and nothing else. The right choice when the two frames are known to differ only by an offset: with one free parameter per axis it is the least noise-prone of the models, and a rotation or scale it cannot absorb shows up in the residual instead of being fitted away.

**Rigid** (3 DOF, at least 2 bead pairs)
   A rotation and a shift, which keep all distances. For frames that differ in neither scale nor shear, e.g., a camera mounted at a slight angle.

**Affine** (6 DOF, at least 3 bead pairs)
   Translation, rotation, scale and shear. The default, and what a well-aligned optical path does to first order.

**Projective** (8 DOF, at least 4 pairs)
   Adds the perspective (keystone) term that a tilted dichroic or an unequal path length introduces. The residual an affine leaves grows towards the edges of the field, which is exactly what this removes.

**Polynomial2 / Polynomial3** (at least 6 / 10 pairs)
   A smooth warp of that degree that follows genuine field distortion.

   - This is not an optical model, and it extrapolates badly outside the region the beads span, so use it only with many, well-spread beads.
   - Its reverse map is fitted independently rather than inverted algebraically, so round-tripping a coordinate is accurate only to the round-trip RMS reported with the calibration; no fitted coordinate depends on that reverse map.

The stated minima are hard requirements — fitting fails below them — but about three times as many pairs are wanted, otherwise the transform interpolates the noise in the bead positions instead of averaging it out.

.. _localize-lateral-diagnostics:

Checking the result
-------------------

A diagnostic figure is shown and saved next to the calibration as ``<base>_lateral_<type>.png``: overlays before and after the correction, and the mean per-bead cross-correlation before and after, whose peak should sit at the origin once the correction is applied.

After the fit, the bead pairing is drawn in the main window as color-coded identification boxes:

- Load either bead image (the ``Show`` buttons in the calibration dialog) and every detected bead is boxed.
- A bead and the bead it was matched with carry the **same color** in the reference and in the target image, while detections that stayed unmatched are gray.
- Hovering a box says which pair it belongs to.

This is the same reading as the cross-channel link colors used for multichannel data, and it makes a wrong or missing match visible on the data itself.

.. _localize-lateral-storage:

.. _localize-appending-or-loading-separately:

Where the transform is stored
-----------------------------

The transform is stored as one entry of an ordered ``Lateral transforms`` list in the calibration file you select. Both options give the **same coordinates**, so which one to use is a matter of bookkeeping:

- **Appended to a 3D or spline calibration** (recommended): an existing Gaussian 3D calibration (``.yaml``) or spline PSF calibration (``.hdf5``). The correction travels with the calibration it belongs to and is applied automatically whenever that calibration is used to fit, whether the fit is Gaussian astigmatism or cubic spline. There is nothing to load and nothing to forget.
- **A standalone lateral calibration** (``New``, a ``.yaml`` holding only lateral corrections), loaded separately at fit time (see :ref:`localize-lateral-applying` below). This is the only option for 2D data, where there is no 3D calibration to append to.

Corrections accumulate: calibrating both an astigmatism and a chromatic transform into the same file stores them as a list, and they are applied one after another in that order. Re-running a calibration of the same type replaces its entry rather than adding a second copy.

The two options can be combined. With astigmatic 3D fitting, the separately loaded corrections are applied after the z fit, on top of whatever the 3D calibration carries. So a 3D calibration holding the astigmatism correction plus a separately loaded chromatic one applies the astigmatism first and the chromatic second, exactly as if both had been appended to the same file.

.. warning::

   **The same correction is never applied twice.** Applying one twice would shift the coordinates twice, so a duplicate is dropped instead:

   - A file whose transform the loaded 3D or spline calibration already carries is refused at load time.
   - One that slips through as a copy saved under another name is skipped at fit time — the transforms themselves are compared, not the file names.
   - The same correction loaded more than once (the same file picked twice, or a copy of it) is applied once.

   Every correction that *was* applied is named in the saved metadata under ``Lateral corrections applied``.

.. important::

   **Lateral corrections apply to single-channel data only.** The multichannel (global) spline fit is a different mechanism: it fits all channels jointly and registers them itself from the per-channel transforms in its own calibration, so a lateral correction on top of that would be applied twice.

   Picasso therefore refuses to append a lateral transform to a multichannel spline calibration, and ignores loaded lateral corrections when a multichannel fit runs.

.. _localize-lateral-applying:

Loading a separate correction
-----------------------------

.. tab-set::

   .. tab-item:: GUI

      Load the standalone ``.yaml`` through the ``Lateral correction (x, y)`` box in the ``Parameters`` dialog:

      - ``Load correction`` takes one or more files (applied in the order listed);
      - ``Clear`` drops them.

      The setting belongs to the loaded movie, so several movies opened side by side can each carry their own correction.

   .. tab-item:: Command line

      ``picasso localize`` takes ``--affine-calibration <file>`` (repeat the flag to chain several); whichever model the file stores is used as saved. It combines with ``--zc`` the same way the GUI does:

      .. code-block:: bash

         picasso localize movie.tif -zc astig_3d_calib.yaml -ac chromatic.yaml

   .. tab-item:: Python

      ``localize.localize`` takes ``affine_calibration`` alongside ``calibration_3d``, and ``zfit.zfit`` takes ``lateral_transforms`` for localizations that are already fitted. Both accept a calibration dictionary, a list of entries or a path, and both skip (with a ``DuplicateLateralTransformWarning``) a correction the 3D calibration already carries:

      .. code-block:: python

         locs, info = zfit.zfit(
             locs,
             info,
             calibration=z_calibration,
             lateral_transforms="chromatic.yaml",
         )
