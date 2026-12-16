Localize
========

.. figure:: /images/localize.png
   :width: 560px
   :alt: Picasso Localize main window showing a single-molecule movie frame with identified spots marked by boxes
   :class: screenshot only-light

   Picasso Localize with identified spots in a movie frame.

.. figure:: /images/localize-dark.png
   :width: 560px
   :alt: Picasso Localize main window showing a single-molecule movie frame with identified spots marked by boxes
   :class: screenshot only-dark

   Picasso Localize with identified spots in a movie frame.

Localize performs the super-resolution reconstruction of image stacks in two steps:

- **Identification** finds the single-molecule spots in every frame and places a box around each, at a whole-pixel position. By default, spots are found by their net gradient; a B-spline wavelet segmentation is available as an alternative (see :ref:`localize-wavelet`).
- **Fitting** fits a **PSF model** to the pixels in each box, with an independently chosen **optimizer**: least squares (LQ) or maximum likelihood (MLE, Poisson). Every PSF model can be fitted with either optimizer, on the CPU or on the GPU (see :doc:`localize/gpu`). This gives the sub-pixel position of each molecule, its photons, background and localization precision.

Together, the two steps are referred to here as **localization** (``Analyze`` > ``Localize (Identify & Fit)``). The steps can also be run on their own (``Analyze`` > ``Identify`` and ``Analyze`` > ``Fit``), for example to fit loaded identifications.

To get started, open a movie and follow the steps in :ref:`localize-identification`.

.. _localize-psf-models:

PSF models
----------

The following PSF models are implemented:

- **Elliptical Gaussian.** Fits a 2D Gaussian distribution independent widths ``sx`` and ``sy``.
- **Spherical (isotropic) Gaussian.** Fits a single shared width, so ``sx`` and ``sy`` are always equal. The ``ellipticity`` column is not saved for this model. Supports multichannel fitting as well, see :ref:`localize-multichannel-gaussian`.
- **Rotated elliptical Gaussian.** Same as *Elliptical Gaussian*, however, an in-plane rotation angle is also fitted and saved in the ``angle`` column, in degrees.
- **Experimental PSF (cubic spline).** Fits an experimentally measured PSF; a 3D calibration recovers ``z`` directly; see :doc:`localize/spline`. Supports multichannel fitting as well, see :ref:`localize-multichannel-spline`.
- **Overlapping emitters (3D-DAOSTORM).** Fits all emitters of a frame at once, so that emitters closer than about 2 PSF σ are localized separately, with a Gaussian PSF whose σ is fixed for the movie or fitted per emitter, in x and y for astigmatic 3D, or with an experimental PSF from a spline calibration. It finds the spots itself, without the identification step; see :doc:`localize/multi-emitter`.
- **Vectorial PSF (VectorFit).** Fits a vectorial PSF model computed from the optics (numerical aperture, emission wavelength, refractive indices) and aberrations that are either set by hand or estimated from the data, varying over the field of view, with no calibration needed; the 3D model recovers ``z`` directly. Requires the optional VectorFit library, see :doc:`localize/vectorfit`.
- **Phasor (pSMLM).** Not a fit: the position comes from the first Fourier coefficients of each box, with no PSF model and no iterations, at millions of spots per second on the CPU; astigmatic ``z`` comes from a phasor calibration of its own. The published method gives no localization precision, so ``lpx`` and ``lpy`` are Picasso's estimate; see :doc:`localize/phasor`.

In addition, ``Average of ROI`` is available as a non-fitting option that simply sums the intensity of each spot.

Fitting can run on a CUDA-capable GPU (see :doc:`localize/gpu`). The kernels are compiled at run time by Numba, so there is no library to build or install beyond the CUDA runtime (``pip install picassosr[gpu]``), on Windows and Linux alike. When no CUDA GPU is available, the GPU fitting option simply does not appear and Picasso uses the CPU algorithms.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   Identify and fit a movie in one call and save the localizations.
   ``identification_parameters`` holds the identification settings of the
   ``Parameters`` dialog (see :ref:`localize-identification`);
   ``fitting_method`` names the PSF model and the optimizer
   (``gausslq``, ``gaussmle``, ``gausslq-spherical``, ``gaussmle-rotated``,
   ``spline``, ``spline-mle``, ...), with ``-gpu`` appended to fit on the
   GPU.

   .. code-block:: python

      from picasso import io, localize

      movie, info = io.load_movie("movie.tif")
      camera_info = {   # Pixelsize (nm) is required: the localizations are returned in nm
          "Baseline": 100, "Sensitivity": 0.53, "Gain": 1, "Pixelsize": 130
      }

      locs, info = localize.localize(
          movie,
          camera_info=camera_info,
          identification_parameters=localize.IdentificationParameters(
              method=localize.NetGradient(5000), box=7
          ),
          movie_info=info,
          fitting_method="gaussmle",
      )
      io.save_locs("movie_locs.hdf5", locs, info)


.. _localize-file-formats:

Supported file formats
----------------------

Picasso Localize reads the following movie formats:

.. list-table::
   :header-rows: 1
   :widths: 25 25 50

   * - Format
     - Extension
     - Notes
   * - OME-TIFF and plain TIFF image stacks
     - ``.ome.tif``, ``.tif``, ``.tiff``
     - If a movie is split into multiple μManager ``.tif`` files, open only the first one; Picasso detects the remaining files from their file names.
   * - MicroManager "separate image files"
     - folder of ``img_*.tif``
     - One ``img_*.tif`` per frame in a folder; see :ref:`localize-micromanager-folder`.
   * - NDTiffStack
     - ``.tif``
     -
   * - BigTIFF
     - ``.tif``, ``.btf``, ``.tf8``, ``.tf2``
     -
   * - Zeiss LSM
     - ``.lsm``
     -
   * - Zeiss CZI
     - ``.czi``
     - Requires ``pip install picassosr[czi]``, Python ≥ 3.12; available in the one-click installer.
   * - Leica LIF
     - ``.lif``
     - Requires ``pip install picassosr[lif]``, Python ≥ 3.12; available in the one-click installer.
   * - PicoQuant PTU
     - ``.ptu``
     - Confocal scans (photon counting); see the note below. Requires ``pip install picassosr[ptu]``, Python ≥ 3.12; available in the one-click installer.
   * - Raw binary
     - ``.raw``
     - A dialog asks for the file specifications when the file is opened.
   * - Imaris
     - ``.ims``
     - For files with several channels, a dialog asks which channel to load.
   * - Nikon ND2
     - ``.nd2``
     - Either a time series (e.g., SMLM measurement) or a z-stack (e.g., calibration) (``T`` or ``Z`` axis).
   * - MetaMorph STK
     - ``.stk``
     - For consecutive files (e.g. ``name_001.stk``, ``name_002.stk``, …), open the first file of the desired range; all subsequent files with a higher numeric suffix are included automatically.

.. note::

   **TIFF-family files** (``.tif``, ``.tiff``, ``.ome.tif``, ``.btf``, ``.tf8``, ``.tf2``, ``.lsm``) are read via the `tifffile <https://github.com/cgohlke/tifffile>`_ library.

   - **Picasso expects grayscale image stacks with one frame per TIFF page; multi-channel, RGB or tiled whole-slide TIFF variants are not supported.**
   - ImageJ "contiguous stack" files are also read correctly, with every plane detected as a frame. In these files ImageJ stores the whole stack as a single TIFF page followed by all planes' pixel data, as its "Save As > Tiff" does for large stacks (e.g. when re-saving a folder of separate images as one ``.tiff``).

.. note::

   **Zeiss** ``.czi`` **and Leica** ``.lif`` movies are read via the optional `czifile <https://github.com/cgohlke/czifile>`_ and `liffile <https://github.com/cgohlke/liffile>`_ libraries, installed with the ``czi`` / ``lif`` extras (e.g. ``pip install picassosr[czi,lif]``; both require Python ≥ 3.12).

   These files are reduced to a single-channel ``(frames, height, width)`` movie:

   - when a file contains more than one channel, a dialog asks which channel to load;
   - a ``.lif`` file may also contain several acquisitions, in which case the one with the most frames is used.

   To load every channel of a multichannel file at once, see :ref:`localize-opening-channels`.

.. _localize-ptu:

.. note::

   **PicoQuant** ``.ptu`` confocal scans are read via the optional `ptufile <https://github.com/cgohlke/ptufile>`_ library (``ptu`` extra, Python ≥ 3.12). A pixel counts the photons detected in it; when a file is opened, a dialog asks how many scan frames to sum into one frame and for optional microtime gates. Each detector, or detector and gate, is a channel. *View > Show lifetime* colors the pixels by the lifetime of their photons.

   .. dropdown:: Details

      - **Pixels are photons:** the camera parameters are set to baseline 0, sensitivity 1 and EM gain 1, and the pixel size is read from the file. Photons are assigned to pixels with the dwell time of the file header, as in PicoQuant's software; photons detected during the line retrace are left out.
      - **Frame sums:** *Frames to sum* scan frames make one frame, a new sum starting every *Stride* scan frames (default: as many as are summed, so every photon is used once; 1 is a sliding window).
      - **Microtime gates** keep the photons arriving within a range of times after the laser pulse, e.g., one gate per laser of pulsed interleaved excitation (PIE). Drag over the decay histogram in the dialog to add one; the channels are named *Detector 1 gate 1*, *Detector 1 gate 2*, ...
      - **Lifetime display:** a pixel's color is the mean delay of its photons after the maximum of the decay, its brightness the intensity. *View > Lifetime display...* sets the time window, pools neighboring pixels (*Binning*) and sets the fewest photons a colored pixel needs (others stay gray).
      - Only T3 image scans are read, not point or line scans, z-stacks or T2 data. The metadata record ``Frame Sum Window``, ``Frame Sum Stride``, ``Scan Frames``, ``Microtime Gate (ns)``, ``Photon Counting`` and the file header (``PTU Metadata``).

We are open to feature requests regarding support for other file formats, please visit our `GitHub page <https://github.com/jungmannlab/picasso>`_.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   ``io.load_movie`` opens every format in the table, chosen by the file
   extension, and returns the movie with its metadata. Frames are read on
   demand, so large movies open quickly. A ``.raw`` movie needs its
   ``.yaml`` next to it.

   .. code-block:: python

      from picasso import io

      movie, info = io.load_movie("movie.nd2")
      frame = movie[100]      # one frame as a NumPy array
      print(info[0]["Frames"], info[0]["Height"], info[0]["Width"])

   ``.ptu`` scans also take ``frame_sum_window``, ``frame_sum_stride``
   and ``microtime_gates`` (``(start, end)`` in ns):

   .. code-block:: python

      movie, info = io.load_movie("scan.ptu", frame_sum_window=20)


Topics
------

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card:: :octicon:`search;1.5em;sd-mr-1` Identification and fitting
      :link: localize/identification
      :link-type: doc

      Spot identification and fitting, temporal median and Gaussian filters, wavelet identification, ROIs and extra file actions.

   .. grid-item-card:: :octicon:`zap;1.5em;sd-mr-1` GPU fitting
      :link: localize/gpu
      :link-type: doc

      Installing and using GPU fitting, and the CPU worker pool.

   .. grid-item-card:: :octicon:`device-camera;1.5em;sd-mr-1` Camera configuration
      :link: localize/camera
      :link-type: doc

      The camera config file and per-pixel sCMOS camera calibration.

   .. grid-item-card:: :octicon:`stack;1.5em;sd-mr-1` 3D calibration (astigmatism)
      :link: localize/3d-calibration
      :link-type: doc

      Astigmatic z calibration and fitting.

   .. grid-item-card:: :octicon:`graph;1.5em;sd-mr-1` Experimental PSF (cubic spline)
      :link: localize/spline
      :link-type: doc

      Building and checking a spline PSF calibration, fitting with it, and multichannel (e.g. biplane) spline fitting.

   .. grid-item-card:: :octicon:`copy;1.5em;sd-mr-1` Overlapping emitters
      :link: localize/multi-emitter
      :link-type: doc

      Multi-emitter fitting of dense frames: when to use it, its settings and its output.

   .. grid-item-card:: :octicon:`north-star;1.5em;sd-mr-1` Vectorial PSF (VectorFit)
      :link: localize/vectorfit
      :link-type: doc

      The vectorial PSF model and its aberrations, fitting with VectorFit in 2D or 3D, and estimating field-dependent aberrations from the data.

   .. grid-item-card:: :octicon:`rocket;1.5em;sd-mr-1` Phasor localization
      :link: localize/phasor
      :link-type: doc

      Fast, model-free localization from the first Fourier coefficients, its precision estimate and its 3D calibration.

   .. grid-item-card:: :octicon:`git-compare;1.5em;sd-mr-1` Lateral corrections
      :link: localize/lateral-correction
      :link-type: doc

      Correcting ``x`` and ``y`` for the cylindrical lens and for chromatic aberration, in 2D and 3D.

   .. grid-item-card:: :octicon:`columns;1.5em;sd-mr-1` Multichannel fitting
      :link: localize/multichannel
      :link-type: doc

      Joint 2D Gaussian fitting of registered channels, and analyzing each channel on its own.

.. toctree::
   :hidden:

   localize/identification
   localize/gpu
   localize/camera
   localize/3d-calibration
   localize/spline
   localize/multi-emitter
   localize/vectorfit
   localize/phasor
   localize/lateral-correction
   localize/multichannel
