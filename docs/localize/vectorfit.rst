.. _localize-vectorfit:

Vectorial PSF (VectorFit)
=========================

Picasso can fit a **vectorial PSF model** to every spot with the VectorFit library. The model is computed from the optics of the microscope, so no bead calibration is needed, and its 3D variant recovers ``z`` directly.

VectorFit is described in `Droste et al., Optica, 2025 <https://doi.org/10.1364/OPTICA.560721>`_. That work also estimates field-dependent aberrations from the single-molecule data itself, which Picasso can do as well (see :ref:`localize-vectorfit-estimate`); otherwise it uses the aberrations you set (see below).

Theory
------

**Vectorial model.** At high numerical aperture, the scalar (and Gaussian) approximations of the PSF break down: the polarization of the emitted light and the refraction at the interfaces between sample medium, cover slip and immersion fluid shape the spot. The vectorial model propagates the field of the emitter, a freely rotating dipole, through the objective's pupil and images it onto the camera. It depends on:

- the numerical aperture and the emission wavelength,
- the refractive indices of the medium, the cover slip and the immersion fluid, and that of the immersion fluid the objective is designed for (the *nominal* immersion index, the same as the immersion fluid's unless the objective is used with another fluid),
- the camera pixel size and the fit box size,
- the aberrations of the system, described in the pupil by Zernike modes.

Because the refractive-index mismatch is part of the model, the fitted ``z`` needs no magnification factor.

**Aberrations.** Five primary aberrations can be added to the pupil, all in nm and 0 by default:

.. list-table::
   :header-rows: 1
   :widths: 40 20

   * - Aberration
     - Zernike mode
   * - Vertical astigmatism
     - Z\ :sub:`2`\ :sup:`2`
   * - Oblique astigmatism
     - Z\ :sub:`2`\ :sup:`−2`
   * - Horizontal coma
     - Z\ :sub:`3`\ :sup:`1`
   * - Vertical coma
     - Z\ :sub:`3`\ :sup:`−1`
   * - Spherical aberration
     - Z\ :sub:`4`\ :sup:`0`

By default they are **fixed**: the same for every spot across the field of view, and not fitted. Alternatively, they can be estimated from the data, varying over the field of view (see :ref:`localize-vectorfit-estimate`).

**Fit.** Each spot is fitted by maximum likelihood under Poisson noise, with Levenberg-Marquardt iterations started from a phasor-based estimate of the position. The *2D* model fits ``x``, ``y``, photons and background; the *3D* model fits ``z`` as well, within ±1000 nm of the focal plane. The localization precisions (``lpx``, ``lpy``, ``lpz``, ``photons_unc``, ``bg_unc``) are the Cramér-Rao lower bounds at the fitted parameters.

Fitting with VectorFit
----------------------

VectorFit runs on the CPU and is an optional dependency:

.. code-block:: bash

   pip install picassosr[vectorfit]

Picasso needs VectorFit 0.5.0 or newer. VectorFit is available for **Windows and Linux** (x86-64) only, not for macOS. The Windows one-click installers include it, the standard edition its CPU build and the CUDA12 edition its GPU build, so nothing needs to be installed there.

.. _localize-vectorfit-gpu:

**On the GPU.** VectorFit's GPU build fits on an NVIDIA GPU:

.. code-block:: bash

   pip install picassosr[vectorfit-gpu]

The GPU build (vectorfit-py-cu12) is built with CUDA 12 and brings its own CUDA runtime, so it needs an NVIDIA driver of version **525 or newer** (any driver that supports CUDA 12 or 13) and a GPU of compute capability **6.0** (Pascal, e.g., GTX 10xx) or higher. On GPUs newer than the Ampere and Ada generations (compute capability 9.0 and higher: Hopper, Blackwell), the driver compiles VectorFit's GPU code for the GPU, which needs a driver that supports CUDA 12.5 or newer (version 555 or newer). ``nvidia-smi`` shows the driver version, the highest CUDA version it supports and the compute capability, see :ref:`Does my PC support the CUDA12 build? <installation-check-cuda>`.


Both builds install the same Python module, so install **one or the other**: with both installed, the one installed last is used, and uninstalling either one removes the other's files too. To switch from the CPU build to the GPU build, uninstall both, then install the GPU build:

.. code-block:: bash

   pip uninstall vectorfit-py vectorfit-py-cu12
   pip install vectorfit-py-cu12

Picasso checks the driver and the GPU before fitting, because VectorFit's GPU build crashes Picasso, rather than reporting an error, when they do not suit it. If a requirement is not met, **Use GPU** stays disabled for VectorFit (its tooltip says why), and ``--fit-method vectorfit-gpu`` and ``fitting_method="vectorfit-gpu"`` stop with an error. The CPU fit still works with the GPU build installed, but only with an NVIDIA driver: without one, the GPU build cannot be loaded at all. If you have no NVIDIA GPU, install the CPU build (``picassosr[vectorfit]``) instead: it is also a much smaller download (about 3 MB instead of 25–55 MB). The GPU fit runs VectorFit's ``gpu-lowaccuracy`` mode, with the Fourier transforms of the PSF model in single precision, as VectorFit's authors recommend. The device is saved in the metadata as ``VectorFit device``.

1. Identify the spots as usual (see :ref:`localize-identification`). The **box size** must be one VectorFit supports: an odd size from 5 to 21, or 27.
2. Make sure the **pixel size** of the camera is right: the model is computed in nm.
3. Open ``Analyze`` > ``Parameters`` and set **Model** to ``Vectorial PSF (VectorFit)``; it is listed only where VectorFit is installed. There is no optimizer to choose. Tick **Use GPU** to fit on the GPU (see above).
4. In the **Vectorial PSF (VectorFit)** box, set the **Fit model** (``2D`` or ``3D``), the emission wavelength, the NA and the three refractive indices of your setup. If the objective is used with another immersion fluid than the one it is designed for (e.g. an oil objective with water), set the index of the fluid it is designed for as **Refractive index immersion (nominal)**; by default it is the same as the immersion fluid's.
5. Choose how the aberrations are set with **Aberrations**: ``Define aberrations manually`` (below) or ``Estimate field-dependent aberrations`` (see :ref:`localize-vectorfit-estimate`), which shows the settings of the estimation instead of the aberrations. When defining them manually, set the aberrations you know. For 3D imaging with a cylindrical lens, enter its astigmatism. The ``3D`` fit model can only be selected once the vertical or oblique astigmatism or the spherical aberration is set: an aberration-free PSF is symmetric about focus, so ``z`` above and below focus cannot be told apart. Coma alone does not help, as it only mirrors the spot sideways. The command line and the Python API stop with an error if ``3D`` is asked for without one of these aberrations. When the aberrations are estimated from the data, ``3D`` needs none of them.
6. Run ``Analyze`` > ``Localize (Identify & Fit)`` (or ``Fit`` for already-identified spots).

**Orientation of z.** For the ``3D`` model, tick **Mirror z after fitting** if ``z`` comes out upside down (see :ref:`localize-vectorfit-z-sign`).

**Outliers.** VectorFit flags the spots whose fit did not converge, whose likelihood is far below the others' or whose position lies far from the box center. They are discarded unless **Discard outliers** is unticked. Their number is shown in the status bar and saved in the metadata as ``VectorFit outliers discarded``.

In addition to the usual columns, VectorFit fits report ``lpx``, ``lpy`` (and ``z``, ``lpz`` for 3D), ``photons_unc``, ``bg_unc``, ``log_likelihood``, ``reduced_chi_square`` and ``iterations``. The settings are recorded in the ``_locs.yaml`` metadata.

.. tab-set::

   .. tab-item:: Command line

      .. code-block:: bash

         picasso localize movie.tif --fit-method vectorfit -b 9 \
             --vf-model 3D --vf-wavelength 670 --vf-na 1.49 \
             --vf-vertical-astigmatism 80

      ``--fit-method vectorfit-gpu`` fits on the GPU. The ``--vf-*`` options set the optics (``--vf-wavelength``, ``--vf-na``, ``--vf-n-medium``, ``--vf-n-coverslip``, ``--vf-n-immersion``, ``--vf-n-immersion-nominal``) and the aberrations (``--vf-vertical-astigmatism``, ``--vf-oblique-astigmatism``, ``--vf-horizontal-coma``, ``--vf-vertical-coma``, ``--vf-spherical-aberration``). ``--vf-keep-outliers`` keeps the outliers. ``--vf-mirror-z`` multiplies ``z`` by −1 (see :ref:`localize-vectorfit-z-sign`). ``--vf-estimate-aberrations`` estimates the field-dependent aberrations from the data, from ``--vf-estimation-spots`` spots (default 1000), with ``--vf-estimation-total-iterations``, ``--vf-estimation-total-tolerance`` and ``--vf-estimation-global-iterations`` setting its convergence. It also saves a figure of the estimated aberrations, ``_aberrations.png``, unless ``--vf-no-aberration-plot`` is given (see :ref:`localize-vectorfit-estimate`).

   .. tab-item:: Python

      .. code-block:: python

         from picasso import localize

         locs, info = localize.localize(
             movie,
             camera_info=camera_info,
             identification_parameters=localize.IdentificationParameters(
                 method=localize.NetGradient(5000), box=9
             ),
             movie_info=info,
             fitting_method="vectorfit",
             vectorfit_parameters={
                 "Fit model": "3D",
                 "Wavelength": 670,          # nm
                 "NA": 1.49,
                 "Vertical astigmatism": 80, # nm
             },
         )

      Settings left out take the defaults of ``picasso.vectorfit.DEFAULT_PARAMETERS``. ``fitting_method="vectorfit-gpu"`` fits on the GPU; ``picasso.vectorfit.gpu_unavailable_reason()`` returns why it cannot, or None if it can.

.. _localize-vectorfit-z-sign:

Orientation of z
----------------

**Why z has two solutions.** An astigmatic spot is elongated one way above focus and the other way below it: the shape of the spot tells how far a molecule is from focus, and the astigmatism tells on which side. Turn the sign of the astigmatism around, and the same elongation means the opposite side of focus. More generally, the PSF of a molecule at ``z`` with given aberrations is exactly the same as that of a molecule at ``−z`` with the aberrations of even symmetry (astigmatism, spherical aberration) of the opposite sign; coma, which only shifts the spot sideways, is unchanged. The model, and thus the fit, cannot tell these two descriptions apart: the likelihood has two equal maxima, ``z`` and ``−z``.

**Which one is right depends on the setup.** Which way ``z`` really points (towards the cover slip or away from it) depends on how the microscope is built: the orientation of the cylindrical lens, the camera, the mirrors in the light path. The sign convention of the aberrations, whether entered by hand or estimated (where the vertical astigmatism is kept positive), picks one of the two solutions, but not necessarily the one that matches the sample.

**Mirror z after fitting.** Picasso therefore reports ``z`` as VectorFit fits it, and lets you turn it over: tick **Mirror z after fitting** (``--vf-mirror-z``, or ``"Mirror z after fitting": True`` in ``vectorfit_parameters``) to multiply ``z`` by −1. It is unticked by default and only applies to the ``3D`` model. To find out which way is right for your setup, image a sample whose orientation is known, e.g. beads or a cell on the cover slip, whose bottom must be closer to the cover slip than its top, or move the stage by a known amount. Once you know, keep the same setting for every measurement made with the same setup and aberration settings. The setting is saved in the metadata as ``VectorFit Mirror z after fitting``.

.. _localize-vectorfit-estimate:

Estimating field-dependent aberrations
--------------------------------------

The aberrations of a microscope are rarely the same across a large field of view. VectorFit can estimate how they vary from the single-molecule data itself, without a bead calibration (`Droste et al., Optica, 2025 <https://doi.org/10.1364/OPTICA.560721>`_), and Picasso can run this estimation right before the fit: in the **Vectorial PSF (VectorFit)** box, set **Aberrations** to ``Estimate field-dependent aberrations`` and choose the number of **Spots for the estimation** (``--vf-estimate-aberrations``, or ``"Estimate aberrations": True`` in ``vectorfit_parameters``).

**Model.** Following nodal aberration theory, every primary aberration (astigmatism, coma, spherical aberration) varies over the normalized field coordinates as a low-order polynomial: a constant part (the average over the field of view, the value the fixed aberrations above stand for), a linear part for astigmatism and coma and a quadratic part for astigmatism. These 13 coefficients (in nm, Legendre polynomials in the field coordinates) describe the aberrations of every spot.

**Estimation.** A selection of the spots, spread uniformly over the field of view (**Spots for the estimation**, 1000 by default), is fitted repeatedly, alternating between

- fitting every selected spot (``x``, ``y``, ``z``, photons, background) with the aberrations at its position, and
- fitting the aberration coefficients (a *global update*) to a random fifth of them, drawn anew each time, with the spots' own parameters fixed,

until the total likelihood no longer improves. Then every spot is fitted with the aberrations at its position. With **Define aberrations manually**, there is no estimation: every spot is fitted directly with the constant aberrations you set. ``z`` is fitted during the estimation also for 2D data, so that a spot's defocus is not mistaken for an aberration; for the same reason, defocus and field curvature are not estimated.

**Convergence.** Besides **Spots for the estimation**, three settings control the estimation:

- **Max. total iterations** (20): the most alternations between fitting the spots and fitting the aberrations;
- **Total tolerance** (1e-6): the alternation stops, after at least 5 alternations, once the summed log-likelihood of the spots changes by less than this, relative to its magnitude;
- **Max. global iterations** (20): the most iterations of each global update, at least 2, as the first one evaluates the starting aberrations.

The fits of the spots during the estimation use the **Convergence criterion** and **Max. iterations** of the fit, as the final fit does, and so does each global update for its tolerance.

**Initial values and the sign of z.** No aberrations need to be set: the manual aberrations are not used. The estimation starts from 150 mλ (3D) or 50 mλ (2D) of vertical astigmatism, with small random values of the other aberrations; from zero astigmatism, the PSF would be symmetric about focus, the sign of each spot's ``z`` arbitrary, and the estimation would stall. The estimated vertical astigmatism is kept positive: of the two equally good solutions (see :ref:`localize-vectorfit-z-sign`), this picks one, and so the orientation of ``z``. If it is upside down for your setup, tick **Mirror z after fitting**.

**Result.** The estimated coefficients are saved in the metadata as ``VectorFit estimated aberrations``, with how many spots and iterations were used and whether the estimation converged. In their names, ``x`` and ``y`` are the normalized field coordinates of VectorFit, from −1 to 1: ``x`` along the rows of the image (Picasso's ``y``) and ``y`` along its columns (Picasso's ``x``). The metadata records only the settings that apply: with estimated aberrations, not the manual ones.

**Aberration plot.** Localize also saves a figure of the estimated aberrations next to the localizations, ``<movie>_aberrations.png``: for each aberration (oblique and vertical astigmatism, vertical and horizontal coma, spherical aberration), its Zernike coefficient in mλ as a surface over the field of view. To switch it off, set ``Save aberration plot`` to ``False`` in the ``Localize`` section of the :ref:`user settings <user-settings-file>`; on the command line, give ``--vf-no-aberration-plot``. In Python, pass ``plot_path`` to ``vectorfit_aberrations.estimate_aberrations``, or plot the estimate of fitted localizations from their metadata with ``vectorfit_aberrations.plot_estimated_aberrations``.

The estimation needs at least 50 spots; with 1000 spots it adds a few minutes on the CPU. It works for 2D data as well as for 3D (astigmatic) data; the spots should cover the field of view.
