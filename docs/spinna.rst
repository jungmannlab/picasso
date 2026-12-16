SPINNA
======

SPINNA is a module for analyzing the oligomerization of proteins using
super-resolution microscopy data. For more information, please refer to the
publication
`L. A. Masullo, R. Kowalewski, et al. Nature Comm, 2025 <https://doi.org/10.1038/s41467-025-59500-z>`_.

SPINNA supports labeling efficiency fitting as described in
`J. Hellmeier, S. Strauss, et al. Nature Methods, 2024 <https://doi.org/10.1038/s41592-024-02242-5>`_.
See :ref:`spinna-le-fitting` below for instructions.

Overview of the GUI
-------------------

The GUI consists of three tabs that can be navigated at the top of the screen:

1. :ref:`Structures <spinna-structures-tab>`: to define the structures (oligomers) used in
   simulations.
2. :ref:`Simulate <spinna-simulate-tab>`: to simulate any combination of
   structures with user-defined parameters as well as to fit the proportions of
   structures to experimental data.
3. :ref:`Mask generation <spinna-mask-generation-tab>`: to generate masks for
   simulations with heterogeneous densities of the molecular targets.

.. _spinna-structures-tab:

Structures tab
--------------

.. figure:: /images/spinna_structures_tab.png
   :width: 720px
   :class: screenshot only-light
   :alt: Structures tab of Picasso SPINNA with the preview of a tetramer structure, the structures summary and the table of molecular targets with their coordinates

   The *Structures* tab with the example EGFR structures.

.. figure:: /images/spinna_structures_tab-dark.png
   :width: 720px
   :class: screenshot only-dark
   :alt: Structures tab of Picasso SPINNA with the preview of a tetramer structure, the structures summary and the table of molecular targets with their coordinates

   The *Structures* tab with the example EGFR structures.

This tab allows the user to define the model structures for SPINNA. The
outline of the tab is shown above. Follow these steps to create new
structures:

1. Click *Add a new structure* in the *Structures summary* box (top right
   corner).
2. Enter the name of the structure in the new dialog and confirm by clicking
   *OK*.
3. The structure is now loaded and its name is displayed in the *Preview* box
   (left panel).
4. To add molecular targets, navigate to the box *Molecular targets* (bottom
   right corner).
5. Click *Add a molecular target*. This creates a new row in the *Molecular
   targets* box. Please specify the following: name of the molecular target
   (e.g., EGFR), x, y and z coordinates (in nm). Please note that the structure
   will be rotated around the origin (i.e., x = y = z = 0 nm) during
   simulations.
6. It is possible to delete each molecular target by clicking its
   corresponding delete button (the trash icon in the *Molecular targets*
   box).
7. The user can navigate between structures by clicking on their names in the
   *Structures summary* box.
8. The *Preview* box allows the user to see the currently loaded structure,
   rotate it in 3D (drag with the left mouse button; with :kbd:`Ctrl`, around
   the z axis; *Reset rotation* undoes it), show/hide legend and scale bar
   (whose length is adjustable; the button next to *Show scale bar* sets its
   look and whether its length is printed, see below) as well as save the
   current view as a .png or .tif file.
9. Once at least two molecular targets are defined for the given structure, it
   is possible to add a new molecular target by clicking with the right mouse
   button on the structure view.

The image above illustrates the example structures generated for simulations
of EGFR described in the `SPINNA publication <https://doi.org/10.1038/s41467-025-59500-z>`_. Once the structures are ready to use, save
them by clicking *Save all structures* in the *Structures summary* box.
*Load structures* adds the structures of a saved .yaml file to the current
list, and each structure has a *Delete* button.

.. important::

   The user must ensure that no typos are introduced in the names of the
   molecular targets, since SPINNA will interpret these as separate molecular
   target species.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   The structures of the GUI's ``Structures`` tab, with coordinates in nm.
   The steps on this page build on each other, as in the `SPINNA sample
   notebook <https://github.com/jungmannlab/picasso/blob/master/samples/sample_notebook_4_spinna.ipynb>`__.

   .. code-block:: python

      from picasso import io, spinna
      import numpy as np
      import matplotlib.pyplot as plt

      monomer = spinna.Structure(title="Monomer")
      monomer.define_coordinates(target="EGFR", x=[0], y=[0], z=[0])
      dimer = spinna.Structure(title="Dimer")
      dimer.define_coordinates(target="EGFR", x=[-10.5, 10.5], y=[0, 0], z=[0, 0])
      structures = [monomer, dimer]

.. _spinna-simulate-tab:

Simulate tab
------------

.. figure:: /images/spinna_simulate_tab_before_load.png
   :width: 720px
   :class: screenshot only-light
   :alt: Simulate tab of Picasso SPINNA before loading data, with only the Load structures button active

   The *Simulate* tab before loading data.

.. figure:: /images/spinna_simulate_tab_before_load-dark.png
   :width: 720px
   :class: screenshot only-dark
   :alt: Simulate tab of Picasso SPINNA before loading data, with only the Load structures button active

   The *Simulate* tab before loading data.

This tab is used for fitting the SPINNA model (see
:ref:`spinna-structures-tab` above) to experimental data, displaying nearest
neighbor distances (NND) and saving simulated molecules that can later be
loaded into :doc:`render`. The image above shows the outline of the tab before
loading data.

.. _spinna-load-data:

Load data and parameters
~~~~~~~~~~~~~~~~~~~~~~~~

1. Click the *Load structures* button in the top left corner of the window.
   Upon loading, new widgets will appear in the GUI.
2. For each detected molecular target species, load the experimental data,
   which must be saved in .hdf5 format that is compatible with localization
   files in other Picasso modules, see :ref:`files-hdf5`. Hovering over a
   load button shows the path of the file it loaded; this applies to the
   structures, experimental data, masks and search space, as well as to the
   models in the *Compare models* dialog.
3. Furthermore, input label uncertainty, labeling efficiency and observed
   density in the *Load data* box. Alternatively, load the mask to simulate a
   heterogeneous distribution by clicking on *Masks* in the bottom left corner
   of the box. For more information about the mask, see
   :ref:`spinna-mask-generation-tab`.
4. Moreover, in the *Load data* box, the user can change the dimensionality of
   the simulation. If 3D simulation is chosen without a mask, the user needs to
   input the range of z coordinates of molecular targets simulated by clicking
   *Z range*.
5. In the "Optional settings" dialog, the user can change:

   - the mode of rotations of the simulated structures: *random 2D
     rotations* (around the z axis, the default), *random 3D rotations*
     (around all three axes) or *No rotations*;
   - the fitting mode: *Bayesian* (the default), *Coarse to fine* or *Brute
     force*. The chosen fitting mode applies to all fitting workflows (*Find
     best fitting combination*, *Compare models* and *Fit LE*). For more
     information about the fitting modes, see :ref:`spinna-fitting-modes`
     below;
   - *Use multiprocessing* (on by default), which runs the simulations on
     several CPU cores. The Bayesian fitting mode always runs on a single
     core;
   - *Auto set # of NNs for fitting* (on by default): how many nearest
     neighbors are compared between each pair of molecular targets when
     fitting. Automatically, this is the largest number of neighbors of that
     pair within any of the loaded structures (e.g., 3 for tetramers of one
     target). Untick it to set the number for each pair (``NN A → B``)
     yourself.

   The fitting mode chosen here is remembered across sessions, under
   ``Fitting mode`` in the ``SPINNA`` section of ``~/.picasso/settings.yaml``
   (see :ref:`user-settings-file`).

The defaults in the *Load data* box are a label uncertainty of 5 nm, an LE of
50% and an observed density of 100 μm⁻² (μm⁻³ in 3D). If the experimental
data were saved from picks, the density is filled in from the pick area in
their metadata. *Homogeneous distribution* (the default) and *Masks* switch
between the two ways of placing the structures: evenly at the observed
density, or following a density mask (see :ref:`spinna-mask-generation-tab`).

.. _spinna-fitting:

Fitting
~~~~~~~

Within the *Fitting* box:

1. To generate the search space, i.e., the set of stoichiometries tested in
   SPINNA, click the button *Generate parameter search space* and define the
   number of simulation repeats (``# simulations``, 10 by default) and
   ``Granularity`` (21 by default); *Save as .csv* saves the search space,
   which *Load parameter search space* loads again later. For more information, see
   Supplementary Figure 2 in the
   `SPINNA publication <https://doi.org/10.1038/s41467-025-59500-z>`_.
2. To save the fitting scores (Kolmogorov-Smirnov test statistics) for each
   tested stoichiometry, tick *Save fitting scores*. The user will be asked to input the name of the resulting
   .csv file.
3. To obtain the result's uncertainty, check the *Bootstrap* box, which will
   resample from the best fitting model 20 times and rerun SPINNA on the
   resampled datasets. Note that this will increase the computation time.
4. To test different SPINNA models, click *Compare models* (see
   :ref:`spinna-compare-models` below).
5. To run SPINNA, click *Find best fitting stoichiometry*. Once a search
   space is generated or loaded, the button shows the number of tested
   combinations and the estimated time. The progress dialog will be
   displayed. Changing the data, the masks or the densities resets the search
   space, which then has to be generated again.
6. After the fitting is finished, specify the name for saving a fit summary
   file (.txt). This file includes all the information about the fitting, the
   parameters and the results. The user may also choose not to save the file
   by clicking *Cancel* in the dialog.

   Additionally, the fitted stoichiometry is displayed in the *Single
   simulation* box and the NND histograms are shown in the *Plotting* box, see
   the image in :ref:`spinna-fitting-modes` below. If the fitted histograms
   do not match the experimental ones, see :ref:`faq-spinna-nnd`.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   The experimental molecules are given in nm, as they are in the
   localization file. ``generate_N_structures`` builds the search space of
   stoichiometries, ``fit_stoichiometry`` tests them; ``bootstrap=True`` adds
   the uncertainty of the result.

   .. code-block:: python

      LABEL_UNC = 6.0      # label uncertainty, nm
      LE = 0.375           # labeling efficiency
      ROI = 10_000         # simulated region of interest, nm
      GRANULARITY = 34
      N_SIM = 30           # simulations per tested stoichiometry

      egfr_mols, info = io.load_locs("egfr_mols.hdf5")
      egfr_coords = egfr_mols[["x", "y"]].to_numpy()     # nm
      n_egfr = int(egfr_coords.shape[0] / LE)     # number of molecules to simulate

      mixer = spinna.StructureMixer(
          structures=structures,
          label_unc={"EGFR": LABEL_UNC},
          le={"EGFR": LE},
          width=ROI, height=ROI,
      )
      search_space = spinna.generate_N_structures(
          structures=structures,
          N_total={"EGFR": n_egfr},
          granularity=GRANULARITY,
      )
      spinner = spinna.SPINNA(
          mixer=mixer, gt_coords={"EGFR": egfr_coords}, N_sim=N_SIM
      )
      best_proportions, best_score = spinner.fit_stoichiometry(
          N_structures=search_space,
          fitting_mode="bayesian",    # or "coarse-to-fine", "brute-force"
          parallel=True,
          progress="console",
      )
      best_N_structures = mixer.convert_props_to_counts(best_proportions, n_egfr)
      print(f"Best proportions (m/d/t): {best_proportions}")

      # Fit uncertainty
      (props_mean, props_sd), (score, score_sd) = spinner.fit_stoichiometry(
          N_structures=search_space, parallel=True, progress="console", bootstrap=True
      )

.. _spinna-compare-models:

Compare models
^^^^^^^^^^^^^^

*Compare models* opens a dialog asking the user to input the range of tested
label uncertainties (the user can choose to fit label uncertainty or not) and
the candidate SPINNA models. For example, the user may want to explore the
models with different spacings between the structures or different shape.

- We recommend choosing a lower granularity when comparing models, since the
  fitting may take a long time.
- A single progress dialog is displayed throughout the comparison; its title
  shows the current round number (``[Round X/Y]``) so the user knows how many
  SPINNA rounds remain.
- The fitting mode selected in *Optional settings* is honored.
- Tick *Label uncertainties* to test a range per target (*From* / *To* /
  *Step*, 3 / 8 / 1 nm by default); otherwise the values from the *Load data*
  box are used. *Add a model* adds .yaml structure files (each with the same
  targets as the loaded data); click a model to remove it.
- It needs a generated search space (a loaded one is not accepted). The best
  model is loaded into the tab afterwards.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   Each model is a list of structures; the label uncertainty is given as
   a list of candidate values per target.

   .. code-block:: python

      best_score, best_index, label_unc, best_mixer, best_props = spinna.compare_models(
          models=[[monomer, dimer], [monomer, dimer, tetramer]],
          exp_data={"EGFR": egfr_coords},
          granularity=GRANULARITY,
          label_unc={"EGFR": [LABEL_UNC]},
          le={"EGFR": LE},
          N_sim=N_SIM,
          width=ROI, height=ROI,
      )

.. _spinna-le-fitting:

Fitting labeling efficiency
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Fitting the labeling efficiency (LE), as described in `Hellmeier, Strauss,
et al., Nature Methods, 2024 <https://doi.org/10.1038/s41592-024-02242-5>`__,
has its own workflow. When the
loaded structures contain exactly two molecular targets, a *Fit labeling
efficiency* button is shown in the *Fitting* box. The user does not need to
build the "monomer A / monomer B / heterodimer AB" structures: SPINNA
constructs them internally from the two target names. Before fitting, load
the experimental data of both targets and *generate* the search space (a
loaded search space is not accepted).

Clicking *Fit labeling efficiency* opens a small dialog with three sections:

1. **Fit label uncertainty** (checkbox) - when checked, the dialog exposes a
   *From / To / Step* row per target so SPINNA can search for the best label
   uncertainty. When unchecked, the current value from the *Load data* box is
   used as a fixed input for that target.
2. **Fit heterodimer distance** (checkbox) - when checked, the dialog exposes
   a *From / To / Step* row in nm. When unchecked, a single fixed distance is
   used (entered in the *Distance (nm)* field; by default the distance in a
   loaded heterodimer structure, otherwise 10 nm).
3. **Save fit scores** (checkbox) - when checked, the user selects a folder
   where SPINNA saves the fit scores for every candidate. Without a folder,
   the fit does not run.

The dialog also displays a live "Estimated SPINNA rounds" preview that updates
as the spin boxes change, so the user can gauge how long the fit will take
before starting it.

After the fit, the fitted LEs, distance and label uncertainties are shown
below the button and the label uncertainties are set in the *Load data* box.
The LEs in the *Load data* box are set to 100%. A summary can be saved as
a .txt file.

With *Bootstrap* checked, each LE is given with its uncertainty (mean +/-
s.d.): data are simulated 20 times from the best fit, the structure
proportions are refitted near it and the standard deviation of their LEs is
reported. The refits can only find the candidates of the search space, so a
coarse granularity limits the uncertainty (it is 0 if every refit finds the
best fit again).

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   Needs two targets imaged with different sequences, see above;
   ``distances`` are the candidate distances between them in nm. See
   ``help(spinna.fit_le)`` for all arguments.

   .. code-block:: python

      le_values, label_unc, best_distance, best_score, best_props, best_mixer = spinna.fit_le(
          "EGFR_R1", "EGFR_R2",
          exp_data={"EGFR_R1": coords_r1, "EGFR_R2": coords_r2},
          granularity=GRANULARITY,
          label_unc={"EGFR_R1": [LABEL_UNC], "EGFR_R2": [LABEL_UNC]},
          distances=[8.0, 10.0, 12.0],
          N_sim=N_SIM,
          width=ROI, height=ROI,
      )

   With ``bootstrap=True``, ``fit_le`` returns the uncertainty of each LE
   (``le_std``, percent) as a seventh value.

.. _spinna-fitting-modes:

Fitting modes
~~~~~~~~~~~~~

Since v0.10.0, in the "Optional settings", the user can choose between three
fitting modes. The chosen mode is honored by *Find best fitting
stoichiometry*, *Compare models* and *Fit labeling efficiency*. Previously, only brute force mode was
available.

bayesian
   The search space is explored using Bayesian optimization with Gaussian
   process regression. This is a more efficient way to explore the search
   space, especially when it is large, and it is recommended as the default
   fitting mode.
coarse to fine
   A coarse grid of structure combinations is tested, which consists of 10% of
   evenly distributed structure combinations. Then, a finer grid is tested
   around the best combination from the coarse grid. The "coarse to fine" mode
   is recommended for faster fitting, especially when the search space is
   large.
brute force
   All combinations of structures are tested sequentially.

.. figure:: /images/spinna_simulate_tab_after_fit.png
   :width: 720px
   :class: screenshot only-light
   :alt: Simulate tab of Picasso SPINNA after fitting, with the fitted proportions of monomers, dimers and tetramers and the simulated and experimental nearest neighbor distance histograms

   The *Simulate* tab after fitting.

.. figure:: /images/spinna_simulate_tab_after_fit-dark.png
   :width: 720px
   :class: screenshot only-dark
   :alt: Simulate tab of Picasso SPINNA after fitting, with the fitted proportions of monomers, dimers and tetramers and the simulated and experimental nearest neighbor distance histograms

   The *Simulate* tab after fitting.

.. _spinna-single-simulation:

Single simulation
~~~~~~~~~~~~~~~~~

SPINNA allows the user to run a single simulation to visually inspect NNDs
for a specific set of proportions of structures as well as to save the
positions of the simulated molecular targets in an .hdf5 format. Once the
model structures and simulation parameters in the *Load data* box are defined:

1. Enter the proportions of the structures (%) in the *Input proportions of
   structures* box; they must add up to 100%. The simulated area is set by the
   observed density and the number of molecules of the experimental data
   (10,000 molecules if no data are loaded). With masks, experimental data are
   required.
2. To save the positions of molecules from a simulation, tick *Save positions
   of simulated molecules*. The user will be asked to enter the name of the
   resulting file.
3. Click *Run single simulation*. This will generate and display NND
   histogram(s) of the simulated molecular targets (solid lines) and (if
   loaded) of the experimental data (histogram bars).
4. If fitting was completed before, the user can retrieve the best fitting
   combination of proportions of structures by clicking *Best fitting
   combination* in the bottom of the *Input proportions of structures* box.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   ``run_simulation`` takes the number of each structure; with ``path``
   the simulated molecules are also saved as localizations, one file per
   target.

   .. code-block:: python

      coords = mixer.run_simulation(best_N_structures, path="egfr_simulated.hdf5")
      print(coords["EGFR"].shape)    # (N, 2) in nm

.. _spinna-plotting:

Plotting
~~~~~~~~

.. figure:: /images/spinna_nnd_plot_settings.png
   :width: 260px
   :class: screenshot only-light
   :align: right
   :alt: Nearest neighbors plots dialog of Picasso SPINNA with the legend, bin size, distance range, labels and colors of the nearest neighbor histograms

   The *Nearest neighbors plots* dialog.

.. figure:: /images/spinna_nnd_plot_settings-dark.png
   :width: 260px
   :class: screenshot only-dark
   :align: right
   :alt: Nearest neighbors plots dialog of Picasso SPINNA with the legend, bin size, distance range, labels and colors of the nearest neighbor histograms

   The *Nearest neighbors plots* dialog.

The *Plotting* box, located in the top right corner of the GUI, displays the
NND histograms for simulated (solid lines) and experimental data (histogram
bars).

- The NND plots can be saved by clicking *Save plots* and the plotted values
  (bins and frequencies) by *Save values*.
- *# simulations* controls how many simulation results are accumulated to draw
  NND histograms. The higher the value, the smoother the histograms will be
  obtained.
- *Plot settings* opens the *Nearest neighbors plots* dialog: legend, bin
  sizes for the simulated and experimental data (4 nm by default), the plotted
  distance range (0 to 200 nm), the y-axis maximum (0 for automatic), title,
  axis labels, transparency, the colors of the 1st to 10th nearest neighbors
  and how many neighbors are plotted per pair of targets. *Update plot(s)*
  applies the changes.

  The font family and size chosen there for the title, axis labels and ticks are remembered across sessions,
  under ``NND fonts`` in the ``SPINNA`` section of ``~/.picasso/settings.yaml``
  (see :ref:`user-settings-file`).

If the loaded structures include several molecular target species, several NND
histograms are plotted, one for each pair of molecular target species, which
can be explored by clicking left and right arrows in the *Plotting* box.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   The experimental NND histogram with the best fit on top; the more
   simulations, the smoother the simulated curve.

   .. code-block:: python

      dists_sim = spinna.get_NN_dist_simulated(
          N_str=best_N_structures, N_sim=N_SIM * 10, mixer=mixer
      )[0]
      fig, ax = spinna.plot_NN(
          data1=egfr_coords, data2=egfr_coords, n_neighbors=3,
          figsize=(4.5, 3), mode="hist", binsize=7, xlim=(0, 300), return_fig=True,
      )  # experimental data
      spinna.plot_NN(
          dist=dists_sim, mode="plot", binsize=2, xlim=(0, 300),
          title=f"Best fit (m/d/t): {best_proportions.round(1)}",
          fig=fig, ax=ax, alpha=1,
      )
      plt.show()

.. _spinna-mask-generation-tab:

Mask generation tab
-------------------

.. figure:: /images/spinna_mask_generation_tab.png
   :width: 720px
   :class: screenshot only-light
   :alt: Mask generation tab of Picasso SPINNA with the preview of a 2D density mask, the mask parameters, navigation buttons and mask information

   The *Mask generation* tab with a 2D density mask.

.. figure:: /images/spinna_mask_generation_tab-dark.png
   :width: 720px
   :class: screenshot only-dark
   :alt: Mask generation tab of Picasso SPINNA with the preview of a 2D density mask, the mask parameters, navigation buttons and mask information

   The *Mask generation* tab with a 2D density mask.

This tab allows the user to create a density/binary mask capable of recovering
the heterogeneous density distribution present in the experimental data. For
when a mask helps and how to choose the blur, see :ref:`faq-spinna-nnd`.

1. Click *Load molecules* to open the .hdf5 file with molecules/localizations
   that will be used to generate the mask.
2. Adjust ``Pixel/voxel size (nm)`` (50 nm by default) and ``Gaussian blur
   (nm)`` (500 nm by default) to be applied to the mask. The user can choose anisotropic bin size and Gaussian blur with one value in
   the xy plane and another value in the z direction.
3. The mask can be generated in 3D (if the molecules have z coordinates;
   *Isotropic mask* keeps the z values equal to the xy ones) and/or converted
   to a binary mask (*Mask type*).
4. Click *Generate mask*. This may take a while, especially for a 3D mask. The
   mask will be displayed automatically. The legend in the *Display* box
   displays the probability of finding a molecular target per pixel/voxel.
5. Tick *Apply threshold* to threshold the density mask at a probability
   value (off by default). The value is pre-filled with the Otsu threshold
   (`Otsu, IEEE Transactions on Systems, Man, and Cybernetics, 1979
   <https://doi.org/10.1109/TSMC.1979.4310076>`__) after *Generate mask*. With the mask type
   *Binary*, the thresholded mask contains only 0 and 1. The threshold stays
   below the highest probability, so the mask is never empty.
6. To explore the mask:

   - scroll (or pinch on a trackpad) over the preview to zoom at the cursor,
     drag to pan and double-click to show the whole mask again;
   - with the preview focused, the arrow keys pan, :kbd:`+`/:kbd:`-` zoom and
     :kbd:`0` fits the whole mask.

   The position and probability of the pixel under the cursor are shown below
   the preview, and *Fit* shows the whole mask. For 3D masks, tick *Show
   z-slice* in the *Display* box to slice through individual z planes with the
   slider. A scale bar can be shown (*Scale bar (nm)*, 1000 nm by default),
   and *Save view* saves the image. The button next to the scale bar's length
   sets whether its length is printed and its look: position, margins, thickness, color,
   background, unit, label and font, as in Render (see
   :ref:`render-scale-bar`). The look is shared by the scale bars of SPINNA
   and Localize. The *Mask information* box shows the area
   (volume in 3D) and the dimensions of the mask.
7. Once the mask is ready, click *Save mask*. This saves a numpy array in the
   .npy format (the thresholded mask if *Apply threshold* is ticked) and a
   .yaml file with its metadata next to it. For 3D masks with *Show z-slice*
   ticked, a .png of every z-slice can be saved as well.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   ``binsize`` and ``sigma`` are in nm. A mask replaces ``width`` and
   ``height`` of the mixer.

   .. code-block:: python

      generator = spinna.MaskGenerator("egfr_mols.hdf5", binsize=130, sigma=500)
      generator.generate_mask(mode="loc_den")          # or "binary"
      generator.save_mask("egfr_mols_mask.npy")        # plus a .yaml

      mask, mask_info = io.load_mask("egfr_mols_mask.npy")
      mixer = spinna.StructureMixer(
          structures=structures,
          label_unc={"EGFR": LABEL_UNC},
          le={"EGFR": LE},
          mask_dict={"mask": {"EGFR": mask}, "info": {"EGFR": mask_info}},
      )

.. _spinna-batch-analysis:

Batch analysis
--------------

SPINNA can run a batch analysis - either to analyze many datasets or to
analyze the same datasets with many user settings, or both. The entire list
thereof is summarized in a .csv file (see :ref:`spinna-batch-columns`). The
batch analysis can be started from the GUI, from the command window (see
:doc:`cmd`) or in a Python script. Relative file paths in the .csv file are
taken relative to the working directory or, if a file is not found there,
relative to the folder of the .csv file.

.. tab-set::

   .. tab-item:: GUI

      In the *Simulate* tab, click *Batch analysis...* in the *Fitting* box.
      The dialog lists the columns of the .csv file (see
      :ref:`spinna-batch-columns`). *Save template...* writes a .csv file
      with one row from the current settings of the *Simulate* tab: the
      loaded structures, experimental data and masks, the labeling
      efficiencies and label uncertainties, the area or volume, the search
      space and the plot settings. Copy the row to add runs (e.g., other
      data or label uncertainties), giving each one its own
      ``save_filename``. Cells that could not be filled are named in the
      message that appears.

      Click *Run...* and choose the .csv file. Every row is fitted in turn;
      the progress dialog shows the current row and the analysis can be
      canceled. The *Bootstrap* check box of the *Fitting* box and *Use
      multiprocessing* of the optional settings apply to all rows. Once
      finished, the folder with the results can be opened from the message
      that appears.

   .. tab-item:: Command line

      To run SPINNA batch analysis, run:

      .. code-block:: bash

         python -m picasso spinna -p NAME_OF_CSV_FILE

      The following arguments are available:

      .. list-table::
         :header-rows: 1
         :widths: 25 75

         * - Argument
           - Effect
         * - ``-a``, ``--no-parallel``
           - Fits in this process instead of a pool of worker processes,
             which is used if not specified.
         * - ``-v``, ``--verbose``
           - Switches on the verbose mode, i.e., a progress bar for each row is
             displayed. If not specified, the verbose mode is off.
         * - ``-b``, ``--bootstrap``
           - Switches on the bootstrap mode, i.e., the best fitting model is
             resampled 20 times and SPINNA is rerun on the resampled datasets.
             If not specified, the bootstrap mode is off.

      The full column reference of the .csv file (see
      :ref:`spinna-batch-columns` below) can also be printed from the command
      line:

      .. code-block:: bash

         python -m picasso spinna --columns

   .. tab-item:: Python

      In Python, a batch is a loop over the steps above, with the
      ``structures`` and constants of :ref:`spinna-fitting`. Here, two cells
      are fitted at three label uncertainties each and the results collected
      in one table (proportions in %). See also
      ``samples/sample_notebook_4_spinna.ipynb`` (:ref:`notebook-spinna`).

      .. code-block:: python

         import pandas as pd
         from picasso import io, spinna

         rows = []
         for path in ["cell1_egfr_mols.hdf5", "cell2_egfr_mols.hdf5"]:
             mols, info = io.load_locs(path)
             coords = mols[["x", "y"]].to_numpy()  # nm
             n_egfr = int(coords.shape[0] / LE)
             search_space = spinna.generate_N_structures(
                 structures=structures,
                 N_total={"EGFR": n_egfr},
                 granularity=GRANULARITY,
             )
             for label_unc in [4.0, 6.0, 8.0]:
                 mixer = spinna.StructureMixer(
                     structures=structures,
                     label_unc={"EGFR": label_unc},
                     le={"EGFR": LE},
                     width=ROI, height=ROI,
                 )
                 spinner = spinna.SPINNA(
                     mixer=mixer, gt_coords={"EGFR": coords}, N_sim=N_SIM
                 )
                 proportions, score = spinner.fit_stoichiometry(
                     N_structures=search_space, parallel=True
                 )
                 rows.append(
                     {"file": path, "label_unc": label_unc, "score": score}
                     | {s.title: p for s, p in zip(structures, proportions)}
                 )
         pd.DataFrame(rows).to_csv("spinna_batch.csv", index=False)

      A parameters file (see below) runs as on the command line with
      ``spinna.batch_analysis``, which returns the folder with the results
      and the summary of all rows:

      .. code-block:: python

         from picasso import spinna

         result_dir, summary = spinna.batch_analysis(
             "parameters.csv", progress="console"
         )

.. _spinna-batch-columns:

Parameters file
~~~~~~~~~~~~~~~

Each row in the .csv file will specify parameters for which SPINNA is run. In
the file, define the following column names (i.e., the values typed into the
first row) as follows:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Column
     - Description
   * - *structures_filename*
     - Path to the file with structures saved (.yaml), see
       :ref:`spinna-structures-tab` above. Required unless ``le_fitting=1``,
       in which case the monomer/heterodimer structures are built internally
       from the two ``exp_data_TARGET`` columns.
   * - *exp_data_TARGET*
     - Path to the file with experimental data (.hdf5) for each molecular
       target species. Each target in the structures must have a
       corresponding column, for example, *exp_data_EGFR*.
   * - *le_TARGET*
     - Labeling efficiency (%) for each molecular target species. Ignored
       when ``le_fitting=1``.
   * - *label_unc_TARGET*
     - Label uncertainty (nm) for each molecular target species. When
       ``le_fitting=1``, this may be a comma-separated list of candidates
       (e.g., ``"3,4,5,6"``); a single value disables the per-target search.
   * - *granularity*
     - Granularity used in parameters search space generation. The higher the
       value the more combinations of structure counts will be tested.
   * - *save_filename*
     - Name of the .txt file where the results will be saved.
   * - *NND_bin*
     - Bin size (nm) for plotting the NND histogram(s).
   * - *NND_maxdist*
     - Maximum distance (nm) for plotting the NND histogram(s).
   * - *sim_repeats*
     - Number of simulation repeats.

Depending on whether a homo- or heterogeneous distribution is used, the
following columns must be present.

For a homogeneous distribution:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Column
     - Description
   * - *area* or *volume*
     - Area (2D simulation) or volume (3D simulation) of the simulated ROI
       (um^2 or um^3). For 2D rows, *area* is optional: if omitted, the area
       is read from the experimental data metadata key ``Area (um^2)``
       (written by Picasso when picks/areas are saved).
   * - *z_range*
     - Applicable only when *volume* is provided. Defines the range of z
       coordinates (nm) of simulated molecular targets.

For a heterogeneous distribution:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Column
     - Description
   * - *mask_filename_TARGET*
     - Name of the .npy file with the mask saved for each molecular target
       species.

Optional columns are:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Column
     - Description
   * - *rotation_mode*
     - Random rotations mode used in analysis. Values must be one of {*3D*,
       *2D*, *None*}. Default: *2D*.
   * - *nn_plotted*
     - Number of nearest neighbors plotted, default: 4.
   * - *fitting_mode*
     - Optimization method used to fit the structure counts. Values must be
       one of {*coarse-to-fine*, *bayesian*, *brute-force*}. Default:
       *bayesian*.
   * - *le_fitting*
     - 0 if standard SPINNA is run, 1 if labeling efficiency fitting is to be
       performed. If the column is not provided, standard SPINNA is run. When
       set to 1:

       - monomer A, monomer B and heterodimer structures are built internally
         for each candidate ``distances`` value;
       - label uncertainty is fit per target from the comma-separated
         candidates in ``label_unc_TARGET``;
       - the per-target LE is recovered from the fitted structure proportions;
       - exactly two ``exp_data_*`` columns must be present; the first maps to
         ``target_a``;
       - with ``-b/--bootstrap``, each LE is given with its uncertainty
         (mean +/- s.d.), see :ref:`spinna-le-fitting`.

       For more details, see
       `Hellmeier, Strauss, et al. Nature Methods, 2024 <https://doi.org/10.1038/s41592-024-02242-5>`_.
   * - *distances*
     - Comma-separated list of candidate heterodimer distances in nm (e.g.,
       ``"5,10,15,20"``). A single value fixes the distance. Required when
       ``le_fitting=1``; ignored otherwise.
