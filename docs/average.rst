Average
=======

``Picasso: Average`` aligns picked structures (see :ref:`render-picking`)
onto each other and displays
their average image. The averaging module uses 2D cross-correlation to
determine the rotational and translational offset.

.. figure:: /images/average.png
   :width: 420px
   :class: screenshot only-light
   :alt: Picasso Average window showing the average image of aligned DNA origami structures, a grid of twelve binding sites

   The average image of picked structures in ``Picasso: Average``.

.. figure:: /images/average-dark.png
   :width: 420px
   :class: screenshot only-dark
   :alt: Picasso Average window showing the average image of aligned DNA origami structures, a grid of twelve binding sites

   The average image of picked structures in ``Picasso: Average``.

Particle averaging
------------------

1. In :doc:`render`, pick structures to be averaged.
2. Save the picked localizations by selecting
   ``File > Save picked localizations``.
3. Load the resulting file with picked localizations into
   ``Picasso: Average`` by selecting ``File > Open`` or dragging and dropping
   it into the window. It will start a parallel pool to increase computational
   speed.
4. ``Picasso: Average`` will immediately perform a center-of-mass alignment of
   the picked structures and display an average image. Rotational and
   translational alignment will follow in the next steps.
5. Select ``Process > Parameters`` and adjust the ``Display pixel size (nm)``
   parameter. We recommend choosing the highest number at which the average
   image still appears smooth.

   Low display pixel size results in substantial computational time and can
   cause artifacts. Hence, it might be useful to first use high values to
   generate a less-refined average image and then perform subsequent averaging
   steps with lower values for optimized resolution.
6. Adjust the number of average iterations in the ``Iterations`` field. In most
   cases, a value of 10 is more than sufficient. If you are unsure about the
   computational time of the process, choose one iteration as a starting
   point. More iterations can be added later by repeating the processing steps.

   After a certain number of iterations, the average image will converge,
   meaning that it will not change with more iterations.
7. Select ``Process > Average`` to perform particle averaging with the current
   display pixel size for the set number of iterations. This step can be
   repeated with different settings. The program will use the current average
   image as a starting point.
8. Once the average image has converged, save the transformed localizations by
   selecting ``File > Save``. The resulting HDF5 localization file contains the
   aligned localizations in the center of the movie dimensions. It can be
   loaded like any other HDF5 localization file into ``Picasso: Render``.

   The metadata of the saved file record the averaging: every
   ``Process > Average`` run since the file was opened adds an ``Average``
   entry with its ``Display pixel size (nm)`` and ``Iterations``, so the
   whole sequence of steps can be reproduced (see :ref:`files-metadata-settings`).

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   ``average`` needs the ``group`` column of picked localizations. It
   starts worker processes, so in a script keep the call inside ``if
   __name__ == "__main__":``.

   .. code-block:: python

      from picasso import average, io

      if __name__ == "__main__":
          locs, info = io.load_locs("movie_locs_picked.hdf5")
          avg_locs, avg_info = average.average(
              locs, info,
              display_pixel_size=5.0,
              iterations=10,
              return_shifted_locs=True,
              progress="console",
          )
          io.save_locs("movie_locs_picked_avg.hdf5", avg_locs, avg_info)


.. tip::

   If you experience that one localization spot is overemphasized, try again
   with higher display pixel size and few iterations. The 2D cross-correlation
   is prone to lock in bright spots.
