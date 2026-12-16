nanoTRON
========

The training module uses the multi-layer perceptron (MLP) of
`scikit-learn <https://scikit-learn.org>`_ to train an artificial neural
network (ANN).
If you use nanoTRON, please cite the publication:

- A Auer, M T Strauss, S Strauss, and R Jungmann. "nanoTRON: a Picasso module
  for MLP-based classification of super-resolution data". Bioinformatics,
  2020. doi:
  `10.1093/bioinformatics/btaa154 <https://academic.oup.com/bioinformatics/advance-article/doi/10.1093/bioinformatics/btaa154/5799075#supplementary-data>`_

Detailed recommendations for the use of nanoTRON can be found in the
`supplementary information <https://oup.silverchair-cdn.com/oup/backfile/Content_public/Journal/bioinformatics/PAP/10.1093_bioinformatics_btaa154/1/btaa154_supplementary-data.pdf?Expires=1588259001&Signature=BrtT3NkXnq5HlrZOHhyUg5qjDv7r2ctqCeVa8eN71N8cNfJvWXBe7Lealg7lZgQAjETLTO8DRNSRN9lYWZk8ZI85fAtkAjtDlmmWxadqRkhnYxQd2uXOaaHJcHOvMsLGHbTh0jRHd2AEWtHer8rBn1ejbLBhLz-t3UHf8tBqJqk44CCSpce9wygh-KH0n3TxXB4pj~R59OVn3RDI-vMpEz-XOnmYnwrSvMYGdyAgY8DZKv~Qe4Tu7WeSaHHbNPTLQwRAoEIumRGPQejJIAdem6AYUopk-2ZfLjbGua6Y3bDyRwSi0m9GLTfHXinyVTtwF~~CKFQ6su~vZkN9mbhDLA__&Key-Pair-Id=APKAIE5G5CRDK6RD3PGA>`_.

.. figure:: /images/nanotron.png
   :width: 740px
   :class: screenshot only-light
   :alt: Picasso nanoTRON main window with picked DNA origami loaded and the Predict, Export Structures and Export boxes, next to the Train Model window with one of two training files loaded, the image parameters and the perceptron settings

   The main window of ``Picasso: nanoTRON`` with picked localizations loaded
   (left) and the ``Train Model`` window with the first training file loaded
   (right).

.. figure:: /images/nanotron-dark.png
   :width: 740px
   :class: screenshot only-dark
   :alt: Picasso nanoTRON main window with picked DNA origami loaded and the Predict, Export Structures and Export boxes, next to the Train Model window with one of two training files loaded, the image parameters and the perceptron settings

   The main window of ``Picasso: nanoTRON`` with picked localizations loaded
   (left) and the ``Train Model`` window with the first training file loaded
   (right).

nanoTRON Train
--------------
Train a MLP model for nanopattern prediction using nanoTRON.

1. In ``Picasso: nanoTRON``, select ``Tools`` > ``Train Model`` to open the training user interface.
2. Set the number of different classes of the model (at least two) via ``Number of Classes`` and press ``Generate Data Set``.
3. Load all the training files via the various buttons ``Load File``. Grayed out buttons indicate that the data set slot is loaded.
4. Name every data set (class) with a unique name.
5. Set up the image parameters in the box ``Image Parameter``:

   - Set the size of the rendered pixels via ``Display pixel size (nm)``.
     It determines the resolution of the training images. We recommend a
     coarser pixel than the data would allow, for better generalization. The
     model ``.yaml`` records it as ``Display pixel size (nm)`` and the pick
     size as ``Pick Diameter (nm)`` (models trained before Picasso 1.0
     recorded ``Oversampling`` and ``Pick Diameter`` in camera pixels; they
     are converted when loaded, see :ref:`files-legacy`). The training files
     need circular picks; of picks with different diameters, the largest is
     used, so that every pick fits into the images. Files picked with other
     shapes, or with a mix of shapes, record no pick diameter and are
     refused.
   - Augment the training data sets via the check button
     ``Expand Training Set``. Here every data set point is rotated eleven
     times.
   - Exemplary training data images can be exported via
     ``Export Image Subset``.

6. If the data is loaded and the image parameters are set, press ``Prepare Data`` to convert the localization (molecule) tables into images.
7. Set up the MLP in the box ``Perceptron``:

   - Set the number of hidden layers via ``Hidden Layers``.
   - The number of nodes in every layer can be set via ``Nodes``.
   - Choose the type of training algorithm via the dropdown box ``Solver``. We
     recommend using ``adam``.
   - Choose the activation function of the layer via the dropdown box
     ``Activation``. Note, the activation function can only be set for the
     whole network.

8. Set up the training in the box ``Training``. Set the maximum number of iterations (epochs) via the box ``Iterations``. Set the learning rate via ``Learning Rate`` (only necessary if SGD solver is chosen).
9. To start the training, press ``Train Model``. Depending on the CPU and the size of the training data, this can take up to a few hours.
10. When the training is finished, the learning curve and the confusion matrix can be plotted via ``Show Learning History``.
11. A summary of the achieved train and test accuracies is given at the bottom of the ``Train Model`` window.
12. Save the model for later use via ``Save Model``.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   Training uses scikit-learn directly: each pick of the training files
   (picked localizations, one ``group`` per structure) is rendered with
   ``roi_to_img`` and flattened with ``prepare_img``.

   .. code-block:: python

      import joblib
      import numpy as np
      from sklearn.neural_network import MLPClassifier
      from picasso import io, lib, nanotron

      disp_px_size = 2.6          # nm
      X, y = [], []
      for label, path in enumerate(["class0_picked.hdf5", "class1_picked.hdf5"]):
          locs, info = io.load_locs(path)
          # nm; one diameter per pick if they differ, of which the largest
          pick_diameter = np.max(lib.get_from_metadata(info, "Pick Diameter (nm)"))
          for group in locs["group"].unique():
              img = nanotron.roi_to_img(
                  locs, info, pick=int(group), pick_diameter=pick_diameter,
                  disp_px_size=disp_px_size,
              )
              X.append(nanotron.prepare_img(img, img_shape=img.shape[0], alpha=10, bg=1))
              y.append(label)

      mlp = MLPClassifier(
          hidden_layer_sizes=(500,), solver="adam", activation="relu", max_iter=400
      ).fit(np.array(X), y)
      joblib.dump(mlp, "model.sav")


nanoTRON Predict
----------------
Use a trained nanoTRON model to classify nanopatterns on new data.

.. warning::

   A nanoTRON model (``.sav``) is a scikit-learn model saved with ``joblib``,
   which uses Python's ``pickle``. Loading a model runs code stored in the
   file, and that code can do anything Picasso itself can do: read and write
   your files, use the network, start other programs. Only load models whose
   authors you trust, e.g., the default model from the Picasso
   `Zenodo record <https://doi.org/10.5281/zenodo.23669134>`_ and models you
   trained yourself. The ``.yaml`` file next to a model is read safely.

A default model is available in the Picasso `Zenodo record
<https://doi.org/10.5281/zenodo.23669134>`_: download ``picasso.rar`` and
extract it, which puts ``default_model.sav`` and ``default_model.yaml`` into
the same folder (the archive holds other files as well). It classifies DNA
origami into the digits 1, 2 and 3 and the 20 nm grid, was trained with a
pick diameter of 130 nm and a display pixel size of 2.6 nm, and was saved
with scikit-learn 0.21.3, so it may not load with every scikit-learn
version.

1. Load the model via ``Tools`` > ``Train Model``. The different classes should now be listed on the right side.
2. Drag and drop the Picasso localization table file (HDF5) that should be used for prediction into the large gray box. If the file was loaded correctly, the box displays the image.
3. Start the classification via the button ``Predict``. If the model ``.yaml``
   does not record the pick diameter or the display pixel size the model was
   trained with, nanoTRON asks for them.
4. Choose the classes that should be exported in the box ``Export Structures``. By default, each class is exported.
5. Set the export parameters in the box ``Export``:

   - The distribution of the prediction probability can be plotted via the
     button ``Show Probabilities``.
   - Optionally, set a probability filter via the check button
     ``Filter Probabilities``.
   - Optionally, enable the additional export of the pick regions via the check
     button ``Export Pick Regions``.
   - Choose if the new localization files, segmented by the classified
     nanopatterns, should be regrouped via the check button
     ``Regroup Export Files``. Note, the group id in every exported file then
     starts with 0. Identification of picks in the original file will be lost.

.. dropdown:: Python
   :icon: code
   :class-container: api-example

   ``predict_structure`` returns the class and the probabilities of one
   pick.

   .. code-block:: python

      import joblib
      from picasso import io, nanotron

      mlp = joblib.load("model.sav")
      locs, info = io.load_locs("movie_locs_picked.hdf5")
      for group in locs["group"].unique():
          pred, proba = nanotron.predict_structure(
              mlp, locs, info, pick=int(group),
              pick_diameter=pick_diameter, disp_px_size=disp_px_size,
          )
          print(group, pred[0], proba.max())
