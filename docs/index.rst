PROMISE: predicting spatial proteins from RNA and H&E images
============================================================

**PROMISE** learns a shared latent space over three measurements taken at the
same tissue spots of 10x Visium CytAssist data: **RNA counts**, a panel of
~30 surface **proteins** (antibody capture), and an **H&E microscope image**.
Because the flows are aligned spot-by-spot, a model trained this way can
reconstruct a *hidden* modality — most usefully, it predicts protein abundance
from RNA + image alone, on a sample whose proteins were never measured.

Three input "flows" are each mapped into one shared latent space ``z``; two
decoders then try to reconstruct RNA and protein from it:

.. code-block:: text

   joint RNA+image embedding (512-d, frozen STPath) ──► MlpRI ─┐
   protein panel (target-gene ENSEMBL ids)          ──► EncP  ─┼─► z ─► DecR (rebuilds RNA)
   RNA counts (ENSEMBL gene ids)                    ──► EncR  ─┘        DecP (rebuilds protein)

The ideas that make it work:

- Reconstructions are scored with a **negative binomial** loss — the natural
  probability model for count data. There is no MSE anywhere.
- Each decoder runs from *every* latent (``z_ri``, ``z_p``, ``z_r``), so the RNA
  and protein losses each average over up to three sources per spot.
- A symmetric **InfoNCE** loss pulls matching spots from different flows together
  in ``z``.
- **Modality dropout** (branches ``joint`` / ``drop_ri`` / ``drop_p`` / ``drop_r``)
  repeatedly hides one flow during training, forcing the model to predict a hidden
  modality from the remaining ones. This is exactly what enables protein prediction
  from RNA + image alone.
- All samples share one **union vocabulary** of genes and antibodies. A sample that
  never measured a feature gets a zero *plus* a presence mask, so placeholders are
  learned to be ignored rather than treated as real zeros.

Everything is driven by a single config file, ``configs/human.yaml``, and all
bundled samples are human — any ``.h5ad`` declaring a non-human organism is
rejected automatically during discovery.

Tutorials
---------

Four walkthroughs are published here:

- ``tutorial_train_and_pred_human_tonsil`` — the end-to-end workflow on human tonsil
  data: raw Visium folders through training, prediction, evaluation and spatial
  visualization.
- ``tutorial_train_and_pred_human_breast_cancer_FFPE`` — the same end-to-end workflow
  applied to human breast-cancer FFPE (formalin-fixed, paraffin-embedded) Visium data.
- ``tutorial_train_and_pred_human_breast_cancer_HER2`` — the end-to-end workflow on
  human breast-cancer HER2 Visium data, including per-protein evaluation for the
  HER2 panel.
- ``tutorial_pred_with_FM`` — predicting proteins from already-computed GigaPath
  joint embeddings with the pretrained PROMISE foundation model (no training).

.. toctree::
   :maxdepth: 2
   :caption: Tutorials

   tutorial_train_and_pred_human_tonsil
   tutorial_train_and_pred_human_breast_cancer_FFPE
   tutorial_train_and_pred_human_breast_cancer_HER2
   tutorial_pred_with_FM

The notebook is a complete, reproducible walkthrough in seven stages:

#. Setup — install dependencies, authenticate for the gated GigaPath weights.
#. Convert raw Visium folders to ``.h5ad`` (idempotent).
#. Joint RNA + image embeddings from the frozen STPath foundation model.
#. Union vocabularies and preprocessing statistics.
#. Datasets and the PROMISE model.
#. Training — up to 200 epochs with cosine decay and early stopping.
#. Prediction, per-protein Pearson evaluation, and observed-vs-predicted spatial maps.

Quick start
-----------

Install the project:

.. code-block:: bash

   pip install -r requirements.txt      # project dependencies
   pip install ipykernel mygene         # extras needed to run the tutorial

STPath embeds images with **GigaPath**, which is a gated model on Hugging Face.
Request access at
`prov-gigapath/prov-gigapath <https://huggingface.co/prov-gigapath/prov-gigapath>`_
and log in once:

.. code-block:: bash

   hf auth login

Then open ``tutorial_train_and_pred_human_tonsil.ipynb`` at the repository root and
run it top to bottom. The same steps are available as standalone scripts:

.. code-block:: bash

   python process_to_ensembl.py                 # antibody names -> Ensembl ids
   python scripts/compute_joint_embeddings.py    # frozen STPath pass, cached
   python scripts/compute_preproc_stats.py       # vocabularies + statistics
   python scripts/run_train.py --config configs/human.yaml
   python scripts/run_infer.py --model-dir runs/PROMISE_HTSL \
       --input-h5ad <sample>.h5ad --joint-cache <sample>/joint.npz \
       --output-h5ad predict_PROMISE_HTSL.h5ad

The tutorial caches expensive intermediate results, so re-running is cheap: joint
embeddings land in ``data/embeddings/<sample>/joint.npz`` and preprocessing
statistics in ``data/stats/preproc_stats.npz``, while the best checkpoint and a copy
of those statistics are written to ``runs/PROMISE_HTSL/``.

Hardware notes
--------------

Training and the frozen STPath embedding pass share one device. With
``train.device: cuda`` set but no GPU present, both fall back to CPU with a printed
notice. The GigaPath tile extraction step is the dominant cost for image-bearing
samples; samples without an image simply have no joint flow, which modality dropout
handles gracefully.

Building these docs
-------------------

The documentation build is deliberately isolated from the project environment — it
does not import ``triomics``, and therefore never needs ``torch`` or
``torch_geometric``:

.. code-block:: bash

   pip install -r docs/requirements-docs.txt
   sphinx-build -b html docs docs/_build/html

Notebooks are rendered from the outputs committed inside them; the build never
executes one. To refresh a page, run the notebook locally and commit its outputs.
Pushing to the default branch rebuilds and republishes the site automatically via
``.github/workflows/docs.yml``.

Indices and tables
------------------

* :ref:`genindex`
* :ref:`search`
