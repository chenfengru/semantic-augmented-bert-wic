README
=====

This project trains and evaluates BERT-based text classification models with
an optional lattice/latent-semantic feature encoder.

Main files
----------
- train.py: runs AG News classification on a subset of the Hugging Face AG News
  dataset. It saves results_baseline.json or results_lattice.json and the best
  checkpoint.
- train_wic.py: runs baseline and lattice experiments on the SuperGLUE WiC
  dataset. It saves checkpoint_wic_baseline.pt and checkpoint_wic_lattice.pt.
- config.py: contains model, training, and lattice settings.
- models/: contains the baseline BERT classifier and BERT+lattice classifier.
- utils/: contains dataset loading helpers, lattice features, metrics, and seed
  setup.
- analysis.ipynb and analysis_wic.ipynb: notebooks for result analysis.

Dependencies
------------
Use Python 3.10 or later. Install the required packages:

pip install torch transformers datasets scikit-learn numpy tqdm

Optional, for running the notebooks:

pip install jupyter matplotlib pandas

The code downloads pretrained BERT and datasets from Hugging Face, so an
internet connection is required the first time it is run.

How to run
----------
From the project root directory:

python train.py

By default, train.py uses the baseline model on AG News because
Config.use_lattice is set to False in config.py. To run the lattice model,
change use_lattice to True in config.py, then run python train.py again.

To run the WiC experiments:

python train_wic.py

This script runs both baseline and lattice versions automatically.

Outputs
-------
- checkpoint_baseline.pt / checkpoint_lattice.pt: saved AG News model weights.
- results_baseline.json / results_lattice.json: AG News evaluation metrics.
- checkpoint_wic_baseline.pt / checkpoint_wic_lattice.pt: saved WiC model
  weights.

Device support
--------------
The scripts automatically use Apple MPS when available. train.py can also use
CUDA if available, otherwise CPU is used. Training on CPU will be much slower.
