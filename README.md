# ECR4AD experiments

Start with `ecr4ad-experiment-pipeline.ipynb`. It has six short steps, from choosing an experiment to viewing its results. The code for each step lives in ordinary Python files. You can read and edit the MNIST loader directly in [src/data/mnist.py](src/data/mnist.py).

For notebook settings, matching terminal commands, and the expected output for all nine tests, open [TEST_CONFIGURATIONS.txt](TEST_CONFIGURATIONS.txt).

## Run on Kaggle

1. Import the notebook into Kaggle. Attach the supplied `ECR4AD-Presentation.zip` or its extracted project folder as one input. This gives Kaggle the Python files the notebook imports.
2. To **view an existing result**, set `STAGE = 2`, `PIPELINE_EXPERIMENT = "E2"`, `ACTION = "checkpoint"`, and `EVAL_MODE = "reuse_only"` in the first cell. Run the cells in order. This example compares four MNIST models. Choose stage 1 for BMAD.
3. For automatic downloads, enable Internet. The dataset links are in [configs/artifacts.yaml](configs/artifacts.yaml). The project can also read attached datasets, weights, checkpoints, and evaluation reports. It prepares the selected dataset to identify the split used for the report. A compatible saved report supplies the scores and figures without running model inference.
4. To **train or resume**, use `ACTION = "train"` and choose a CUDA GPU for faster training. With no CUDA GPU, training runs on CPU. Set `TRAIN_DEVICE = "cpu"` to force it. The manager checks the selected runs for checkpoints. An incomplete compatible checkpoint supplies the starting point. A completed one is reused. If a checkpoint download fails, read the recovery message before proceeding with a fresh run. For a two-update trial, choose a single model, set `SMOKE_TEST = True` and use a new `RUN_TAG`.
5. Set `KAGGLE_USERNAME` to your own account and configure credentials before publishing. Set `AUTO_BACKUP = False` and `PUBLISH_EVAL_RESULTS = False` to keep new outputs local. Existing public reports can still be used.

The setup cell prints the project path it found. It accepts both an extracted folder and a ZIP with any filename. If multiple project copies are mounted, set `PROJECT_INPUT` in the first cell to the full path of the intended folder or ZIP.

After changing the settings cell, rerun the following cells in order. `EVAL_MODE = "fresh"` scores a completed model again. `"reuse_or_run"` first checks for a compatible report and scores the model if needed. Fresh evaluation supports CPU and CUDA. Full CLIP evaluation on CPU can take considerable time. Kaggle writes its working data under `/kaggle/working/ECR4AD-Project`. Its download cache belongs to that working session.

## Run from a terminal

Use Python 3.11 or later with a compatible PyTorch/torchvision installation. Run these commands from the extracted project directory. For a local notebook, open the notebook in a Jupyter environment using that same Python installation.

```sh
python -m pip install -r requirements.txt
python visualize.py --stage 2 --experiment E2
python eval.py --stage 1 --experiment E5 --eval-mode reuse_only
python train.py --inspect --settings configs/tests/fetch_checkpoint.yaml
python train.py --settings configs/tests/cpu_smoke.yaml
python -m unittest discover -s tests -v
```

`visualize.py` reads saved reports and regenerates the requested comparison. `train.py` prefers CUDA and falls back to CPU. Each command accepts `--input-dir`, `--work-dir`, and `--settings`. A settings file can override individual keys from [the defaults](configs/settings.yaml). Local outputs default to `work/results/` and downloaded files to `work/.artifact-cache/`.

The supplied [test presets](configs/tests/) use a blank Kaggle username and disable uploads. To check local training, run the CPU smoke command twice. The first run with a fresh tag saves two updates. The second reads that checkpoint and skips training. Remote inputs require internet and permission to download the dataset.
# ecr4ad-experiment-pipeline
