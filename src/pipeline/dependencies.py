"""Use the libraries Kaggle provides, installing missing or incompatible requirements."""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import subprocess
import sys


def prepare_kaggle_environment(project_root):
    if not Path("/kaggle/working").is_dir():
        return
    from packaging.requirements import Requirement

    # Either OpenCV wheel provides cv2 in a Kaggle image.
    alternatives = {"opencv-python-headless": ("opencv-python", "opencv-contrib-python-headless",
                                               "opencv-contrib-python")}
    missing = []
    for entry in (project_root / "requirements.txt").read_text().splitlines():
        if not entry.strip() or entry.startswith("#"):
            continue
        requirement = Requirement(entry)
        for name in (requirement.name, *alternatives.get(requirement.name, ())):
            try:
                if version(name) in requirement.specifier:
                    break
            except PackageNotFoundError:
                continue
        else:
            missing.append(entry)
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
