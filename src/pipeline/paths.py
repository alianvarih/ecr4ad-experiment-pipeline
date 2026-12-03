"""The upstream project uses top-level imports such as networks and models."""

from pathlib import Path
import os
import sys
import types

SOURCE = Path(__file__).resolve().parents[2]


def enable_original_imports():
    original = SOURCE / "original_ecr4ad"
    for folder in (original, original / "networks"):
        if str(folder) not in sys.path:
            sys.path.append(str(folder))
    # Import tile loaders without initializing the optional whole-slide libraries.
    if "dataloader" not in sys.modules:
        package = types.ModuleType("dataloader")
        package.__path__ = [str(original / "dataloader")]
        sys.modules["dataloader"] = package
    os.environ.setdefault("XFORMERS_DISABLED", "1")
