from pathlib import Path
from types import SimpleNamespace
import yaml

from src.pipeline.paths import SOURCE, enable_original_imports
from src.pipeline.catalog import select
from src.pipeline.artifacts import Artifacts


class Pipeline:
    def __init__(
        self,
        stage=None,
        experiment=None,
        *,
        settings_file=None,
        work_dir=None,
        input_dir=None,
        **overrides,
    ):
        defaults = yaml.safe_load((SOURCE / "configs/settings.yaml").read_text())
        if settings_file:
            overrides = {**yaml.safe_load(Path(settings_file).read_text()), **overrides}
        if stage is not None:
            overrides["stage"] = stage
        if experiment is not None:
            overrides["pipeline_experiment"] = experiment
        unknown = overrides.keys() - defaults.keys()
        if unknown:
            raise ValueError(f"Unknown settings: {sorted(unknown)}")
        self.settings = SimpleNamespace(**{**defaults, **overrides})
        if self.settings.backup_every_epochs < 1:
            raise ValueError("backup_every_epochs must be at least one.")
        if self.settings.eval_mode not in {"reuse_only", "reuse_or_run", "fresh"}:
            raise ValueError("Choose reuse_only, reuse_or_run, or fresh.")
        if self.settings.train_device not in {"auto", "cpu"}:
            raise ValueError("Choose auto or cpu for train_device.")
        kaggle = Path("/kaggle/working").is_dir()
        self.root = Path(
            work_dir or ("/kaggle/working/ECR4AD-Project" if kaggle else SOURCE / "work")
        ).resolve()
        self.input_dir = Path(input_dir or ("/kaggle/input" if kaggle else SOURCE / "inputs")).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.catalog = yaml.safe_load((SOURCE / "configs/experiments.yaml").read_text())
        select(self)
        self.artifacts = Artifacts(
            self.settings,
            self.root,
            self.input_dir,
            Path(self.settings.artifacts_manifest or SOURCE / "configs/artifacts.yaml"),
        )
        enable_original_imports()
        self.run_queue = None
        self.mnist_checkpoint_validators = {}
        self.data_ready = False

    def prepare_data(self):
        if self.settings.stage == 1:
            from src.data.prepare_bmad import prepare
        else:
            from src.data.prepare_mnist import prepare
        prepare(self)
        self.data_ready = True

    def configure(self):
        if not self.data_ready:
            raise RuntimeError("Run prepare_data() first.")
        if self.settings.stage == 1:
            from src.pipeline.configure_bmad import configure
        else:
            from src.pipeline.configure_mnist import configure
        self.run_queue = [configure(self, name) for name, *_ in self.selected_runs]

    def train_or_inspect(self):
        if self.run_queue is None:
            raise RuntimeError("Run configure() first.")
        from src.training.manager import run_selected

        run_selected(self)

    def evaluate(self):
        if self.run_queue is None:
            raise RuntimeError("Run configure() first.")
        if self.settings.smoke_test:
            print("Smoke run completed. Held-out evaluation is for full checkpoints.")
            return
        if self.settings.stage == 1:
            from src.evaluation.bmad import evaluate
        else:
            from src.evaluation.mnist import evaluate
        return evaluate(self)
