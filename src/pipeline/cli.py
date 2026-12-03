import argparse
from src.pipeline.session import Pipeline


def main(command):
    parser = argparse.ArgumentParser(description=f"{command.title()} an ECR4AD experiment.")
    parser.add_argument("--stage", choices=(1, 2), type=int)
    parser.add_argument("--experiment", help="E1 through E6, all, or one model ID")
    parser.add_argument("--settings", help="YAML settings overrides")
    parser.add_argument("--work-dir", help="Writable folder for results and cache")
    parser.add_argument("--input-dir", help="Folder containing datasets, weights, or saved reports")
    parser.add_argument("--eval-mode", choices=("fresh", "reuse_only", "reuse_or_run"))
    parser.add_argument("--smoke", action="store_true", help="Use the isolated two-iteration run")
    if command == "train":
        parser.add_argument("--inspect", action="store_true", help="Fetch and inspect selected checkpoints")
    args = parser.parse_args()
    overrides = {"action": "train" if command == "train" else "checkpoint"}
    if command == "train" and args.inspect:
        overrides.update(action="checkpoint", fetch_checkpoints=True)
    if args.eval_mode:
        overrides["eval_mode"] = args.eval_mode
    if command == "visualize":
        overrides.update(eval_mode="reuse_only", publish_eval_results=False)
    if args.smoke:
        overrides["smoke_test"] = True
    project = Pipeline(
        args.stage,
        args.experiment,
        settings_file=args.settings,
        work_dir=args.work_dir,
        input_dir=args.input_dir,
        **overrides,
    )
    project.prepare_data()
    project.configure()
    if command == "train":
        project.train_or_inspect()
    else:
        # The command-line report saves figures and can run without a display.
        import matplotlib

        matplotlib.use("Agg")
        evaluated = project.evaluate()
        if not project.settings.smoke_test:
            missing = set(project.run_labels) - evaluated
            if missing:
                raise SystemExit("Evaluation incomplete for " + ", ".join(sorted(missing)))
