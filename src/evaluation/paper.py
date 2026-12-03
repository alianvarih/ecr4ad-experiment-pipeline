# Xiao et al., IEEE TMI, DOI 10.1109/TMI.2026.3687008.
# Transcribed from the published BMAD tables on pages 3844–3845 (percentage units).
EVAL_PAPER_URL = "https://doi.org/10.1109/TMI.2026.3687008"
eval_full_scores = (94.62, 93.72, 87.72)
eval_paper_refs = {
    "e1_dinomaly_8l": (
        "IV · CONCH Ablation 1",
        (81.85, 75.98, 78.33),
        "Authors’ CONCH Ablation 1 YAML, blocks 3–10 in two groups.",
    ),
    "e2_middle_8l": (
        "IV · CONCH Ablation 2",
        (84.88, 80.80, 79.36),
        "Authors’ CONCH Ablation 2 YAML, blocks 3–10 in two groups.",
    ),
    "no_ecr": ("IV · CONCH Ablation 7", (92.71, 90.63, 86.27), "Deep targets with FiLM disabled."),
    "full_ecr": ("IV · CONCH ECR4AD", eval_full_scores, "Also reported in Tables V–VII."),
    "e4_dropout_020": ("V · Noisy Bottleneck", (92.56, 90.42, 85.65), "Dropout 0.2 alone."),
    "e4_combined": (
        "IV · CONCH Ablation 6",
        (92.22, 89.94, 85.63),
        "Related run: the authors’ Ablation 6 YAML leaves feature jitter off.",
    ),
    "e5_strided": (
        "VII · ViTAD layer selection",
        (93.00, 91.49, 85.94),
        "Matches the 3, 6, 9, 12 target blocks.",
    ),
    "e5_deep": ("VII · ECR4AD", eval_full_scores, "Deep targets 9–12."),
    "e6_dinov2": (
        "VI · ECR4AD, DINOv2Reg-S",
        (74.63, 65.06, 76.36),
        "Same backbone size. IV · DINOv2Reg-B Ablation 7 reports 72.89 / 63.17 / 75.55.",
    ),
}
eval_paper_metric_cols = ["Paper AUROC (%)", "Paper AP (%)", "Paper F1-max (%)"]


def eval_paper_reference(run_id, experiment):
    reference, values, note = eval_paper_refs.get(
        run_id, ("", (None, None, None), "No matching numerical result reported.")
    )
    if run_id == "full_ecr" and experiment in ("E4", "E5", "E6"):
        table = {"E4": "V", "E5": "VII", "E6": "VI"}[experiment]
        reference = f"{table} · CONCH ECR4AD"
        note = "Full ECR4AD reference for this comparison."
    return {
        "Paper reference": reference,
        **dict(zip(eval_paper_metric_cols, values)),
        "Comparison note": note,
        "Paper URL": EVAL_PAPER_URL if reference else "",
    }
