from src.models.factory import build_model


def eval_audit_e3_optimizer(name, cfg, model, state):
    expected_flags = {
        "e3_bottleneck_frozen_decoder_trainable": (False, True),
        "e3_bottleneck_trainable_decoder_frozen": (True, False),
        "e3_both_trainable": (True, True),
    }
    if name not in expected_flags:
        return ""
    flags = tuple(
        cfg.get(f"film_{location}_trainable", cfg.get("film_trainable"))
        for location in ("bottleneck", "decoder")
    )
    if flags != expected_flags[name]:
        raise ValueError(f"Saved FiLM flags are {flags}, expected {expected_flags[name]}.")
    expected_parameters = list(model.bottleneck.parameters()) + list(model.decoder.parameters())
    optimizer = state["optimizer"]
    param_ids = [param_id for group in optimizer["param_groups"] for param_id in group["params"]]
    for enabled, module in zip(flags, (model.film_in, model.film_dec)):
        if enabled:
            expected_parameters.extend(module.parameters())
    if len(param_ids) != len(expected_parameters) or len(set(param_ids)) != len(param_ids):
        raise ValueError(
            f"Saved optimizer has {len(param_ids)} parameter tensors, expected {len(expected_parameters)}."
        )
    for param_id, parameter in zip(param_ids, expected_parameters):
        moment = optimizer["state"].get(param_id, {}).get("exp_avg")
        if moment is None or moment.shape != parameter.shape:
            raise ValueError(
                f"Optimizer moment for tensor {param_id} is missing or has an unexpected shape."
            )
    count = sum(
        p.numel()
        for enabled, module in zip(flags, (model.film_in, model.film_dec))
        if enabled
        for p in module.parameters()
    )
    message = f"Saved FiLM flags and optimizer layout match; {count:,} FiLM parameters expected to be trainable"
    return message


def eval_build_model(name, cfg):
    expected_backbone = "dinov2reg_vit_small_14" if name == "e6_dinov2" else "conch"
    expected_ecr = name not in {"no_ecr", "e1_dinomaly_8l", "e2_middle_8l"}
    if (cfg["dataset"], cfg["backbone"], cfg["image_size"], cfg["total_iters"], cfg["enable_ecr"]) != (
        "Camelyon16BMAD",
        expected_backbone,
        224,
        15900,
        expected_ecr,
    ):
        raise ValueError("Saved YAML does not match the expected BMAD experiment/backbone.")
    if name.startswith("e3_") and cfg.get("film_placement") != "both":
        raise ValueError("Expected both FiLM locations active for this E3 checkpoint.")

    return build_model(cfg)
