"""Numeric hyperparameters for the single supported IGTF architecture."""

import math
from pathlib import Path
import yaml

INTEGER_PARAMETERS = {
    "epochs",
    "batch_size",
    "EARLY_STOP",
    "max_seq_length",
    "item_embedding_dim",
    "cate_embedding_dim",
    "user_embedding_dim",
    "att_heads",
    "head_dim",
    "short_dim",
    "dp_kernel_heads",
    "dp_rel_dim",
    "dp_scales",
    "dp_hg_window",
    "dp_scan_heads",
    "dp_scan_dim",
    "dp_scan_aug_nmin",
    "dp_scan_aug_nmax",
}
FLOAT_PARAMETERS = {
    "learning_rate",
    "init_value",
    "embed_l2",
    "layer_l2",
    "dp_scan_aug_w",
    "dp_scan_aug_margin",
}
PARAMETERS = INTEGER_PARAMETERS | FLOAT_PARAMETERS | {"layer_sizes"}
PATH_PARAMETERS = {
    "user_vocab",
    "item_vocab",
    "cate_vocab",
    "MODEL_DIR",
    "SUMMARIES_DIR",
}


def validate_parameters(values, *, runtime=False):
    """Reject selectors and invalid values rather than silently accepting variants."""
    if not isinstance(values, dict):
        raise ValueError("Configuration must be a mapping of numeric hyperparameters.")
    unknown = set(values) - PARAMETERS - (PATH_PARAMETERS if runtime else set())
    missing = PARAMETERS - set(values)
    if unknown:
        raise ValueError(
            "Unsupported parameters (model variants are unavailable): "
            + ", ".join(sorted(unknown))
        )
    if missing:
        raise ValueError("Missing hyperparameters: " + ", ".join(sorted(missing)))
    for key in INTEGER_PARAMETERS:
        if type(values[key]) is not int or values[key] <= 0:
            raise ValueError(key + " must be a positive integer.")
    for key in FLOAT_PARAMETERS:
        val = values[key]
        if type(val) not in (int, float) or not math.isfinite(val):
            raise ValueError(key + " must be a finite number.")
        if key in {"embed_l2", "layer_l2", "dp_scan_aug_margin"}:
            if val < 0:
                raise ValueError(key + " must be nonnegative.")
        elif val <= 0:
            raise ValueError(key + " must be positive.")
    widths = values["layer_sizes"]
    if (
        not isinstance(widths, list)
        or not widths
        or any(type(x) is not int or x <= 0 for x in widths)
    ):
        raise ValueError("layer_sizes must be a nonempty list of positive integers.")
    if values["dp_scan_aug_nmin"] > values["dp_scan_aug_nmax"]:
        raise ValueError("dp_scan_aug_nmin must not exceed dp_scan_aug_nmax.")


def load_hparams(config_file, data_dir, output_dir):
    from recommenders.models.deeprec.deeprec_utils import HParams

    config = yaml.safe_load(Path(config_file).read_text())
    validate_parameters(config)
    data, output = Path(data_dir).resolve(), Path(output_dir).resolve()
    config.update(
        user_vocab=str(data / "user_vocab.pkl"),
        item_vocab=str(data / "item_vocab.pkl"),
        cate_vocab=str(data / "category_vocab.pkl"),
        MODEL_DIR=str(output / "saved_models"),
        SUMMARIES_DIR=str(output / "saved_summaries"),
    )
    return HParams(config)
