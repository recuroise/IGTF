"""Train and evaluate the IGTF configuration recorded in the reference log."""

import argparse
import os
from pathlib import Path
import random
import time

# Must be set before any TensorFlow import (tf.layers requires legacy Keras).
os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/kuairand_27k_pn"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/h14_sh8_noscanctx_pn")
    )
    parser.add_argument("--only-test", action="store_true")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Reference run was unseeded; optional for new experiments.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent / "configs/kuairand_27k_pn_igtf.yaml",
        help="YAML containing numeric hyperparameters only.",
    )
    args = parser.parse_args()

    # Validate external data before importing TensorFlow or creating outputs.
    data = args.data_dir.resolve()
    required = [
        data / name
        for name in ("user_vocab.pkl", "item_vocab.pkl", "category_vocab.pkl")
    ]
    missing = [str(path) for path in required if not path.is_file()]
    for split in ("train", "valid", "test") if not args.only_test else ("test",):
        folder = data / (split + "_data_shards")
        if not list(folder.glob("*.npz")):
            missing.append(str(folder / "*.npz"))
    if missing:
        parser.error("Missing external data:\n" + "\n".join(missing))

    import tensorflow as tf
    from recommenders.models.deeprec.configuration import load_hparams
    from recommenders.models.deeprec.io.sequential_iterator import SequentialIterator
    from recommenders.models.deeprec.models.sequential.igtf import IGTF

    hparams = load_hparams(args.config, data, args.output_dir)
    if args.seed is not None:
        random.seed(args.seed)
    print("Tensorflow version:", tf.__version__, flush=True)
    print(hparams, flush=True)
    model = IGTF(hparams, SequentialIterator, seed=args.seed)
    try:
        checkpoint = str(Path(hparams.MODEL_DIR) / "best_model")
        if not args.only_test:
            start = time.monotonic()
            model.fit(
                str(data / "train_data"), str(data / "valid_data"), valid_num_ngs=0
            )
            print(
                "Time cost for training is {:.2f} mins".format(
                    (time.monotonic() - start) / 60
                )
            )
            model.iterator.iter_data.clear()
        model.load_model(checkpoint)
        print(model.run_eval(str(data / "test_data"), num_ngs=0))
    finally:
        model.sess.close()


if __name__ == "__main__":
    main()
