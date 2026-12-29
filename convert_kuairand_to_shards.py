import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from recommenders.models.deeprec.deeprec_utils import load_dict  # noqa: E402
from recommenders.models.deeprec.io.sequential_iterator import (  # noqa: E402
    SequentialIterator,
)

# filled in the parent before fork(); workers share the vocab dicts COW
_PARSER = None


class _ParserShim:
    """Borrow SequentialIterator.parser_one_line without building a TF graph.

    Binding the real method (instead of copying it) keeps shard content
    bit-identical to the training parse path even if parsing changes later.
    """

    parser_one_line = SequentialIterator.parser_one_line

    def __init__(self, vocab_dir):
        self.userdict = load_dict(os.path.join(vocab_dir, "user_vocab.pkl"))
        self.itemdict = load_dict(os.path.join(vocab_dir, "item_vocab.pkl"))
        self.catedict = load_dict(os.path.join(vocab_dir, "category_vocab.pkl"))
        self.col_spliter = "\t"


def _init_parser(data_dir):
    global _PARSER
    if _PARSER is None:
        _PARSER = _ParserShim(data_dir)


def count_lines(path):
    cnt = 0
    with open(path, "r") as f:
        for _ in f:
            cnt += 1
    return cnt


def _shard_dict(rows, width, buf):
    def pad(key, dtype):
        out = np.zeros((rows, width), dtype=dtype)
        for r, a in enumerate(buf[key]):
            if len(a):
                out[r, : len(a)] = a
        return out

    return {
        "labels": np.asarray(buf["labels"], dtype=np.int8),
        "users": np.asarray(buf["users"], dtype=np.int32),
        "items": np.asarray(buf["items"], dtype=np.int32),
        "cates": np.asarray(buf["cates"], dtype=np.int16),
        "ctime": np.asarray(buf["ctime"], dtype=np.float32),
        "seqlen": np.asarray(buf["seqlen"], dtype=np.int16),
        "item_hist": pad("item_hist", np.int32),
        "cate_hist": pad("cate_hist", np.int16),
        "time_diff": pad("time_diff", np.float32),
        "tffa": pad("tffa", np.float32),
        "ttn": pad("ttn", np.float32),
        "ttn_sec": pad("ttn_sec", np.float32),
    }


def build_band(task):
    """Parse rows [row_start, row_end) in ONE sequential pass of the file.

    The band is shard-aligned; each full shard is flushed to npz as soon as
    its buffer fills, so peak worker memory is one shard.
    """
    split_path, row_start, row_end, shard_rows, out_dir, width = task
    t0 = time.time()
    parser = _PARSER
    shard_ids = []
    shard_idx0 = row_start // shard_rows
    buf = None

    def flush(rows):
        nonlocal buf
        idx = len(shard_ids) + shard_idx0
        shard = _shard_dict(rows, width, buf)
        np.savez(os.path.join(out_dir, f"shard_{idx:05d}.npz"), **shard)
        shard_ids.append(idx)
        buf = None

    with open(split_path, "r") as f:
        for i, line in enumerate(f):
            if i < row_start:
                continue
            if i >= row_end:
                break
            if buf is None:
                buf = {"labels": [], "users": [], "items": [], "cates": [],
                       "ctime": [], "seqlen": [], "item_hist": [], "cate_hist": [],
                       "time_diff": [], "tffa": [], "ttn": [], "ttn_sec": []}
            (label, user_id, item_id, item_cate, item_hist_seq, cate_hist_seq,
             current_time, t_diff, t_ffa, t_tnow, t_tnow_sec) = parser.parser_one_line(line)

            # Original code only ever consumes the LAST max_seq_length entries
            # of each sequence (_convert_data does [-this_length:]), so keeping
            # the last `width` entries is bit-identical to the parse path.
            n = min(len(item_hist_seq), width)
            buf["labels"].append(label)
            buf["users"].append(user_id)
            buf["items"].append(item_id)
            buf["cates"].append(item_cate)
            buf["ctime"].append(current_time)
            buf["seqlen"].append(n)
            buf["item_hist"].append(np.asarray(item_hist_seq[-n:], dtype=np.int32))
            buf["cate_hist"].append(np.asarray(cate_hist_seq[-n:], dtype=np.int16))
            buf["time_diff"].append(np.asarray(t_diff[-n:], dtype=np.float32))
            buf["tffa"].append(np.asarray(t_ffa[-n:], dtype=np.float32))
            buf["ttn"].append(np.asarray(t_tnow[-n:], dtype=np.float32))
            buf["ttn_sec"].append(np.asarray(t_tnow_sec[-n:], dtype=np.float32))

            if len(buf["labels"]) == shard_rows:
                flush(len(buf["labels"]))
    if buf is not None:
        flush(len(buf["labels"]))

    return shard_ids, row_end - row_start, time.time() - t0


def convert_split(data_dir, split, shard_rows, workers, width):
    split_path = os.path.join(data_dir, split)
    out_dir = split_path + "_shards"
    os.makedirs(out_dir, exist_ok=True)

    n_lines = count_lines(split_path)
    n_shards = (n_lines + shard_rows - 1) // shard_rows
    print(f"[{split}] {n_lines} lines -> {n_shards} shards of {shard_rows} rows", flush=True)

    # shard-aligned bands, one sequential scan per worker
    shards_per_band = (n_shards + workers - 1) // workers
    tasks = []
    for s0 in range(0, n_shards, shards_per_band):
        s1 = min(s0 + shards_per_band, n_shards)
        tasks.append((split_path, s0 * shard_rows, min(s1 * shard_rows, n_lines),
                      shard_rows, out_dir, width))

    done_rows = 0
    t0 = time.time()
    ctx = mp.get_context("fork")
    with ctx.Pool(min(workers, len(tasks))) as pool:
        for shard_ids, rows, dt in pool.imap_unordered(build_band, tasks):
            done_rows += rows
            print(f"[{split}] band shards {shard_ids[0]}-{shard_ids[-1]}: {rows} rows "
                  f"in {dt:.0f}s ({done_rows}/{n_lines}, {time.time() - t0:.0f}s elapsed)",
                  flush=True)

    with open(os.path.join(out_dir, "_meta.json"), "w") as f:
        json.dump({
            "split": split, "n_lines": n_lines, "n_shards": n_shards,
            "shard_rows": shard_rows, "max_seq_length": width,
            "parser": "SequentialIterator.parser_one_line",
        }, f, indent=2)
    print(f"[{split}] done: {n_lines} rows in {(time.time() - t0) / 60:.1f} min -> {out_dir}",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--vocab_dir", default=None,
                    help="dir holding user/item/category vocab pickles "
                         "(default: same as --data_dir)")
    ap.add_argument("--splits", nargs="+", default=["train_data", "valid_data", "test_data"],
                    help="split file names inside --data_dir")
    ap.add_argument("--shard_rows", type=int, default=50000)
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 4))
    ap.add_argument("--max_seq_length", type=int, default=200)
    args = ap.parse_args()

    _init_parser(args.vocab_dir or args.data_dir)  # loaded once, shared via fork
    for split in args.splits:
        convert_split(args.data_dir, split, args.shard_rows, args.workers, args.max_seq_length)


if __name__ == "__main__":
    main()
