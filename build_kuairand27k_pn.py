#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import argparse
import os
import pickle
import random
from collections import Counter

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--raw-data-dir", required=True, help="Directory containing the two standard log CSV files")
ap.add_argument("--categories", required=True, help="Path to kuairand_video_categories.csv")
ap.add_argument("--out", default="data/kuairand_27k_pn")
ap.add_argument("--n-rows", type=int, default=5_000_000)
ap.add_argument("--history-cap", type=int, default=200)
ap.add_argument("--max-rows-per-log", type=int, default=0)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()
LOGS = [os.path.join(args.raw_data_dir, name) for name in (
    "log_standard_4_08_to_4_21_27k_part1.csv",
    "log_standard_4_08_to_4_21_27k_part2.csv")]
CATS = args.categories
CAP = args.history_cap

random.seed(args.seed)
os.makedirs(args.out, exist_ok=True)


us_, vs_, ts_, cs_ = [], [], [], []
for path in LOGS:
    rows_read = 0
    for ch in pd.read_csv(
        path,
        usecols=["user_id", "video_id", "time_ms", "is_click"],
        dtype={"user_id": "int32", "video_id": "int64", "time_ms": "int64", "is_click": "int8"},
        chunksize=5_000_000,
    ):
        us_.append(ch.user_id.to_numpy())
        vs_.append(ch.video_id.to_numpy())
        ts_.append(ch.time_ms.to_numpy())
        cs_.append(ch.is_click.to_numpy())
        rows_read += len(ch)
        if args.max_rows_per_log and rows_read >= args.max_rows_per_log:
            break
u = np.concatenate(us_); v = np.concatenate(vs_); t = np.concatenate(ts_); c = np.concatenate(cs_)
del us_, vs_, ts_, cs_
order = np.argsort(t, kind="stable")[-args.n_rows:]
u, v, t, c = u[order], v[order], t[order], c[order]
del order


assert t.max() < (1 << 42) and u.max() < (1 << 20)
key = (u.astype(np.int64) << 42) | t
ck_order = np.flatnonzero(c == 1)
ck_order = ck_order[np.argsort(key[ck_order], kind="stable")]
ck_key = key[ck_order]
ck_v, ck_t = v[ck_order], t[ck_order] // 1000
hend = np.searchsorted(ck_key, key, side="left")
ustart = np.searchsorted(ck_key, u.astype(np.int64) << 42, side="left")
hstart = np.maximum(ustart, hend - CAP)
hlen = hend - hstart
keep = np.flatnonzero(hlen > 0)


n_keep = len(keep)
n_tr = n_keep * 8 // 10
n_va = n_keep // 10
splits = {"train": keep[:n_tr], "valid": keep[n_tr:n_tr + n_va], "test": keep[n_tr + n_va:]}


need_v = np.unique(np.concatenate([v[keep], ck_v]))
cat = pd.read_csv(CATS, usecols=["final_video_id", "first_level_category_name"],
                  dtype={"final_video_id": "int64", "first_level_category_name": "object"})
cat = cat[cat.final_video_id.isin(need_v)]
cmap = dict(zip(cat.final_video_id.to_numpy(), cat.first_level_category_name.to_numpy()))
del cat
for name in set(x for x in cmap.values() if isinstance(x, str)):
    assert "," not in name and "\t" not in name, name


def cate_of(vid):
    x = cmap.get(vid)
    return x if isinstance(x, str) and x else "default_cat"


cate_str = {int(x): cate_of(int(x)) for x in need_v}


ck_v_s = [str(int(x)) for x in ck_v]
ck_c_s = [cate_str[int(x)] for x in ck_v]
ck_t_s = [str(int(x)) for x in ck_t]
tsec = t // 1000
cnt_user, cnt_item, cnt_cate = Counter(), Counter(), Counter()
for s, idx in splits.items():
    rows = idx.tolist()
    if s == "train":
        random.shuffle(rows)
    with open(os.path.join(args.out, f"{s}_data"), "w", buffering=1 << 22) as f:
        for p in rows:
            lo, hi = int(hstart[p]), int(hend[p])
            item = int(v[p])
            f.write(f"{int(c[p])}\t{int(u[p])}\t{item}\t{cate_str[item]}\t{int(tsec[p])}\t"
                    f"{','.join(ck_v_s[lo:hi])}\t{','.join(ck_c_s[lo:hi])}\t{','.join(ck_t_s[lo:hi])}\n")
    cnt_user.update(map(int, u[idx]))
    cnt_item.update(map(int, v[idx]))



mark = np.zeros(len(ck_key) + 1, np.int32)
np.add.at(mark, hstart[keep], 1)
np.add.at(mark, hend[keep], -1)
ref = np.cumsum(mark)[:-1] > 0
cnt_item.update(map(int, ck_v[ref]))
for x, k in cnt_item.items():
    cnt_cate[cate_str[x]] += k
user_vocab = {str(k): i for i, (k, _) in enumerate(cnt_user.most_common())}
item_vocab = {"default_mid": 0}
for k, _ in cnt_item.most_common():
    item_vocab[str(k)] = len(item_vocab)
cate_vocab = {"default_cat": 0}
for k, _ in cnt_cate.most_common():
    if k != "default_cat":
        cate_vocab[k] = len(cate_vocab)
for name, voc in (("user_vocab", user_vocab), ("item_vocab", item_vocab), ("category_vocab", cate_vocab)):
    with open(os.path.join(args.out, name + ".pkl"), "wb") as f:
        pickle.dump(voc, f)
