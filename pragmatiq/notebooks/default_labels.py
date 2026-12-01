"""Default-in-12-months label table for the training-session data (10k_data).

Shared by notebooks 03 and 07 so both use exactly the same labels and train/test split.

A customer gets a label at the cut date when they have a product snapshot before the cut
and at least one event before the cut. Customers already in default at the cut (the latest
pre-cut snapshot of some product is ``dpd``+ days past due) are left out. The label is 1
when any product reaches ``dpd``+ days past due in the ``horizon_months`` after the cut.

The test split is drawn only from customers the foundation model never saw in
pretraining (``pretrain_shards``); everyone else is train.

The written parquet follows pragmatiq's label-table contract (``user_id`` string,
``eval_ts`` timestamp[us], ``label`` int8), so ``api.probe`` / ``api.finetune`` read it
directly and truncate every history at ``eval_ts``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split

LABEL_SCHEMA = pa.schema([("user_id", pa.string()), ("eval_ts", pa.timestamp("us")),
                          ("label", pa.int8()), ("seen_in_pretraining", pa.bool_()),
                          ("split", pa.string())])


def find_pragmatiq_root() -> Path:
    """The pragmatiq repo, whether a notebook runs from the repo root, pragmatiq/ or notebooks/."""
    here = Path.cwd().resolve()
    for base in [here, *here.parents]:
        for cand in (base, base / "pragmatiq"):
            if (cand / "pyproject.toml").exists() and (cand / "pragmatiq" / "api.py").exists():
                return cand
    raise FileNotFoundError("pragmatiq repo not found; set the paths by hand")


def build_default_labels(raw_dir: Path, cut: pd.Timestamp, horizon_months: int = 12,
                         dpd: int = 90) -> tuple[pd.DataFrame, int]:
    """One row per eligible customer at the cut; returns (labels, n already in default)."""
    ps = pq.read_table(Path(raw_dir) / "product_snapshot",
                       columns=["customer_id", "product_id", "snapshot_date", "days_delinquent"]).to_pandas()
    ps["snapshot_date"] = pd.to_datetime(ps["snapshot_date"])
    window_end = cut + pd.DateOffset(months=horizon_months)
    if ps.snapshot_date.max() < window_end - pd.DateOffset(months=1):
        print(f"WARNING: snapshots end {ps.snapshot_date.max().date()}, "
              f"before the label window ends ({window_end.date()}); late defaults would be missed")

    before = ps[ps.snapshot_date < cut]
    window = ps[(ps.snapshot_date >= cut) & (ps.snapshot_date < window_end)]

    # the latest state of every product before the cut
    latest = before.sort_values("snapshot_date").groupby(["customer_id", "product_id"]).tail(1)
    already_in_default = set(latest.loc[latest.days_delinquent >= dpd, "customer_id"])
    defaulted = set(window.loc[window.days_delinquent >= dpd, "customer_id"])

    out = pd.DataFrame({"user_id": sorted(set(before.customer_id) - already_in_default)})
    out["label"] = out.user_id.isin(defaulted).astype("int8")
    return out, len(already_in_default)


def first_event_per_user(shard_dir: Path) -> pd.Series:
    """user_id -> time of the first event (µs), read from tokenized shards."""
    t = pq.read_table(Path(shard_dir) / "shards", columns=["user_id", "event_ts"])
    never = np.iinfo(np.int64).max  # a customer with no events never counts as having history
    first = [int(a[0]) if len(a) else never for a in t.column("event_ts").to_pandas()]
    return pd.Series(first, index=t.column("user_id").to_pylist())


def make_label_table(raw_dir: Path, shards: Path, pretrain_shards: Path, out_path: Path,
                     cut: pd.Timestamp, horizon_months: int = 12, dpd: int = 90,
                     test_share: float = 0.5, seed: int = 0, rebuild: bool = False) -> pd.DataFrame:
    """Build (or load, when ``out_path`` exists and not ``rebuild``) the label table."""
    out_path = Path(out_path)
    if out_path.exists() and not rebuild:
        print("loaded", out_path)
        return pd.read_parquet(out_path)

    labels, n_in_default = build_default_labels(raw_dir, cut, horizon_months, dpd)
    print(f"customers with a product before the cut: {len(labels) + n_in_default:,} "
          f"({n_in_default} already in default at the cut, left out)")

    # keep customers with at least one event before the cut
    first_ts = first_event_per_user(shards)
    has_history = set(first_ts[first_ts < cut.value // 1_000].index)
    dropped = int((~labels.user_id.isin(has_history)).sum())
    labels = labels[labels.user_id.isin(has_history)].reset_index(drop=True)
    print(f"left out {dropped} customers with no event before the cut")

    # test = a share of the customers the FM never saw; everyone else trains
    pretrain_users = set(pq.read_table(Path(pretrain_shards) / "shards", columns=["user_id"])
                         .column("user_id").to_pylist())
    labels["seen_in_pretraining"] = labels.user_id.isin(pretrain_users)
    unseen = labels[~labels.seen_in_pretraining]
    _, test_ids = train_test_split(unseen.user_id, test_size=test_share,
                                   stratify=unseen.label, random_state=seed)
    labels["split"] = np.where(labels.user_id.isin(set(test_ids)), "test", "train")
    labels.insert(1, "eval_ts", cut.as_unit("us"))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(labels, schema=LABEL_SCHEMA, preserve_index=False), out_path)
    print("wrote", out_path)
    return labels
