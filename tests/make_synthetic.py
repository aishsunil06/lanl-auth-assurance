"""Generate a small synthetic authentication dataset in the real schema.

The study's input is the LANL `auth.txt.gz`, which sits behind a registration
form, so CI cannot run the real pipeline. This builds a dataset with the same
schema and the same *shape* of structure the audit depends on — many days, a
dominant red team source host, business-hours and off-hours activity — so the
pipeline can be exercised end to end on every push.

It is deliberately not a model of the real data. It is the smallest thing that
makes the pipeline's assumptions true, so that a crash in CI means the code
broke rather than the fixture being unrealistic.
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SECONDS_PER_DAY = 86400

SCHEMA = pa.schema(
    [
        ("time", pa.int32()),
        ("day", pa.int16()),
        ("src_user", pa.string()),
        ("dst_user", pa.string()),
        ("src_comp", pa.string()),
        ("dst_comp", pa.string()),
        ("auth_type", pa.string()),
        ("logon_type", pa.string()),
        ("orientation", pa.string()),
        ("success", pa.bool_()),
        ("is_redteam", pa.bool_()),
    ]
)

#: The audit holds out the host most red team events originate from, so the
#: fixture needs one host to dominate the way C17693 does in the real data.
DOMINANT_HOST = "C1000"


def build(
    path,
    days: int = 40,
    users: int = 40,
    hosts: int = 25,
    events_per_day: int = 400,
    redteam_per_day: int = 6,
    dominant_share: float = 0.9,
    seed: int = 7,
):
    rng = np.random.default_rng(seed)
    columns: dict[str, list] = {name: [] for name in SCHEMA.names}

    for day in range(days):
        n = events_per_day
        # Most traffic in business hours, a tail outside them, which is what
        # the hour-of-day features in aggregate.py key on.
        hours = np.where(
            rng.random(n) < 0.8,
            rng.uniform(8, 18, n),
            rng.uniform(0, 24, n),
        )
        times = (day * SECONDS_PER_DAY + hours * 3600).astype(np.int32)
        src_users = [f"U{i}@DOM1" for i in rng.integers(0, users, n)]
        src_comps = [f"C{2000 + i}" for i in rng.integers(0, hosts, n)]
        dst_comps = [f"C{3000 + i}" for i in rng.integers(0, hosts, n)]
        flags = [False] * n

        # Red team hops: mostly from the dominant host, a few from elsewhere,
        # so holding that host out leaves something behind to measure.
        for _ in range(redteam_per_day):
            from_dominant = rng.random() < dominant_share
            times = np.append(
                times,
                np.int32(day * SECONDS_PER_DAY + rng.uniform(0, 24) * 3600),
            )
            src_users.append(f"U{rng.integers(0, users)}@DOM1")
            src_comps.append(
                DOMINANT_HOST if from_dominant else f"C{2000 + rng.integers(0, hosts)}"
            )
            dst_comps.append(f"C{3000 + rng.integers(0, hosts)}")
            flags.append(True)

        total = len(flags)
        columns["time"] += list(times)
        columns["day"] += [np.int16(day)] * total
        columns["src_user"] += src_users
        columns["dst_user"] += src_users
        columns["src_comp"] += src_comps
        columns["dst_comp"] += dst_comps
        columns["auth_type"] += ["Kerberos"] * total
        columns["logon_type"] += ["Network"] * total
        columns["orientation"] += ["LogOn"] * total
        columns["success"] += [True] * total
        columns["is_redteam"] += flags

    table = pa.table(columns, schema=SCHEMA)
    pq.write_table(table, path)
    return table.num_rows


if __name__ == "__main__":
    import sys

    out = sys.argv[1] if len(sys.argv) > 1 else "data/synthetic_auth.parquet"
    print(f"wrote {build(out):,} rows to {out}")
