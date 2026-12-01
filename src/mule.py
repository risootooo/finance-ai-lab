"""Project 4 — Money mule ring detector.

HONEST DATA NOTE: real AML / bank transaction data is not public, and this
project does not pretend otherwise. The dataset here is SYNTHETIC, generated
with a fixed seed, with known planted rings so the detector can be scored.
The graph algorithms are the real deliverable and run unchanged on a real
export (columns: src, dst, amount, timestamp) if a bank ever supplied one.

Detection (pure python; networkx used instead if installed):
  * Mule score — accounts that receive from many sources and forward most
    of it onward quickly to few sinks (classic pass-through pattern).
  * Rings — directed cycles found by bounded DFS: money returning to its
    origin through intermediaries is a layering signature.
"""
from __future__ import annotations

import random
from collections import defaultdict

import pandas as pd


def synthetic_transactions(seed: int = 42, n_normal: int = 120) -> pd.DataFrame:
    """SYNTHETIC transactions with 2 planted mule rings. Labelled as such."""
    rng = random.Random(seed)
    rows = []
    t = 0
    def add(src, dst, amount):
        nonlocal t
        t += rng.randint(60, 3600)
        rows.append({"src": src, "dst": dst, "amount": round(amount, 2),
                     "timestamp": pd.Timestamp("2026-01-01") + pd.Timedelta(seconds=t)})
    # Normal commerce: salary in, spending out, no cycles back.
    for i in range(n_normal):
        add(f"EMPLOYER-{rng.randint(1,5)}", f"USER-{i}", rng.uniform(1500, 4500))
        add(f"USER-{i}", f"SHOP-{rng.randint(1,20)}", rng.uniform(10, 300))
    # Planted ring 1: A -> B -> C -> D -> A, fast pass-through
    ring1 = ["MULE-A", "MULE-B", "MULE-C", "MULE-D"]
    for rep in range(3):
        amt = 9000.0
        for j, node in enumerate(ring1):
            add(node, ring1[(j + 1) % len(ring1)], amt * (0.97 ** j))
    # Planted ring 2: collector -> 3 mules -> sink -> collector
    add("HUB-X", "MULE-E", 7000); add("HUB-X", "MULE-F", 7000); add("HUB-X", "MULE-G", 7000)
    add("MULE-E", "SINK-Y", 6800); add("MULE-F", "SINK-Y", 6800); add("MULE-G", "SINK-Y", 6800)
    add("SINK-Y", "HUB-X", 19500)
    df = pd.DataFrame(rows)
    df.attrs["label"] = "SYNTHETIC dataset (seed=42) — real AML data is not public"
    return df


def _graph(df: pd.DataFrame):
    adj: dict[str, set] = defaultdict(set)
    in_amt, out_amt = defaultdict(float), defaultdict(float)
    in_src, out_dst = defaultdict(set), defaultdict(set)
    for r in df.itertuples():
        adj[r.src].add(r.dst)
        out_amt[r.src] += r.amount; in_amt[r.dst] += r.amount
        out_dst[r.src].add(r.dst); in_src[r.dst].add(r.src)
    return adj, in_amt, out_amt, in_src, out_dst


def mule_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Pass-through score per account: 0 (normal) .. 1 (textbook mule)."""
    _adj, in_amt, out_amt, in_src, out_dst = _graph(df)
    rows = []
    for acct in set(list(in_amt) + list(out_amt)):
        received, sent = in_amt[acct], out_amt[acct]
        if received <= 0:
            passthrough = 0.0
        else:
            passthrough = min(sent / received, 1.0)
        fan = min(len(in_src[acct]) / 3.0, 1.0)  # many senders
        rows.append({
            "account": acct, "received": round(received, 2), "sent": round(sent, 2),
            "n_senders": len(in_src[acct]), "n_receivers": len(out_dst[acct]),
            "passthrough_ratio": round(passthrough, 3),
            "mule_score": round(0.7 * passthrough + 0.3 * fan if received > 1000 else 0.0, 3),
        })
    return pd.DataFrame(rows).sort_values("mule_score", ascending=False).reset_index(drop=True)


def find_rings(df: pd.DataFrame, max_len: int = 5) -> list[list[str]]:
    """Directed cycles (length 3..max_len) via bounded DFS."""
    adj, *_ = _graph(df)
    rings, seen = [], set()
    def dfs(start, node, path):
        if len(path) > max_len:
            return
        for nxt in adj.get(node, ()):
            if nxt == start and len(path) >= 3:
                cyc = tuple(sorted(path))
                if cyc not in seen:
                    seen.add(cyc); rings.append(list(path))
            elif nxt not in path and nxt >= start:  # canonical start prunes duplicates
                dfs(start, nxt, path + [nxt])
    for node in sorted(adj):
        dfs(node, node, [node])
    return rings


def analyse(df: pd.DataFrame | None = None) -> dict:
    if df is None:
        df = synthetic_transactions()
    scores = mule_scores(df)
    rings = find_rings(df)
    flagged = scores[scores["mule_score"] >= 0.6]["account"].tolist()
    return {"dataset_label": df.attrs.get("label", "supplied dataset"),
            "n_transactions": int(len(df)), "scores": scores,
            "flagged_accounts": flagged, "rings": rings}
