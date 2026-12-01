# Zone-based Support/Resistance Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the causal `swing_zones` primitive in `market_structure.py` and the fresh∧intact vs mitigated vs broken placebo in `sr_spotcheck.py`, so the zone S/R definition in `docs/superpowers/specs/2026-12-01-zone-support-resistance-design.md` is built and scored.

**Architecture:** `market_structure.swing_zones` constructs leak-free zones (consolidation bases + sharp pivots) that price *departed* from; each row carries a box `[lo, hi]`, a `side`, and an `arm_i` bar. `sr_spotcheck.zone_events` turns each zone into its first-return touch episodes and labels them `fresh`/`mitigated`/`broken`. `sr_spotcheck.zone_control` pairs touch #1 vs touch #2+ *within the same zone*, reports group means vs the broken control, and applies the pre-registered verdict bar (`paired t < -2.5` against **both** controls **and** `follow3` clearing round-turn cost). `sr_spotcheck` stays the single owner of the placebo math (rendered later by notebook 02 §D by loading it by path).

**Tech Stack:** Python 3.13, pandas, numpy; pytest (session fixtures `small`, `bars` in `tests/conftest.py`); no new dependencies.

---

## File Structure

- **Modify** `alpharesearch/market_structure.py` — add `swing_zones(df, ...)` (pure construction, causal, no forward returns). Placed after `level_clusters` (~line 263), before `round_number_proximity`.
- **Modify** `scripts/sr_spotcheck.py` — add `zone_events(bars, zones, ...)`, `zone_control(bars, zones, ...)`, a `--level-set zones` choice, and the `main()` wiring. `swing_zones` is imported as `MS.swing_zones`.
- **Modify** `tests/test_market_structure.py` — unit tests for `swing_zones` (shape, arming, causality, pivot-box = swing extreme).
- **Create** `tests/test_sr_spotcheck.py` — loads `scripts/sr_spotcheck.py` by path (the same `importlib` mechanism notebook 02 §D uses) and tests `zone_events` grouping + `zone_control` table shape.
- **Modify** `scripts/nb_build_verification.py` (Task 5) — render the zone table in notebook 02 §D.

Conventions to follow (verified in the codebase): forward returns via `MS._fwd(close, h)` (→ `* 1e4` for bps); side-sign so a *held* level yields **negative** `follow`; tradability drops events whose `t + h` crosses `config.FLAT_BUFFER_BARS` before the day's last bar (`sr_spotcheck.day_spans`); test style is invariant-based (see `test_confirmed_swing_level_is_causal`, `test_prior_day_range_event_table`).

---

## Task 1: `swing_zones` — consolidation-base zones

**Files:**
- Modify: `alpharesearch/market_structure.py` (insert new function ~after line 263)
- Test: `tests/test_market_structure.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_market_structure.py`:

```python
# ---------------------------------------------------------------- zones
def test_swing_zones_shape_and_uniqueness(small):
    z = ms.swing_zones(small, k=3)
    assert set(z.columns) >= {"zone_id", "kind", "side", "lo", "hi", "origin_i", "arm_i"}
    assert z["zone_id"].is_unique
    assert set(z["kind"]) <= {"base", "pivot"}
    assert set(z["side"]) <= {-1, 1}
    assert (z["hi"].to_numpy() >= z["lo"].to_numpy()).all()
    assert (z["arm_i"].to_numpy() > z["origin_i"].to_numpy()).all()
    assert z["arm_i"].max() < len(small)
    assert (z["kind"] == "base").sum() > 0, "no consolidation bases found in 5000 bars"


def test_base_zone_arms_on_a_close_departure(small):
    C = small["close"].to_numpy()
    a = ms.atr(small, 14).to_numpy()
    z = ms.swing_zones(small, k=3, base_width=0.5, dep=0.5)
    bases = z[z["kind"] == "base"]
    checked = 0
    for r in bases.itertuples():
        if not (np.isfinite(a[r.arm_i]) and a[r.arm_i] > 0):
            continue
        if r.side < 0:
            assert C[r.arm_i] < r.lo - 0.5 * a[r.arm_i]        # departed down -> supply
        else:
            assert C[r.arm_i] > r.hi + 0.5 * a[r.arm_i]        # departed up   -> demand
        checked += 1
        if checked >= 40:
            break
    assert checked > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\python.exe -m pytest tests\test_market_structure.py::test_swing_zones_shape_and_uniqueness -v`
Expected: FAIL — `AttributeError: module 'alpharesearch.market_structure' has no attribute 'swing_zones'`

- [ ] **Step 3: Write minimal implementation (base zones only)**

Insert into `alpharesearch/market_structure.py` after `level_clusters`:

```python
def swing_zones(df: pd.DataFrame, k: int = 3, base_min_bars: int = 3,
                base_width: float = 0.5, dep: float = 0.5, tol: float = 0.25,
                max_scan: int = 40) -> pd.DataFrame:
    """Causal support/resistance ZONES: where price parked (a consolidation base) or turned
    (a sharp pivot) and then DEPARTED. One row per armed zone, leak-free (no forward returns):

        zone_id   unique int
        kind      'base' (consolidation pocket) | 'pivot' (single swing bar)
        side      -1 supply/resistance (departure was down, box sits above) |
                  +1 demand/support    (departure was up,   box sits below)
        lo, hi    the zone's price box (the consolidation range, or tip +/- tol*ATR)
        origin_i  first bar of the base / the pivot bar
        arm_i     bar whose CLOSE departed the box; the zone only exists for events after it

    A box is not a zone until price leaves it (arm). Touch/break/mitigation classification is
    the event study and lives in sr_spotcheck.zone_events, not here.
    """
    n = len(df)
    H, L, C = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    a = atr(df, 14).to_numpy()
    rows: list[dict] = []
    zid = 0

    def arm_scan(b: int, lo: float, hi: float) -> tuple[int, int]:
        for d in range(b + 1, n):
            ad = a[d]
            if not np.isfinite(ad) or ad <= 0:
                continue
            if C[d] < lo - dep * ad:
                return d, -1          # departed down -> supply/resistance
            if C[d] > hi + dep * ad:
                return d, +1          # departed up   -> demand/support
        return 0, 0

    # --- consolidation bases: maximal tight runs of >= base_min_bars bars, then a departure ---
    s = 0
    while s < n - base_min_bars:
        if not np.isfinite(a[s]) or a[s] <= 0:
            s += 1
            continue
        hi = lo = None
        e = s
        while e + 1 < n and (e + 1 - s + 1) <= max_scan:
            nhi, nlo = max(H[s:e + 2]), min(L[s:e + 2])
            if np.isfinite(a[e + 1]) and a[e + 1] > 0 and (nhi - nlo) <= base_width * a[e + 1]:
                hi, lo, e = nhi, nlo, e + 1
            else:
                break
        if hi is None:
            s += 1
            continue
        if (e - s + 1) >= base_min_bars:
            arm_i, side = arm_scan(e, lo, hi)
            if arm_i:
                rows.append({"zone_id": zid, "kind": "base", "side": side,
                             "lo": lo, "hi": hi, "origin_i": s, "arm_i": arm_i})
                zid += 1
            s = e + 1
        else:
            s = e + 1 if e > s else s + 1

    return pd.DataFrame(rows, columns=["zone_id", "kind", "side", "lo", "hi",
                                        "origin_i", "arm_i"])
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv\Scripts\python.exe -m pytest tests\test_market_structure.py -k swing_zones -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Commit**

```bash
git add alpharesearch/market_structure.py tests/test_market_structure.py
git commit -m "feat(market_structure): swing_zones consolidation-base construction (causal)"
```

---

## Task 2: `swing_zones` — add sharp-pivot zones

**Files:**
- Modify: `alpharesearch/market_structure.py:swing_zones`
- Test: `tests/test_market_structure.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_market_structure.py`:

```python
def test_pivot_zones_use_confirmed_marks(small):
    z = ms.swing_zones(small, k=3, tol=0.25)
    piv = z[z["kind"] == "pivot"]
    assert len(piv) > 0
    assert ((piv["arm_i"] - piv["origin_i"]).to_numpy() == 3).all()   # confirmation lag
    H, L = small["high"].to_numpy(), small["low"].to_numpy()
    sup = piv[piv["side"] == -1]
    for r in sup.head(40).itertuples():
        assert np.isclose(r.hi, H[r.origin_i])                        # top = swing high
    dem = piv[piv["side"] == +1]
    for r in dem.head(40).itertuples():
        assert np.isclose(r.lo, L[r.origin_i])                        # bottom = swing low


def test_swing_zones_is_causal(small):
    """Appending/scaling FUTURE bars must not change zones armed before the cut."""
    cut = 3000
    z1 = ms.swing_zones(small, k=3)
    d = small.copy()
    d.iloc[cut:, d.columns.get_loc("high")] *= 2.0
    d.iloc[cut:, d.columns.get_loc("low")] *= 2.0
    z2 = ms.swing_zones(d, k=3)
    a = z1[z1["arm_i"] < cut].reset_index(drop=True)
    b = z2[z2["arm_i"] < cut].reset_index(drop=True)
    assert len(a) == len(b)
    assert np.allclose(a["lo"].to_numpy(), b["lo"].to_numpy())
    assert np.allclose(a["hi"].to_numpy(), b["hi"].to_numpy())
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\python.exe -m pytest tests\test_market_structure.py::test_pivot_zones_use_confirmed_marks -v`
Expected: FAIL — `assert len(piv) > 0` (no pivot rows yet)

- [ ] **Step 3: Write implementation (full function, base + pivot)**

Replace the `return pd.DataFrame(...)` at the end of `swing_zones` (keep everything above it) with the pivot block appended before the return:

```python
    # --- sharp pivots: confirmed single-bar extremes (the degenerate 1-bar base) ---
    sw = swings(df, k)
    for p in np.nonzero(sw["swing_high_mark"].to_numpy() == 1)[0]:
        if not (np.isfinite(a[p]) and a[p] > 0):
            continue
        arm_i = p + k
        if arm_i >= n:
            continue
        tip = H[p]
        rows.append({"zone_id": zid, "kind": "pivot", "side": -1,
                     "lo": tip - tol * a[p], "hi": tip, "origin_i": int(p),
                     "arm_i": int(arm_i)})
        zid += 1
    for p in np.nonzero(sw["swing_low_mark"].to_numpy() == 1)[0]:
        if not (np.isfinite(a[p]) and a[p] > 0):
            continue
        arm_i = p + k
        if arm_i >= n:
            continue
        tip = L[p]
        rows.append({"zone_id": zid, "kind": "pivot", "side": +1,
                     "lo": tip, "hi": tip + tol * a[p], "origin_i": int(p),
                     "arm_i": int(arm_i)})
        zid += 1

    return pd.DataFrame(rows, columns=["zone_id", "kind", "side", "lo", "hi",
                                        "origin_i", "arm_i"])
```

- [ ] **Step 4: Run the whole zones test group to verify all pass**

Run: `.venv\Scripts\python.exe -m pytest tests\test_market_structure.py -k "swing_zones or pivot_zones" -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
git add alpharesearch/market_structure.py tests/test_market_structure.py
git commit -m "feat(market_structure): swing_zones sharp-pivot boxes + causality test"
```

---

## Task 3: `zone_events` — classify touches as fresh / mitigated / broken

**Files:**
- Modify: `scripts/sr_spotcheck.py` (add function after `named_levels`/`score_named` block, ~before `named_control`)
- Test: `tests/test_sr_spotcheck.py` (create)

- [ ] **Step 1: Create the script loader and write the failing test**

Create `tests/test_sr_spotcheck.py`:

```python
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alpharesearch import market_structure as ms

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def ss():
    spec = importlib.util.spec_from_file_location(
        "sr_spotcheck", str(ROOT / "scripts" / "sr_spotcheck.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_zone_events_group_ordering_and_one_fresh_per_zone(ss, small):
    z = ms.swing_zones(small, k=3)
    ev = ss.zone_events(small, z)
    assert not ev.empty
    assert set(ev["group"]) <= {"fresh", "mitigated", "broken"}
    for zid, g in ev.groupby("zone_id"):
        assert (g["group"] == "fresh").sum() <= 1
        assert g["touch_pos"].is_monotonic_increasing
        fresh = g[g["group"] == "fresh"]
        if len(fresh):
            assert fresh["touch_pos"].iloc[0] == g["touch_pos"].min()


def test_zone_events_follow_is_side_signed_and_bounded(ss, small):
    z = ms.swing_zones(small, k=3)
    ev = ss.zone_events(small, z)
    sub = ev.dropna(subset=["follow3"])
    assert (np.sign(sub["follow3"]) == np.sign(sub["fwd3"]) * np.sign(sub["side"])).all()
    # a tradable event's forward window must stay clear of the day's flat buffer
    spans_first, spans_last = ss.day_spans(small)
    last_of = {d: l for d, l in zip(range(len(spans_first)), spans_last)}
    day_last = (pd.Series(np.arange(len(small)))
                .groupby(small["trading_day"].to_numpy()).transform("max").to_numpy())
    from alpharesearch import config
    for r in sub.itertuples():
        assert r.touch_pos + 3 <= day_last[r.touch_pos] - config.FLAT_BUFFER_BARS
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\python.exe -m pytest tests\test_sr_spotcheck.py -v`
Expected: FAIL — `AttributeError: module 'sr_spotcheck' has no attribute 'zone_events'`

- [ ] **Step 3: Write implementation**

Insert into `scripts/sr_spotcheck.py` (module already imports `numpy as np`, `pandas as pd`, `config`, and `MS`):

```python
def zone_events(bars, zones, horizons=NAMED_HORIZONS, max_search=276 * 5):
    """Event study: turn each armed zone into its first-return touch EPISODES and label them.

    For a zone (box [lo, hi], side, arm_i) price re-enters when a wick reaches the near edge
    (supply: high >= lo; demand: low <= hi). Consecutive in-box bars are ONE episode; a new
    episode needs price to leave and come back. The FIRST episode is `fresh`, later ones while
    the box is still intact (nothing CLOSED beyond the far edge) are `mitigated`, and the first
    episode at/after a close-through break is `broken`. `follow{h}` = side-signed forward bps,
    so a level that held shows a NEGATIVE number (price was rejected back). Tradability: the
    forward window must end before that day's flat buffer, else the event is dropped (NaN).
    """
    H, L, C = (bars[c].to_numpy() for c in ("high", "low", "close"))
    a = MS.atr(bars, 14).to_numpy()
    n = len(bars)
    day_last = (pd.Series(np.arange(n)).groupby(bars["trading_day"].to_numpy())
                .transform("max").to_numpy())
    fwd = {h: MS._fwd(bars["close"], h).to_numpy() for h in horizons}
    rows = []
    for z in zones.itertuples():
        lo, hi, side, arm = float(z.lo), float(z.hi), int(z.side), int(z.arm_i)
        stop = min(n, arm + 1 + max_search)
        first_break = None
        for t in range(arm + 1, stop):
            broke = (C[t] > hi) if side < 0 else (C[t] < lo)
            if broke:
                first_break = t
                break
        touches, prev = [], False
        for t in range(arm + 1, stop):
            inb = (H[t] >= lo) if side < 0 else (L[t] <= hi)
            if inb and not prev:
                touches.append(t)
            prev = inb
        seen_fresh = broken_taken = False
        for t in touches:
            if first_break is not None and t >= first_break:
                if broken_taken:
                    continue
                group, broken_taken = "broken", True
            elif not seen_fresh:
                group, seen_fresh = "fresh", True
            else:
                group = "mitigated"
            rec = {"zone_id": z.zone_id, "kind": z.kind, "side": side,
                   "group": group, "touch_pos": int(t)}
            for h in horizons:
                ok = (t + h) <= (day_last[t] - config.FLAT_BUFFER_BARS)
                rec[f"fwd{h}"] = (float(fwd[h][t] * 1e4)
                                  if ok and np.isfinite(fwd[h][t]) else np.nan)
                rec[f"follow{h}"] = (rec[f"fwd{h}"] * side
                                     if np.isfinite(rec[f"fwd{h}"]) else np.nan)
            rows.append(rec)
    return pd.DataFrame(rows)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv\Scripts\python.exe -m pytest tests\test_sr_spotcheck.py -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Commit**

```bash
git add scripts/sr_spotcheck.py tests/test_sr_spotcheck.py
git commit -m "feat(sr_spotcheck): zone_events touch classification (fresh/mitigated/broken)"
```

---

## Task 4: `zone_control` — the placebo pairing + verdict, wired into `--level-set zones`

**Files:**
- Modify: `scripts/sr_spotcheck.py` (`zone_control`, `_summarise_zones`, `main`)
- Test: `tests/test_sr_spotcheck.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_sr_spotcheck.py`:

```python
def test_zone_control_returns_group_means_and_paired_table(ss, small):
    z = ms.swing_zones(small, k=3)
    ev, gm, pr = ss.zone_control(small, z, quiet=True)
    assert set(gm.columns) >= {"kind", "group", "n", "mean_follow3", "t_vs0"}
    assert (gm["n"] >= 10).all()
    if len(pr):
        assert set(pr.columns) >= {"kind", "contrast", "n_pairs", "diff", "t"}
        assert (pr["contrast"] == "fresh - mitigated").all()


def test_zone_control_fresh_group_exists(ss, small):
    z = ms.swing_zones(small, k=3)
    ev, gm, pr = ss.zone_control(small, z, quiet=True)
    assert "fresh" in set(gm["group"]) or (ev["group"] == "fresh").sum() >= 10
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\python.exe -m pytest tests\test_sr_spotcheck.py::test_zone_control_returns_group_means_and_paired_table -v`
Expected: FAIL — `AttributeError: module 'sr_spotcheck' has no attribute 'zone_control'`

- [ ] **Step 3: Write implementation**

Insert into `scripts/sr_spotcheck.py` after `zone_events`:

```python
def _paired_t(a: np.ndarray, b: np.ndarray) -> tuple[float, int]:
    """Paired t of (a - b) on aligned samples; (nan, 0) if underivable."""
    d = a - b
    d = d[np.isfinite(d)]
    if len(d) < 3 or d.std(ddof=1) == 0:
        return float("nan"), len(d)
    return float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))), len(d)


def zone_control(bars, zones, quiet=False):
    """The experiment from the spec: does FRESH&INTACT reject more than MITIGATED or BROKEN,
    when all three are 'price returned to a prior zone'?

    Primary contrast is WITHIN-ZONE (touch #1 vs touch #2+ of the SAME box), so the only thing
    differing is freshness. A level that holds shows a NEGATIVE follow3, so an edge is a
    fresh-mitigated difference that is significantly < 0. Pre-registered verdict per kind:
    fresh mean clears round-turn cost AND paired (fresh - mitigated) t < -2.5 AND fresh mean <
    broken mean. Returns (events, group_means, paired_table).
    """
    ev = zone_events(bars, zones)
    cost_bps = config.COST_ROUNDTURN / float(bars["close"].mean()) * 1e4
    trad = ev.dropna(subset=["follow3"]).copy()
    gm_rows = []
    for (kind, grp), g in trad.groupby(["kind", "group"], sort=False):
        v = g["follow3"].to_numpy()
        if len(v) < 10 or v.std(ddof=1) == 0:
            continue
        gm_rows.append({"kind": kind, "group": grp, "n": len(v),
                        "mean_follow3": round(float(v.mean()), 2),
                        "t_vs0": round(float(v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))), 2)})
    gm = pd.DataFrame(gm_rows)

    pr_rows, verdicts = [], {}
    for kind in ("base", "pivot"):
        sub = trad[trad["kind"] == kind]
        f = sub[sub["group"] == "fresh"].groupby("zone_id")["follow3"].mean()
        m = sub[sub["group"] == "mitigated"].groupby("zone_id")["follow3"].mean()
        both = pd.concat([f.rename("f"), m.rename("m")], axis=1).dropna()
        t, npair = _paired_t(both["f"].to_numpy(), both["m"].to_numpy()) if len(both) else (float("nan"), 0)
        if npair:
            pr_rows.append({"kind": kind, "contrast": "fresh - mitigated", "n_pairs": npair,
                            "diff": round(float(both["f"] - both["m"]).mean(), 2),
                            "t": round(t, 2)})
        fresh_mean = float(f.mean()) if len(f) else float("nan")
        broken = sub[sub["group"] == "broken"]["follow3"]
        broken_mean = float(broken.mean()) if len(broken) else float("nan")
        edge = (len(f) >= 10 and npair >= 10 and fresh_mean < -cost_bps
                and np.isfinite(t) and t < -2.5
                and (not np.isfinite(broken_mean) or fresh_mean < broken_mean))
        verdicts[kind] = {"fresh_mean": fresh_mean, "broken_mean": broken_mean,
                          "paired_t": t, "cost_bps": cost_bps, "edge": bool(edge)}

    if not quiet:
        print(f"round-turn cost = {cost_bps:.1f} bps; follow3 is side-signed -> a HELD zone is "
              f"NEGATIVE; an edge needs fresh < -cost and paired t < -2.5\n")
        print("  group means (follow3 bps):")
        print("  " + (gm.to_string(index=False) if len(gm) else "(no group with n>=10)").replace("\n", "\n  "))
        print("\n  within-zone paired contrast (touch#1 vs touch#2+ of the SAME box):")
        print("  " + (pd.DataFrame(pr_rows).to_string(index=False) if pr_rows
                      else "(no zone had both a fresh and a mitigated touch)").replace("\n", "\n  "))
        for kind, v in verdicts.items():
            tag = "SURVIVES the control" if v["edge"] else "FAILS the control (null)"
            print(f"\n  [{kind}] fresh={v['fresh_mean']:.1f} broken={v['broken_mean']:.1f} "
                  f"paired_t={v['paired_t']:.2f} cost={v['cost_bps']:.1f} -> {tag}")
        print("\n  note: 2 kinds x 2 contrasts is ~4 tests; the largest |t| under a true null is "
              "already ~2.0,\n  which is why the pre-registered bar is |t|>2.5, not |t|>2.")
    return ev, gm, pd.DataFrame(pr_rows)
```

Add the CLI branch + wiring. In `main()` add `"zones"` to the choices and build it:

```python
    ap.add_argument("--level-set", choices=("named", "pivots", "both", "zones"), default="named",
                    help="named = prior-day extremes + round grid, each with a within-day "
                         "placebo; pivots = the clustered-pivot stream with a cross-day placebo; "
                         "zones = the fresh/unbroken/newest zone test (see the zone S/R spec)")
```

And after the `named` block inside `if not args.no_placebo:` add:

```python
        if args.level_set == "zones":
            print(f"\n{'=' * 108}\nZONE S/R: fresh&intact vs mitigated vs broken - "
                  f"spec docs/superpowers/specs/2026-12-01-zone-support-resistance-design.md\n{'=' * 108}")
            zones = MS.swing_zones(bars, k=PIVOT_LAG)
            print(f"  {len(zones)} zones ({(zones['kind']=='base').sum()} base, "
                  f"{(zones['kind']=='pivot').sum()} pivot)")
            zone_control(bars, zones)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv\Scripts\python.exe -m pytest tests\test_sr_spotcheck.py -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Smoke the CLI end-to-end (seeded, no charts/HTML)**

Run: `.venv\Scripts\python.exe scripts\sr_spotcheck.py --level-set zones --seed 42 > data_cache\sr_zones.log 2>&1; echo "EXIT=$LASTEXITCODE"`
Expected: `EXIT=0`; `data_cache\sr_zones.log` shows the group-mean table, the paired contrast, and a per-kind verdict line (SURVIVES or FAILS).

- [ ] **Step 6: Commit**

```bash
git add scripts/sr_spotcheck.py tests/test_sr_spotcheck.py
git commit -m "feat(sr_spotcheck): zone_control placebo + --level-set zones (pre-registered bar)"
```

---

## Task 5: Render the zone table in notebook 02 §D + point §3 at it

**Files:**
- Modify: `scripts/nb_build_verification.py` (the §D cell that loads `sr_spotcheck` by path)
- Modify: `scripts/build_verification_notebook.py` (regenerate)

- [ ] **Step 1: Extend the §D loader cell to also build and render the zone tables**

In `scripts/nb_build_verification.py`, in the §D code cell that already `spec_from_file_location`s `sr_spotcheck.py` and calls `named_control`/`extreme_baseline`, add (matching the existing variable style, which stores DataFrames for `display`). Derive the verdict from the returned DataFrames, not from stdout, so the notebook can assert on it:

```python
zones = _ss.MS.swing_zones(bars, k=_ss.PIVOT_LAG)
_z_ev, _z_gm, _z_pr = _ss.zone_control(bars, zones, quiet=True)
_cost = _ss.config.COST_ROUNDTURN / float(bars["close"].mean()) * 1e4
_zt = _z_ev.dropna(subset=["follow3"])
ZONE_GM, ZONE_PR = _z_gm, _z_pr
ZONE_FRESH_MEAN = _zt[_zt["group"] == "fresh"].groupby("kind")["follow3"].mean()
display(ZONE_GM)
display(ZONE_PR)
print(f"cost={_cost:.1f} bps; fresh means (negative=held):")
print(ZONE_FRESH_MEAN.round(1).to_string())
```

- [ ] **Step 2: Add the §D markdown caveat**

In the same builder, extend the §D markdown block with:

```python
# appended to the §D markdown string:
"\n\n### Zone S/R (fresh / unbroken / newest)\n\n"
"The user's own definition (spec `2026-12-01-zone-support-resistance-design.md`): a zone where "
"price parked or turned, tradable only while fresh and never-broken, newest governing after a "
"break. The test pairs touch #1 against touch #2+ **of the same box**. If the fresh mean is not "
"clearly more negative (paired t < -2.5) than mitigated and broken, this family joins the others "
"as a documented null - a correctly drawn zone is not a zone price respects."
```

- [ ] **Step 3: Regenerate and execute notebook 02**

Run: `.venv\Scripts\python.exe scripts\build_verification_notebook.py --execute --timeout 1800 > data_cache\nb02_zone.log 2>&1; echo "EXIT=$LASTEXITCODE"`
Expected: `EXIT=0`. Then confirm the zone table rendered (do not trust the log alone):

Run: `.venv\Scripts\python.exe -c "import nbformat; nb=nbformat.read('notebooks/02_market_structure_verification.ipynb',as_version=4); out=''.join(o.text for c in nb.cells for o in c.get('outputs',[]) if o.get('output_type')=='stream'); print('ZONE section:', 'fresh / unbroken / newest' in ''.join(c.source for c in nb.cells)); print('fresh means present:', 'fresh' in out)"`
Expected: both `True`.

- [ ] **Step 4: Full test suite green**

Run: `.venv\Scripts\python.exe -m pytest tests -q > data_cache\pytest_zones.log 2>&1; echo "EXIT=$LASTEXITCODE"`
Expected: `EXIT=0`, no failures.

- [ ] **Step 5: Commit**

```bash
git add scripts/nb_build_verification.py notebooks/02_market_structure_verification.ipynb
git commit -m "feat(notebook 02): render zone fresh/unbroken/broken placebo in §D"
```

---

## Self-Review (author ran this against the spec)

- **Spec coverage:** §3 construction → Tasks 1–2 (`swing_zones`, both origins, arming, box). §3.3/§3.4 fresh/intact/newest → Task 3 (`zone_events` episode + break grouping). §5 the 3-group placebo + §5 pre-registered bar (t<-2.5, cost) → Task 4 (`zone_control`). §6 placement (primitive in `market_structure`, scoring single-owner in `sr_spotcheck`) → Tasks 1–4. §6 notebook §D render → Task 5. §6 tests (causality, arm-on-close, box=tips, freshness ordering) → all Tasks. No gaps.
- **Type consistency:** `swing_zones` returns columns `{zone_id, kind, side, lo, hi, origin_i, arm_i}` everywhere; `zone_events` consumes exactly those via `itertuples` and emits `{zone_id, kind, side, group, touch_pos, fwd{h}, follow{h}}`; `zone_control` reads those and returns `(ev, gm, pr)`. `NAMED_HORIZONS = (3, 12)` is the existing default reused; `follow3`/`fwd3` names match the existing `score_named` convention.
- **Placeholders:** none remain; the earlier dummy `ZONE_VERDICT` line was removed and Task 5 Step 1 now derives `ZONE_GM`/`ZONE_PR`/`ZONE_FRESH_MEAN` directly from the `zone_control` return values.
- **Known follow-up (not blocking):** `zone_events` is O(zones x max_search); on the full 112k-bar frame this is the slow path. If it exceeds a few seconds, vectorise the per-zone scan or lower `max_search` — noted in the spec §9 but not required for the study to be correct on the 483-day sample.
