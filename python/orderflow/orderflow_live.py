#!/usr/bin/env python3
"""
Live order-flow chart: volume profile (POC, value area, HVN, LVN) and
trade-based absorption markers, built from every individual trade.

Data source: Binance public spot "aggTrades" REST endpoint. Free, no account
or API key. Each trade carries the exchange's own aggressor flag
(m = "buyer is maker"), so buy/sell aggression is reported by the exchange,
not guessed with a tick rule.

This is a research and education tool. Absorption markers are a heuristic
description of what just happened, not a trading signal.

Usage (see README.md for full details):
    python orderflow_live.py                      # live BTCUSDT window
    python orderflow_live.py --replay 30 --speed 60   # replay the last 30 min
    python orderflow_live.py --png chart.png      # render one snapshot to a file
"""
from __future__ import annotations

import argparse
import bisect
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np

# Brisbane is UTC+10 all year (no daylight saving), so a fixed offset is exact.
BRIS = timezone(timedelta(hours=10), "AEST")
API = "https://data-api.binance.vision/api/v3/aggTrades"


# --------------------------------------------------------------------------- data

@dataclass(frozen=True)
class Trade:
    id: int        # Binance aggregate-trade id (sequential, used for gap checks)
    t: int         # trade time, ms since epoch (UTC)
    price: float
    qty: float     # base-asset quantity (BTC for BTCUSDT)
    sell: bool     # True = aggressor sold (hit the bid); False = aggressor bought


def parse_trade(row: dict) -> Trade:
    # m = true means the buyer was the maker, so the seller was the aggressor.
    return Trade(int(row["a"]), int(row["T"]), float(row["p"]), float(row["q"]), bool(row["m"]))


def http_get(params: dict, retries: int = 4):
    url = API + "?" + urllib.parse.urlencode(params)
    delay = 1.0
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "orderflow-research/1.0"})
            with urllib.request.urlopen(req, timeout=15) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code in (418, 429):  # Binance rate limit: back off as instructed
                wait = int(e.headers.get("Retry-After", "60"))
                print(f"Binance rate limit hit, waiting {wait}s", file=sys.stderr)
                time.sleep(wait)
            elif attempt == retries:
                raise
            else:
                time.sleep(delay)
                delay *= 2
        except (urllib.error.URLError, TimeoutError):
            if attempt == retries:
                raise
            print(f"Network error, retrying in {delay:.0f}s", file=sys.stderr)
            time.sleep(delay)
            delay *= 2
    raise RuntimeError("request failed")


def count_gaps(trades: list[Trade], prev_id: int | None) -> tuple[int, int]:
    """Return (number of gaps, number of missing trade ids) in an id-ordered list."""
    gaps = missing = 0
    last = prev_id
    for tr in trades:
        if last is not None and tr.id != last + 1:
            gaps += 1
            missing += max(0, tr.id - last - 1)
        last = tr.id
    return gaps, missing


class BinanceFeed:
    """Polls aggTrades by id, so no trade is skipped and any gap is detected."""

    def __init__(self, symbol: str):
        self.symbol = symbol.upper()
        self.last_id: int | None = None
        self.gaps = 0
        self.missing = 0

    def _get(self, **kw) -> list[Trade]:
        return [parse_trade(r) for r in http_get({"symbol": self.symbol, **kw})]

    def backfill(self, minutes: float) -> list[Trade]:
        start = int(time.time() * 1000) - int(minutes * 60_000)
        out = self._get(limit=1)
        if not out:
            return []
        cur = out[0].id
        while out[0].t > start and cur > 0:
            frm = max(0, cur - 1000)
            page = self._get(fromId=frm, limit=cur - frm)
            if not page:
                break
            out = page + out
            cur = page[0].id
            time.sleep(0.05)  # stay well inside Binance's request-weight limits
        out = sorted({tr.id: tr for tr in out}.values(), key=lambda x: x.id)
        out = [tr for tr in out if tr.t >= start]
        g, m = count_gaps(out, None)
        self.gaps += g
        self.missing += m
        self.last_id = out[-1].id if out else None
        return out

    def poll(self) -> list[Trade]:
        if self.last_id is None:
            return self.backfill(1)
        new: list[Trade] = []
        while True:
            page = self._get(fromId=self.last_id + 1, limit=1000)
            if not page:
                break
            g, m = count_gaps(page, self.last_id)
            self.gaps += g
            self.missing += m
            new += page
            self.last_id = page[-1].id
            if len(page) < 1000:
                break
        return new


# --------------------------------------------------------------------- profile maths

def value_area(vol: np.ndarray, frac: float = 0.70) -> tuple[int, int, int]:
    """POC index and value-area bounds (lo, hi), expanding one bin at a time
    from the POC towards the larger neighbour until `frac` of volume is enclosed."""
    poc = int(np.argmax(vol))
    lo = hi = poc
    acc, total = float(vol[poc]), float(vol.sum())
    while acc < frac * total:
        up = vol[hi + 1] if hi + 1 < len(vol) else -1.0
        dn = vol[lo - 1] if lo - 1 >= 0 else -1.0
        if up < 0 and dn < 0:
            break
        if up >= dn:
            hi += 1
            acc += up
        else:
            lo -= 1
            acc += dn
    return poc, lo, hi


def smooth(vol: np.ndarray) -> np.ndarray:
    k = np.array([1, 2, 3, 2, 1], float)
    return np.convolve(vol, k / k.sum(), mode="same")


def find_nodes(vol: np.ndarray, hvn_q=0.70, lvn_q=0.30, min_sep=3, zone_frac=0.70):
    """High-volume nodes: local peaks of the smoothed profile above the hvn_q
    quantile, at least min_sep bins apart; each zone extends while volume stays
    above zone_frac of its peak. Low-volume nodes: local troughs below the lvn_q
    quantile that lie between two HVNs."""
    s = smooth(vol)
    nz = s[s > 0]
    if len(nz) < 5:
        return [], []
    hi_thr, lo_thr = np.quantile(nz, hvn_q), np.quantile(nz, lvn_q)
    peaks = [i for i in range(1, len(s) - 1) if s[i] >= s[i - 1] and s[i] > s[i + 1] and s[i] >= hi_thr]
    chosen: list[int] = []
    for i in sorted(peaks, key=lambda i: -s[i]):
        if all(abs(i - j) >= min_sep for j in chosen):
            chosen.append(i)
    hvns = []
    for p in sorted(chosen):
        lo = hi = p
        while lo - 1 >= 0 and s[lo - 1] >= zone_frac * s[p]:
            lo -= 1
        while hi + 1 < len(s) and s[hi + 1] >= zone_frac * s[p]:
            hi += 1
        hvns.append((lo, hi, p))
    lvns = []
    for a, b in zip(sorted(chosen), sorted(chosen)[1:]):
        j = a + int(np.argmin(s[a:b + 1]))
        if s[j] <= lo_thr:
            lvns.append(j)
    return hvns, lvns


# ---------------------------------------------------------------- order-flow engine

class OrderFlow:
    """Processes trades strictly in time order. Nothing uses future data:
    an absorption event is only emitted after its confirmation period ends."""

    def __init__(self, bin_size: float, lookback_min: float = 60, bar_sec: int = 60,
                 win_s: int = 10, confirm_s: int = 30, hold_bins: int = 1,
                 min_share: float = 0.65, quantile: float = 0.97, min_cells: int = 200):
        self.bin = bin_size
        self.lookback_ms = int(lookback_min * 60_000)
        self.bar_ms = bar_sec * 1000
        self.win_ms = win_s * 1000
        self.confirm_ms = confirm_s * 1000
        self.hold = hold_bins
        self.min_share = min_share
        self.q = quantile
        self.min_cells = min_cells
        # trade store (parallel lists, time-sorted)
        self.tt: list[int] = []
        self.tp: list[float] = []
        self.tq: list[float] = []
        self.ts: list[bool] = []
        self.bars: dict[int, list[float]] = {}
        self.cells: dict[tuple[int, int], list[float]] = defaultdict(lambda: [0.0, 0.0])
        self.win_range: dict[int, list[float]] = {}
        self.cur_win: int | None = None
        self.baseline: deque[float] = deque(maxlen=20_000)
        self.pending: deque[dict] = deque()
        self.events: list[dict] = []
        self.now = 0
        self.last_threshold: float | None = None

    def bin_of(self, price: float) -> int:
        return int(price // self.bin)

    # -- ingestion
    def add(self, trades: list[Trade]) -> None:
        for tr in trades:
            if self.tt and tr.t < self.tt[-1]:
                continue  # out-of-order trade: ignored (polling by id keeps order)
            self.tt.append(tr.t)
            self.tp.append(tr.price)
            self.tq.append(tr.qty)
            self.ts.append(tr.sell)
            self.now = tr.t
            self._bar(tr)
            w = tr.t // self.win_ms
            if self.cur_win is None:
                self.cur_win = w
            if w != self.cur_win:
                self._close_window(self.cur_win)
                self.cur_win = w
            cell = self.cells[(w, self.bin_of(tr.price))]
            cell[1 if tr.sell else 0] += tr.qty
            r = self.win_range.setdefault(w, [tr.price, tr.price])
            r[0], r[1] = min(r[0], tr.price), max(r[1], tr.price)
            self._confirm()
        self._trim()

    def _bar(self, tr: Trade) -> None:
        k = tr.t // self.bar_ms * self.bar_ms
        b = self.bars.get(k)
        if b is None:
            self.bars[k] = [tr.price, tr.price, tr.price, tr.price, tr.qty,
                            0.0 if tr.sell else tr.qty, tr.qty if tr.sell else 0.0]
        else:
            b[1], b[2], b[3] = max(b[1], tr.price), min(b[2], tr.price), tr.price
            b[4] += tr.qty
            b[6 if tr.sell else 5] += tr.qty

    # -- absorption
    def _close_window(self, w: int) -> None:
        keys = [k for k in self.cells if k[0] == w]
        thr = float(np.quantile(self.baseline, self.q)) if len(self.baseline) >= self.min_cells else None
        self.last_threshold = thr
        lo, hi = self.win_range.get(w, [None, None])
        for k in keys:
            buy, sell = self.cells.pop(k)
            total = buy + sell
            if thr is not None and total > 0:
                b = k[1]
                # Aggressive SELLING absorbed by passive BUYERS: price must not trade
                # more than `hold` bins below the level during the window.
                if sell >= thr and sell / total >= self.min_share and lo >= (b - self.hold) * self.bin:
                    self.pending.append(dict(side="bid", win=w, bin=b, vol=sell, share=sell / total, thr=thr,
                                             end=(w + 1) * self.win_ms))
                # Aggressive BUYING absorbed by passive SELLERS.
                if buy >= thr and buy / total >= self.min_share and hi < (b + 1 + self.hold) * self.bin:
                    self.pending.append(dict(side="ask", win=w, bin=b, vol=buy, share=buy / total, thr=thr,
                                             end=(w + 1) * self.win_ms))
            # Baseline is updated AFTER testing, so a cell never sets its own threshold.
            if total > 0:
                self.baseline.append(max(buy, sell))
        self.win_range.pop(w, None)

    def _confirm(self) -> None:
        while self.pending and self.now >= self.pending[0]["end"] + self.confirm_ms:
            c = self.pending.popleft()
            i0 = bisect.bisect_right(self.tt, c["end"])
            i1 = bisect.bisect_right(self.tt, c["end"] + self.confirm_ms)
            after = self.tp[i0:i1]
            b = c["bin"]
            if c["side"] == "bid":
                held = not after or min(after) >= (b - self.hold) * self.bin
            else:
                held = not after or max(after) < (b + 1 + self.hold) * self.bin
            if held:
                c.update(price=(b + 0.5) * self.bin, t=c["end"] - self.win_ms // 2,
                         confirmed_at=c["end"] + self.confirm_ms)
                self.events.append(c)

    def _trim(self) -> None:
        cut = self.now - self.lookback_ms
        i = bisect.bisect_left(self.tt, cut)
        if i > 50_000 or (i > 0 and i > len(self.tt) // 2):
            del self.tt[:i], self.tp[:i], self.tq[:i], self.ts[:i]
        for k in [k for k in self.bars if k < cut - self.bar_ms]:
            del self.bars[k]
        self.events = [e for e in self.events if e["t"] >= cut]

    # -- outputs
    def profile(self):
        i = bisect.bisect_left(self.tt, self.now - self.lookback_ms)
        p = np.asarray(self.tp[i:])
        if len(p) == 0:
            return None
        q = np.asarray(self.tq[i:])
        s = np.asarray(self.ts[i:], bool)
        bins = (p // self.bin).astype(int)
        b0 = bins.min()
        n = bins.max() - b0 + 1
        buy = np.bincount(bins - b0, weights=np.where(s, 0, q), minlength=n)
        sell = np.bincount(bins - b0, weights=np.where(s, q, 0), minlength=n)
        vol = buy + sell
        poc, val, vah = value_area(vol)
        hvns, lvns = find_nodes(vol)
        price = lambda j: (b0 + j) * self.bin
        return dict(b0=b0, buy=buy, sell=sell, vol=vol, price=price,
                    poc=price(poc) + self.bin / 2, val=price(val), vah=price(vah) + self.bin,
                    hvns=[(price(lo), price(hi) + self.bin, price(pk) + self.bin / 2) for lo, hi, pk in hvns],
                    lvns=[price(j) + self.bin / 2 for j in lvns],
                    n_trades=len(p), start=self.tt[i])


# ----------------------------------------------------------------------- drawing

def ms_to_dt(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000, BRIS)


def render(fig, axp, axv, of: OrderFlow, symbol: str, status: str) -> None:
    import matplotlib.dates as mdates
    from matplotlib.patches import Rectangle

    axp.clear()
    axv.clear()
    bg, fg, mut = "#0b0e14", "#d5dbe6", "#7d8799"
    up, dn, hvn_c, lvn_c, poc_c = "#3aa6b9", "#e07a3f", "#b4a7ff", "#d9b44a", "#ffffff"
    fig.patch.set_facecolor(bg)
    for ax in (axp, axv):
        ax.set_facecolor(bg)
        ax.tick_params(colors=mut, labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#2a3242")
    prof = of.profile()
    if prof is None:
        axp.set_title("Waiting for trades…", color=fg)
        return
    bar_days = of.bar_ms / 86_400_000
    # value area, HVN zones, LVNs, POC (drawn across both panels)
    for ax in (axp, axv):
        ax.axhspan(prof["val"], prof["vah"], color="#ffffff", alpha=0.035, lw=0)
        for lo, hi, _ in prof["hvns"]:
            ax.axhspan(lo, hi, color=hvn_c, alpha=0.13, lw=0)
        for y in prof["lvns"]:
            ax.axhline(y, color=lvn_c, lw=0.8, ls=":", alpha=0.8)
        ax.axhline(prof["poc"], color=poc_c, lw=1.1, alpha=0.85)
    # candles
    for k, (o, h, l, c, v, bv, sv) in sorted(of.bars.items()):
        x = mdates.date2num(ms_to_dt(k + of.bar_ms // 2))
        col = up if c >= o else dn
        axp.vlines(x, l, h, color=col, lw=0.8)
        axp.add_patch(Rectangle((x - bar_days * 0.35, min(o, c)), bar_days * 0.7, max(abs(c - o), of.bin * 0.05),
                                color=col, lw=0))
    # absorption markers
    if of.events:
        vmax = max(e["vol"] for e in of.events)
        for e in of.events:
            x = mdates.date2num(ms_to_dt(e["t"]))
            size = 40 + 260 * e["vol"] / vmax
            if e["side"] == "bid":
                axp.scatter([x], [e["price"]], marker="^", s=size, color=up, edgecolors="white", linewidths=0.6, zorder=5)
            else:
                axp.scatter([x], [e["price"]], marker="v", s=size, color=dn, edgecolors="white", linewidths=0.6, zorder=5)
            axp.annotate(f"{e['vol']:.2f}", (x, e["price"]), xytext=(6, 0), textcoords="offset points",
                         color=fg, fontsize=7, va="center")
    # labels on the right edge of the price panel
    for txt, y, col in [("POC", prof["poc"], poc_c), ("VAH", prof["vah"], mut), ("VAL", prof["val"], mut)]:
        axp.annotate(f"{txt} {y:,.0f}", (1.0, y), xycoords=("axes fraction", "data"), xytext=(-4, 2),
                     textcoords="offset points", ha="right", color=col, fontsize=7)
    axp.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=BRIS))
    axp.set_xlim(mdates.date2num(ms_to_dt(of.now - of.lookback_ms)), mdates.date2num(ms_to_dt(of.now + of.bar_ms * 3)))
    axp.grid(color="#1f2532", lw=0.6)
    axp.set_xlabel("Brisbane time (AEST, UTC+10)", color=mut, fontsize=8)
    # volume profile: buy and sell aggression stacked
    ys = np.array([prof["price"](j) + of.bin / 2 for j in range(len(prof["vol"]))])
    axv.barh(ys, prof["buy"], height=of.bin * 0.9, color=up, alpha=0.75, label="aggressive buy")
    axv.barh(ys, prof["sell"], left=prof["buy"], height=of.bin * 0.9, color=dn, alpha=0.75, label="aggressive sell")
    axv.set_xlabel(f"Volume per ${of.bin:g} ({symbol[:-4] if symbol.endswith('USDT') else 'base'})", color=mut, fontsize=8)
    axv.legend(loc="lower right", fontsize=7, facecolor=bg, edgecolor="#2a3242", labelcolor=fg)
    lo = min(prof["price"](0), min((b[2] for b in of.bars.values()), default=prof["price"](0)))
    hi = max(prof["price"](len(prof["vol"])), max((b[1] for b in of.bars.values()), default=0))
    pad = (hi - lo) * 0.04
    axp.set_ylim(lo - pad, hi + pad)
    upd = ms_to_dt(of.now).strftime("%d %b %H:%M:%S")
    thr = f"{of.last_threshold:.3f}" if of.last_threshold is not None else "warming up"
    fig.suptitle(f"{symbol} · Binance spot trades · last trade {upd} AEST · {status}", color=fg, fontsize=10, x=0.01, ha="left")
    axp.set_title(f"Profile over last {of.lookback_ms // 60000} min · {prof['n_trades']:,} trades · "
                  f"▲ buyers absorbed selling  ▼ sellers absorbed buying (threshold {thr}) · "
                  f"shaded = HVN, dotted = LVN, white = POC", color=mut, fontsize=8, loc="left")
    fig.text(0.01, 0.01, "Research tool. Absorption is a heuristic description of past trades, not a trading signal. "
             "Without order-book data it cannot see icebergs or cancelled orders.", color=mut, fontsize=7)


# -------------------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Live volume profile + absorption from Binance trades")
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--bin", type=float, default=10.0, help="price bucket size in quote currency (default $10)")
    ap.add_argument("--lookback", type=float, default=60, help="minutes of trades in the profile (default 60)")
    ap.add_argument("--backfill", type=float, default=None, help="minutes of history to load at start (default = lookback)")
    ap.add_argument("--bar", type=int, default=60, help="candle length in seconds (default 60)")
    ap.add_argument("--window", type=int, default=10, help="absorption window in seconds (default 10)")
    ap.add_argument("--confirm", type=int, default=30, help="seconds price must hold after the window (default 30)")
    ap.add_argument("--hold", type=int, default=1, help="bins price may move through the level and still count (default 1)")
    ap.add_argument("--quantile", type=float, default=0.97, help="how unusual the volume must be, 0-1 (default 0.97)")
    ap.add_argument("--share", type=float, default=0.65, help="minimum aggressor share at the level (default 0.65)")
    ap.add_argument("--refresh", type=float, default=2.0, help="seconds between live updates (default 2)")
    ap.add_argument("--replay", type=float, default=None, help="replay the last N minutes instead of running live")
    ap.add_argument("--speed", type=float, default=30, help="replay speed multiplier (default 30x)")
    ap.add_argument("--png", default=None, help="render one snapshot to this image file and exit")
    a = ap.parse_args(argv)

    if a.png:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    feed = BinanceFeed(a.symbol)
    of = OrderFlow(a.bin, a.lookback, a.bar, a.window, a.confirm, a.hold, a.share, a.quantile)
    minutes = a.replay or a.backfill or a.lookback
    print(f"Loading the last {minutes:g} minutes of {feed.symbol} trades from Binance…")
    hist = feed.backfill(minutes)
    print(f"Loaded {len(hist):,} trades, gaps: {feed.gaps}")

    fig, (axp, axv) = plt.subplots(1, 2, sharey=True, figsize=(15, 8.5), gridspec_kw={"width_ratios": [4, 1], "wspace": 0.02})
    fig.subplots_adjust(left=0.05, right=0.99, top=0.91, bottom=0.08)

    def status() -> str:
        return "no gaps" if feed.gaps == 0 else f"WARNING {feed.gaps} gap(s), {feed.missing} trades missing"

    if a.png:
        of.add(hist)
        render(fig, axp, axv, of, feed.symbol, status())
        fig.savefig(a.png, dpi=110, facecolor=fig.get_facecolor())
        print(f"Saved {a.png}. Absorption events: {len(of.events)}")
        return 0

    plt.ion()
    plt.show()
    if a.replay:
        step_ms = 5_000
        i = 0
        t = hist[0].t if hist else 0
        while i < len(hist) and plt.fignum_exists(fig.number):
            t += step_ms
            j = i
            while j < len(hist) and hist[j].t <= t:
                j += 1
            of.add(hist[i:j])
            i = j
            render(fig, axp, axv, of, feed.symbol, f"REPLAY {a.speed:g}x · {status()}")
            plt.pause(step_ms / 1000 / a.speed)
        print("Replay finished. Close the window to exit.")
        plt.ioff()
        plt.show()
        return 0

    of.add(hist)
    while plt.fignum_exists(fig.number):
        try:
            of.add(feed.poll())
            render(fig, axp, axv, of, feed.symbol, f"LIVE (delayed by up to {a.refresh:g}s) · {status()}")
        except Exception as e:  # keep the window alive through network blips
            print(f"Update failed: {e}", file=sys.stderr)
        plt.pause(a.refresh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
