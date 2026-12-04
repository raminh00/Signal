"""
بک‌تست صادقانهٔ سه استراتژی برای طلا و جفت‌ارزها.

قواعد از قبل ثابت‌اند (بعد از دیدن نتیجه تغییر نمی‌کنند):
  - سیگنال فقط بعد از بسته شدن کندل صادر می‌شود و ورود در قیمت باز شدن کندل بعدی است.
  - هزینهٔ اسپرد و لغزش از هر معامله کم می‌شود.
  - اگر در یک کندل هم حد ضرر و هم حد سود لمس شود، فرض می‌کنیم حد ضرر اول خورده (بدبینانه).
  - خروج: نیمی از حجم در 1.5R، نیمهٔ دیگر در 3R، و بعد از TP1 حد ضرر به نقطهٔ ورود می‌رود.
  - داده دو بخش می‌شود: 60% اول (آموزش/مشاهده) و 40% آخر (آزمون نهایی).
  - معیار قبولی (روی آزمون نهایی): ضریب سود >= 1.3، میانگین R > 0.1، افت سرمایه <= 15R،
    و حداقل 100 معامله در کل.
"""
import io
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
SIGNAL_LINK = os.environ.get("SIGNAL_LINK", "https://t.me/c/6090175685/3")
UA = {"User-Agent": "Mozilla/5.0 (compatible; BacktestBot/1.0)"}

# هزینهٔ رفت‌وبرگشت (اسپرد + لغزش) به واحد قیمت
SYMBOLS = {
    "XAUUSD": {"yahoo": ["XAUUSD=X", "GC=F"], "cost": 0.50},
    "EURUSD": {"yahoo": ["EURUSD=X"], "cost": 0.00015},
    "GBPUSD": {"yahoo": ["GBPUSD=X"], "cost": 0.00020},
    "USDJPY": {"yahoo": ["USDJPY=X"], "cost": 0.020},
}

TP1_R, TP2_R = 1.5, 3.0
CRITERIA = {"min_trades": 100, "min_oos_trades": 30, "min_pf": 1.3, "min_avg_r": 0.10, "max_dd": 15.0,
            "max_p": 0.10}  # max_p: احتمال اینکه برتری واقعی صفر یا منفی باشد
SPLIT_FRACTION = 0.60


# ───────────────────────── داده ─────────────────────────
def fetch_hourly(symbol):
    last_err = None
    for sym in SYMBOLS[symbol]["yahoo"]:
        try:
            end = int(time.time())
            start = end - 728 * 86400
            url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(sym, safe='=')}"
                   f"?period1={start}&period2={end}&interval=1h")
            r = requests.get(url, headers=UA, timeout=40)
            r.raise_for_status()
            res = r.json()["chart"]["result"][0]
            q = res["indicators"]["quote"][0]
            df = pd.DataFrame({"open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"]},
                              index=pd.to_datetime(res["timestamp"], unit="s", utc=True)).dropna()
            df = df[~df.index.duplicated()].sort_index()
            if len(df) < 2000:
                raise ValueError(f"too few bars ({len(df)})")
            return df, sym
        except Exception as ex:
            last_err = f"{sym}: {type(ex).__name__} {str(ex)[:100]}"
            print("Fetch failed:", last_err)
    raise RuntimeError(last_err)


def to_h4(df):
    return df.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()


# ───────────────────────── اندیکاتورها ─────────────────────────
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def true_range(df):
    pc = df["close"].shift(1)
    return pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)


def atr(df, n=14):
    return true_range(df).ewm(alpha=1 / n, adjust=False).mean()


def adx(df, n=14):
    up, dn = df["high"].diff(), -df["low"].diff()
    plus = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    a = atr(df, n)
    pdi = 100 * plus.ewm(alpha=1 / n, adjust=False).mean() / a
    mdi = 100 * minus.ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean()


# ───────────────────────── استراتژی‌ها ─────────────────────────
# هر استراتژی لیستی از سیگنال‌ها برمی‌گرداند: {"i": اندیس کندل سیگنال, "side": +1/-1, "risk": فاصلهٔ حد ضرر, "max_bars": ...}
def strat_pullback(df, p=None):
    """روند + پولبک (H4): جهت روند با EMA200، ورود وقتی قیمت به EMA سریع برگشته و رد شده است."""
    p = {"ema": 20, "sl": 1.5, "adx_min": 0, **(p or {})}
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    et = ema(df["close"], p["ema"]).to_numpy()
    e50, e200 = (ema(df["close"], n).to_numpy() for n in (50, 200))
    a = atr(df).to_numpy()
    ad = adx(df).to_numpy() if p["adx_min"] else None
    sigs = []
    for i in range(210, len(df) - 1):
        if np.isnan(a[i]) or (ad is not None and not ad[i] >= p["adx_min"]):
            continue
        up = c[i] > e200[i] and e50[i] > e200[i]
        dn = c[i] < e200[i] and e50[i] < e200[i]
        if up and l[i] <= et[i] and c[i] > et[i] and c[i] > o[i]:
            sigs.append({"i": i, "side": 1, "risk": p["sl"] * a[i], "max_bars": 60})
        elif dn and h[i] >= et[i] and c[i] < et[i] and c[i] < o[i]:
            sigs.append({"i": i, "side": -1, "risk": p["sl"] * a[i], "max_bars": 60})
    return sigs


def strat_donchian(df, p=None):
    """شکست کانال دانچیان (H4) با فیلتر قدرت روند ADX."""
    p = {"n": 20, "adx_min": 20, "sl": 2.0, **(p or {})}
    c = df["close"].to_numpy()
    hh = df["high"].shift(1).rolling(p["n"]).max().to_numpy()
    ll = df["low"].shift(1).rolling(p["n"]).min().to_numpy()
    a = atr(df).to_numpy()
    ad = adx(df).to_numpy()
    sigs = []
    for i in range(40, len(df) - 1):
        if np.isnan(a[i]) or np.isnan(ad[i]) or np.isnan(hh[i]):
            continue
        if ad[i] > p["adx_min"]:
            if c[i] > hh[i]:
                sigs.append({"i": i, "side": 1, "risk": p["sl"] * a[i], "max_bars": 60})
            elif c[i] < ll[i]:
                sigs.append({"i": i, "side": -1, "risk": p["sl"] * a[i], "max_bars": 60})
    return sigs


def strat_asia(df, p=None):
    """شکست محدودهٔ آسیا در بازگشایی لندن (یک‌ساعته). روزی حداکثر یک سیگنال."""
    p = {"buffer": 0.1, "end": 10, "rmin": 1.5, **(p or {})}
    c = df["close"].to_numpy()
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    a = atr(df).to_numpy()
    hours = df.index.hour.to_numpy()
    days = np.array([d.toordinal() for d in df.index.date])
    wd = df.index.dayofweek.to_numpy()
    asia = {}
    for i in range(len(df)):
        if hours[i] < 7:
            hi, lo, n = asia.get(days[i], (-np.inf, np.inf, 0))
            asia[days[i]] = (max(hi, h[i]), min(lo, l[i]), n + 1)
    used, sigs = set(), []
    for i in range(1, len(df) - 1):
        if not (7 <= hours[i] <= p["end"]) or wd[i] >= 5 or days[i] in used or np.isnan(a[i]):
            continue
        hi, lo, n = asia.get(days[i], (None, None, 0))
        if n < 6:
            continue
        rng = hi - lo
        if not (p["rmin"] <= rng / a[i] <= 5.0):
            continue
        buf = p["buffer"] * a[i]
        side = 1 if c[i] > hi + buf else (-1 if c[i] < lo - buf else 0)
        if side == 0:
            continue
        risk = (c[i] - lo) if side == 1 else (hi - c[i])
        if risk <= 0:
            continue
        used.add(days[i])
        sigs.append({"i": i, "side": side, "risk": risk, "max_bars": max(1, 17 - hours[i])})
    return sigs


# ───────────────────────── مفاهیم ICT / Smart Money (تعریف ثابت و قابل‌کدنویسی) ─────────────────────────
# هشدار: این مفاهیم در عمل تفسیری‌اند؛ اینجا یک تعریف مشخص و بدون تغییر از هرکدام کد شده است.
def htf_bias(df1h):
    """جهت تایم‌فریم بالاتر: بسته شدن H4 بالا/پایین EMA50. فقط از کندل‌های H4 بسته‌شده استفاده می‌شود."""
    h4 = to_h4(df1h)
    bias = np.sign(h4["close"] - ema(h4["close"], 50))
    ends = h4.index + pd.Timedelta(hours=4)
    b = pd.Series(bias.to_numpy(), index=ends)
    close_times = df1h.index + pd.Timedelta(hours=1)
    union = b.index.union(close_times)
    return b.reindex(union).ffill().reindex(close_times).fillna(0).to_numpy()


def strat_sweep(df, p=None):
    """ICT: جاروی نقدینگی (سقف/کف روز قبل یا محدودهٔ آسیا) در کیل‌زون لندن/نیویورک و بازگشت."""
    p = {"frac": 0.4, "ny": 1, "slbuf": 0.1, **(p or {})}
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    a = atr(df).to_numpy()
    hours = df.index.hour.to_numpy()
    days = np.array([d.toordinal() for d in df.index.date])
    wd = df.index.dayofweek.to_numpy()
    daily, asia = {}, {}
    for i in range(len(df)):
        d = days[i]
        hi, lo = daily.get(d, (-np.inf, np.inf))
        daily[d] = (max(hi, h[i]), min(lo, l[i]))
        if hours[i] < 7:
            ah, al, n = asia.get(d, (-np.inf, np.inf, 0))
            asia[d] = (max(ah, h[i]), min(al, l[i]), n + 1)
    day_list = sorted(daily)
    prev_of = {day_list[k]: day_list[k - 1] for k in range(1, len(day_list))}
    used, sigs = set(), []
    for i in range(30, len(df) - 1):
        hr = hours[i]
        in_kz = (7 <= hr <= 10) or (p["ny"] and 12 <= hr <= 15)
        if not in_kz or wd[i] >= 5 or days[i] in used or np.isnan(a[i]):
            continue
        rng = h[i] - l[i]
        if rng <= 0:
            continue
        highs, lows = [], []
        pv = prev_of.get(days[i])
        if pv is not None:
            highs.append(daily[pv][0])
            lows.append(daily[pv][1])
        ah = asia.get(days[i])
        if ah and ah[2] >= 6:
            highs.append(ah[0])
            lows.append(ah[1])
        side = 0
        if any(h[i] > lv and c[i] < lv for lv in highs) and c[i] < o[i] and (c[i] - l[i]) <= p["frac"] * rng:
            side = -1
            risk = (h[i] + p["slbuf"] * a[i]) - c[i]
        elif any(l[i] < lv and c[i] > lv for lv in lows) and c[i] > o[i] and (h[i] - c[i]) <= p["frac"] * rng:
            side = 1
            risk = c[i] - (l[i] - p["slbuf"] * a[i])
        if side and 0.3 * a[i] <= risk <= 2.5 * a[i]:
            used.add(days[i])
            sigs.append({"i": i, "side": side, "risk": risk, "max_bars": 24})
    return sigs


def strat_ob(df, p=None):
    """SMC: شکست ساختار با کندل جابه‌جایی (displacement) و ورود در بازگشت به اردر بلاک، هم‌جهت با H4."""
    p = {"disp": 1.2, "bias": 1, "end": 16, **(p or {})}
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    a = atr(df).to_numpy()
    hours = df.index.hour.to_numpy()
    wd = df.index.dayofweek.to_numpy()
    bias = htf_bias(df)
    pending, sigs = [], []
    for i in range(60, len(df) - 1):
        if not np.isnan(a[i]):
            hh, ll = h[i - 12:i].max(), l[i - 12:i].min()
            if c[i] > hh and (h[i] - l[i]) >= p["disp"] * a[i] and c[i] > o[i]:
                for k in range(i - 1, i - 6, -1):
                    if c[k] < o[k]:
                        pending.append({"side": 1, "lo": l[k], "hi": h[k], "born": i, "exp": i + 24})
                        break
            elif c[i] < ll and (h[i] - l[i]) >= p["disp"] * a[i] and c[i] < o[i]:
                for k in range(i - 1, i - 6, -1):
                    if c[k] > o[k]:
                        pending.append({"side": -1, "lo": l[k], "hi": h[k], "born": i, "exp": i + 24})
                        break
        keep = []
        for z in pending:
            if i > z["exp"]:
                continue
            if z["born"] == i:
                keep.append(z)
                continue
            ok_time = 7 <= hours[i] <= p["end"] and wd[i] < 5 and not np.isnan(a[i])
            if z["side"] == 1:
                if c[i] < z["lo"]:
                    continue
                if ok_time and l[i] <= z["hi"] and c[i] > z["lo"] and (not p["bias"] or bias[i] > 0):
                    risk = c[i] - (z["lo"] - 0.1 * a[i])
                    if 0.3 * a[i] <= risk <= 3 * a[i]:
                        sigs.append({"i": i, "side": 1, "risk": risk, "max_bars": 24})
                        continue
            else:
                if c[i] > z["hi"]:
                    continue
                if ok_time and h[i] >= z["lo"] and c[i] < z["hi"] and (not p["bias"] or bias[i] < 0):
                    risk = (z["hi"] + 0.1 * a[i]) - c[i]
                    if 0.3 * a[i] <= risk <= 3 * a[i]:
                        sigs.append({"i": i, "side": -1, "risk": risk, "max_bars": 24})
                        continue
            keep.append(z)
        pending = keep
    return sigs


def strat_fvg(df, p=None):
    """ICT: فیر ولیو گپ (FVG) با کندل جابه‌جایی، ورود در بازگشت؛ خرید در تخفیف و فروش در پریمیوم."""
    p = {"disp": 1.0, "pd": 1, "end": 16, **(p or {})}
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    a = atr(df).to_numpy()
    hours = df.index.hour.to_numpy()
    wd = df.index.dayofweek.to_numpy()
    bias = htf_bias(df)
    mid = ((df["high"].rolling(48).max() + df["low"].rolling(48).min()) / 2).to_numpy()
    pending, sigs = [], []
    for i in range(60, len(df) - 1):
        if not np.isnan(a[i - 1]):
            mid_rng = h[i - 1] - l[i - 1]
            if l[i] > h[i - 2] and c[i - 1] > o[i - 1] and mid_rng >= p["disp"] * a[i - 1]:
                pending.append({"side": 1, "lo": h[i - 2], "hi": l[i], "born": i, "exp": i + 20})
            elif h[i] < l[i - 2] and c[i - 1] < o[i - 1] and mid_rng >= p["disp"] * a[i - 1]:
                pending.append({"side": -1, "lo": h[i], "hi": l[i - 2], "born": i, "exp": i + 20})
        keep = []
        for z in pending:
            if i > z["exp"]:
                continue
            if z["born"] == i:
                keep.append(z)
                continue
            ok_time = 7 <= hours[i] <= p["end"] and wd[i] < 5 and not np.isnan(a[i]) and not np.isnan(mid[i])
            if z["side"] == 1:
                if c[i] < z["lo"]:
                    continue
                if (ok_time and l[i] <= z["hi"] and c[i] > z["lo"] and bias[i] > 0
                        and (not p["pd"] or c[i] < mid[i])):
                    risk = c[i] - (z["lo"] - 0.2 * a[i])
                    if 0.3 * a[i] <= risk <= 3 * a[i]:
                        sigs.append({"i": i, "side": 1, "risk": risk, "max_bars": 24})
                        continue
            else:
                if c[i] > z["hi"]:
                    continue
                if (ok_time and h[i] >= z["lo"] and c[i] < z["hi"] and bias[i] < 0
                        and (not p["pd"] or c[i] > mid[i])):
                    risk = (z["hi"] + 0.2 * a[i]) - c[i]
                    if 0.3 * a[i] <= risk <= 3 * a[i]:
                        sigs.append({"i": i, "side": -1, "risk": risk, "max_bars": 24})
                        continue
            keep.append(z)
        pending = keep
    return sigs


STRATEGIES = [
    ("pullback", "روند + پولبک (H4)", strat_pullback, "h4", ["XAUUSD", "EURUSD", "GBPUSD", "USDJPY"]),
    ("donchian", "شکست کانال دانچیان + ADX (H4)", strat_donchian, "h4", ["XAUUSD", "EURUSD", "GBPUSD", "USDJPY"]),
    ("asia", "شکست محدودهٔ آسیا در لندن (H1)", strat_asia, "h1", ["EURUSD", "GBPUSD"]),
    ("sweep", "ICT: جاروی نقدینگی + بازگشت (H1)", strat_sweep, "h1", ["XAUUSD", "EURUSD", "GBPUSD", "USDJPY"]),
    ("ob", "SMC: اردر بلاک + شکست ساختار (H1)", strat_ob, "h1", ["XAUUSD", "EURUSD", "GBPUSD", "USDJPY"]),
    ("fvg", "ICT: فیر ولیو گپ + ناحیهٔ تخفیف/پریمیوم (H1)", strat_fvg, "h1", ["XAUUSD", "EURUSD", "GBPUSD", "USDJPY"]),
]


# ───────────────────────── موتور شبیه‌سازی ─────────────────────────
def simulate(df, sigs, cost_price, strategy="", symbol="", tp1_r=TP1_R, tp2_r=TP2_R):
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    times = df.index
    trades, busy = [], -1
    for s in sigs:
        i = s["i"]
        j = i + 1
        if j >= len(df) or j <= busy:
            continue
        side, risk = s["side"], s["risk"]
        if risk <= 0:
            continue
        entry = o[j]
        sl = entry - side * risk
        tp1 = entry + side * tp1_r * risk
        tp2 = entry + side * tp2_r * risk
        end = min(len(df) - 1, i + s["max_bars"])
        stage, R, done, exit_k = 0, 0.0, False, end
        for k in range(j, end + 1):
            hi, lo = h[k], l[k]
            if stage == 0:
                hit_sl = (lo <= sl) if side == 1 else (hi >= sl)
                hit_tp1 = (hi >= tp1) if side == 1 else (lo <= tp1)
                if hit_sl:                       # بدبینانه: حد ضرر اول
                    R, done, exit_k = -1.0, True, k
                    break
                if hit_tp1:
                    R += 0.5 * tp1_r
                    stage, sl = 1, entry         # حد ضرر به نقطهٔ ورود
            else:
                hit_be = (lo <= sl) if side == 1 else (hi >= sl)
                hit_tp2 = (hi >= tp2) if side == 1 else (lo <= tp2)
                if hit_be:
                    done, exit_k = True, k
                    break
                if hit_tp2:
                    R += 0.5 * tp2_r
                    done, exit_k = True, k
                    break
        if not done:                              # خروج زمانی در قیمت بسته شدن
            remaining = 1.0 if stage == 0 else 0.5
            R += remaining * side * (c[end] - entry) / risk
            exit_k = end
        R -= cost_price / risk
        trades.append({"strategy": strategy, "symbol": symbol, "entry_time": times[j], "exit_time": times[exit_k],
                       "side": "buy" if side == 1 else "sell", "R": float(R)})
        busy = exit_k
    return trades


# ───────────────────────── معیارها ─────────────────────────
def metrics(trs):
    if not trs:
        return {"n": 0, "wr": 0.0, "avg": 0.0, "pf": 0.0, "tot": 0.0, "dd": 0.0}
    trs = sorted(trs, key=lambda t: t["entry_time"])
    R = np.array([t["R"] for t in trs])
    gains, losses = R[R > 0].sum(), -R[R <= 0].sum()
    pf = gains / losses if losses > 0 else float("inf")
    cum = np.cumsum(R)
    dd = float((np.maximum.accumulate(cum) - cum).max())
    return {"n": len(R), "wr": float((R > 0).mean() * 100), "avg": float(R.mean()), "pf": float(pf),
            "tot": float(R.sum()), "dd": dd}


def bootstrap_ci(trs, n_boot=2000, seed=1):
    """فاصلهٔ اطمینان ۹۵٪ میانگین R با نمونه‌گیری مجدد، و احتمال اینکه میانگین واقعی <= 0 باشد."""
    R = np.array([t["R"] for t in trs])
    if len(R) < 10:
        return None
    rng = np.random.default_rng(seed)
    means = rng.choice(R, size=(n_boot, len(R)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), float((means <= 0).mean())


def verdict(total_n, oos, p=1.0):
    ok = (total_n >= CRITERIA["min_trades"] and oos["n"] >= CRITERIA["min_oos_trades"]
          and oos["pf"] >= CRITERIA["min_pf"] and oos["avg"] > CRITERIA["min_avg_r"]
          and oos["dd"] <= CRITERIA["max_dd"] and p <= CRITERIA["max_p"])
    return ok


def fmt_row(label, m):
    pf = "inf" if m["pf"] == float("inf") else f"{m['pf']:.2f}"
    return f"{label:<7}{m['n']:>4} {m['wr']:>5.1f} {m['avg']:>6.2f} {pf:>5} {m['tot']:>7.1f} {m['dd']:>5.1f}"


HEADER = "Set     N   Win%   AvgR    PF    TotR  MaxDD"


def run_backtest(data):
    """data: {symbol: df1h}. خروجی: (trades, split_time, گزارش‌ها)"""
    h4 = {s: to_h4(df) for s, df in data.items()}
    start = min(df.index[0] for df in data.values())
    end = max(df.index[-1] for df in data.values())
    split = start + (end - start) * SPLIT_FRACTION
    all_trades = []
    for key, title, fn, tf, symbols in STRATEGIES:
        for sym in symbols:
            if sym not in data:
                continue
            df = h4[sym] if tf == "h4" else data[sym]
            sigs = fn(df)
            all_trades += simulate(df, sigs, SYMBOLS[sym]["cost"], key, sym)
    return all_trades, split


def build_report(trades, split, notes):
    lines, summary = [], []
    for key, title, _, _, symbols in STRATEGIES:
        trs = [t for t in trades if t["strategy"] == key]
        ins = [t for t in trs if t["entry_time"] < split]
        oos = [t for t in trs if t["entry_time"] >= split]
        mi, mo, ma = metrics(ins), metrics(oos), metrics(trs)
        ci = bootstrap_ci(oos)
        ok = verdict(ma["n"], mo, ci[2] if ci else 1.0)
        summary.append((key, title, ok))
        per = []
        for sym in symbols:
            ms = metrics([t for t in oos if t["symbol"] == sym])
            per.append(fmt_row(sym, ms))
        ci_txt = ""
        if ci:
            ci_txt = (f"\nفاصله‌ی اطمینان ۹۵٪ میانگین R در آزمون: [{ci[0]:.2f} ، {ci[1]:.2f}]"
                      f"\nاحتمال اینکه برتری واقعی صفر یا منفی باشد: {ci[2] * 100:.0f}٪")
        lines.append(f"<b>{title}</b>\nنتیجه: {'✅ قبول' if ok else '❌ رد'}\n<pre>{HEADER}\n"
                     f"{fmt_row('Train', mi)}\n{fmt_row('Test', mo)}\n{fmt_row('All', ma)}\n"
                     f"-- Test per symbol --\n" + "\n".join(per) + f"</pre>{ci_txt}")
    head = ("<b>گزارش بک‌تست استراتژی‌ها</b>\n"
            f"بازه: {notes['start']} تا {notes['end']}\n"
            f"آزمون نهایی از: {split.strftime('%Y-%m-%d')}\n"
            f"معیار قبولی (روی آزمون): PF ≥ {CRITERIA['min_pf']}، میانگین R > {CRITERIA['min_avg_r']}، "
            f"افت ≤ {CRITERIA['max_dd']:.0f}R، احتمال بی‌برتری ≤ {CRITERIA['max_p'] * 100:.0f}٪، حداقل {CRITERIA['min_trades']} معامله در کل.\n"
            f"توجه: چون چند استراتژی هم‌زمان آزموده می‌شود، احتمال «قبول شدن تصادفی» یکی از آن‌ها بیشتر از حالت تکی است.\n"
            f"منبع داده: {notes['sources']}\n")
    tail = ("\n⚠️ بک‌تست روی داده‌ی گذشته است و تضمینی برای آینده نیست. R یعنی چند برابرِ ریسک اولیه. "
            "هزینه‌ی اسپرد و لغزش حساب شده است.")
    return head + "\n" + "\n\n".join(lines) + tail, summary


# ───────────────────────── نمودار و تلگرام ─────────────────────────
def make_chart(trades, split, path="equity.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=130)
    fig.patch.set_facecolor("#0a1330")
    ax.set_facecolor("#0e1a3d")
    colors = {"pullback": "#4da3ff", "donchian": "#f0b429", "asia": "#2ec4b6", "sweep": "#e879b9", "ob": "#a58bff", "fvg": "#c8e64a"}
    for key, title, _, _, _ in STRATEGIES:
        trs = sorted([t for t in trades if t["strategy"] == key], key=lambda t: t["entry_time"])
        if not trs:
            continue
        cum = np.cumsum([t["R"] for t in trs])
        ax.plot([t["entry_time"] for t in trs], cum, label=key, color=colors.get(key, "#ffffff"), linewidth=2)
    ax.axvline(split, color="#ff4d4f", linestyle="--", linewidth=1.5)
    ax.text(split, ax.get_ylim()[1], "  test period", color="#ff8f8f", va="top", fontsize=10)
    ax.axhline(0, color="#8e9bbb", linewidth=0.8)
    ax.set_title("Cumulative R by strategy (after costs)", color="#e6c77a")
    ax.tick_params(colors="#aebbd8")
    for sp in ax.spines.values():
        sp.set_color("#2a3a66")
    ax.grid(color="#22305e", linewidth=0.6)
    ax.legend(facecolor="#0e1a3d", edgecolor="#2a3a66", labelcolor="#f4f6fb")
    ax.set_ylabel("R", color="#aebbd8")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def tg_target():
    m = re.search(r"t\.me/c/(\d+)/(\d+)(?:/(\d+))?", SIGNAL_LINK)
    if not m:
        return None
    return "-100" + m.group(1), (m.group(2) if m.group(3) else None)


def tg_send(kind, payload, files=None):
    t = tg_target()
    if not BOT_TOKEN:
        print("(telegram not configured: secret TELEGRAM_BOT_TOKEN is EMPTY in this repository)")
        return False
    if not t:
        print("(telegram not configured: SIGNAL_LINK could not be parsed)")
        return False
    data = {"chat_id": t[0], **payload}
    if t[1]:
        data["message_thread_id"] = t[1]
    r = requests.post(f"https://api.telegram.org/bot{BOT_TOKEN}/{kind}", data=data, files=files, timeout=60)
    if not r.ok:
        print("Telegram error:", r.text[:300].replace(BOT_TOKEN, "***"))
    return r.ok


def split_message(text, limit=3800):
    parts, cur = [], ""
    for block in text.split("\n\n"):
        if len(cur) + len(block) + 2 > limit and cur:
            parts.append(cur)
            cur = block
        else:
            cur = f"{cur}\n\n{block}" if cur else block
    parts.append(cur)
    return parts


def main():
    data, notes_src = {}, []
    for sym in SYMBOLS:
        try:
            df, used = fetch_hourly(sym)
            data[sym] = df
            notes_src.append(f"{sym}={used}")
        except Exception as ex:
            print(f"Skipping {sym}: {ex}")
    if len(data) < 2:
        msg = "❌ بک‌تست انجام نشد: داده‌ی کافی دریافت نشد."
        print(msg)
        tg_send("sendMessage", {"text": msg})
        sys.exit(1)
    trades, split = run_backtest(data)
    start = min(df.index[0] for df in data.values()).strftime("%Y-%m-%d")
    end = max(df.index[-1] for df in data.values()).strftime("%Y-%m-%d")
    report, summary = build_report(trades, split, {"start": start, "end": end, "sources": ", ".join(notes_src)})
    print(re.sub(r"<[^>]+>", "", report))
    pd.DataFrame(trades).to_csv("trades.csv", index=False)
    chart = make_chart(trades, split)
    for part in split_message(report):
        tg_send("sendMessage", {"text": part, "parse_mode": "HTML"})
    with open(chart, "rb") as f:
        tg_send("sendPhoto", {"caption": "Cumulative R (after costs)"}, {"photo": f})
    with open("trades.csv", "rb") as f:
        tg_send("sendDocument", {"caption": "trades.csv"}, {"document": f})


if __name__ == "__main__":
    main()
