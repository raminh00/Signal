"""
بهینه‌سازی صادقانهٔ پارامترها.

قواعد (از قبل ثابت):
  1) انتخاب پارامتر فقط روی ۶۰٪ اول داده (آموزش) انجام می‌شود. دورهٔ آزمون هرگز در انتخاب نقش ندارد.
  2) شبکهٔ پارامترها کوچک و از پیش تعیین‌شده است (تا بیش‌برازش نشود).
  3) دو معیار انتخاب نشان داده می‌شود:
       A) بهترین «امید ریاضی» (آمارهٔ t میانگین R)
       B) بالاترین «وین‌ریت»، به شرط اینکه روی آموزش هنوز سودده باشد (میانگین R >= 0.05 و PF >= 1.1)
  4) نتیجه‌ی هر دو روی دورهٔ آزمون یک‌بار و بدون تغییر گزارش می‌شود، با همان معیار قبولیِ backtest.py.
"""
import itertools
import re
import sys

import numpy as np
import pandas as pd

import backtest as bt

GRIDS = {
    "pullback": {"ema": [20, 50], "sl": [1.0, 1.5, 2.0], "adx_min": [0, 20]},
    "donchian": {"n": [15, 20, 30], "adx_min": [15, 20, 25], "sl": [1.5, 2.0, 2.5]},
    "asia": {"buffer": [0.1, 0.2], "end": [10, 12], "rmin": [1.5, 2.0]},
    "sweep": {"frac": [0.3, 0.4, 0.5], "ny": [0, 1], "slbuf": [0.1, 0.2]},
    "ob": {"disp": [1.0, 1.2, 1.5], "bias": [0, 1], "end": [12, 16]},
    "fvg": {"disp": [0.8, 1.0, 1.3], "pd": [0, 1], "end": [12, 16]},
}
EXITS = [(1.0, 2.0), (1.5, 3.0), (1.0, 3.0)]   # (TP1, TP2) به‌صورت ضریبی از ریسک
MIN_TRAIN_TRADES = 60
B_MIN_AVG, B_MIN_PF = 0.05, 1.1


def tstat(R):
    R = np.asarray(R, dtype=float)
    if len(R) < 5 or R.std() == 0:
        return 0.0
    return float(R.mean() / (R.std(ddof=1) / np.sqrt(len(R))))


def pf_of(m):
    return m["pf"]


def explore(key, fn, tf, symbols, data, h4, split):
    results = []
    names = list(GRIDS[key])
    for vals in itertools.product(*GRIDS[key].values()):
        p = dict(zip(names, vals))
        prepared = {}
        for sym in symbols:
            if sym not in data:
                continue
            df = h4[sym] if tf == "h4" else data[sym]
            prepared[sym] = (df, fn(df, p))
        for ex in EXITS:
            trades = []
            for sym, (df, sigs) in prepared.items():
                trades += bt.simulate(df, sigs, bt.SYMBOLS[sym]["cost"], key, sym, tp1_r=ex[0], tp2_r=ex[1])
            train = [t for t in trades if t["entry_time"] < split]
            test = [t for t in trades if t["entry_time"] >= split]
            results.append({"p": p, "ex": ex, "train": train, "test": test,
                            "mt": bt.metrics(train), "ms": bt.metrics(test),
                            "t": tstat([t["R"] for t in train])})
    return results


def pick(results):
    ok = [r for r in results if r["mt"]["n"] >= MIN_TRAIN_TRADES]
    a = max(ok, key=lambda r: r["t"]) if ok else None
    okb = [r for r in ok if r["mt"]["avg"] >= B_MIN_AVG and r["mt"]["pf"] >= B_MIN_PF]
    b = max(okb, key=lambda r: (r["mt"]["wr"], r["t"])) if okb else None
    return a, b, ok


def short_p(r):
    return " ".join(f"{k}={v}" for k, v in r["p"].items()) + f" exit={r['ex'][0]}/{r['ex'][1]}"


def block(label, r, total_trades_key):
    if r is None:
        return f"{label}: هیچ ترکیبی شرایط را نداشت", None
    ci = bt.bootstrap_ci(r["test"])
    p = ci[2] if ci else 1.0
    ok = bt.verdict(r["mt"]["n"] + r["ms"]["n"], r["ms"], p)
    p_txt = f"{p * 100:.0f}٪" if ci else "-"
    rows = (f"{bt.fmt_row(label + '-Tr', r['mt'])}\n{bt.fmt_row(label + '-Te', r['ms'])}")
    txt = (f"{label}) {'✅ قبول' if ok else '❌ رد'} | احتمال بی‌برتری در آزمون: {p_txt}\n"
           f"پارامتر: {short_p(r)}")
    return txt, rows


def main():
    data, sources = {}, []
    for sym in bt.SYMBOLS:
        try:
            df, used = bt.fetch_hourly(sym)
            data[sym] = df
            sources.append(f"{sym}={used}")
        except Exception as ex:
            print(f"Skipping {sym}: {ex}")
    if len(data) < 2:
        bt.tg_send("sendMessage", {"text": "❌ بهینه‌سازی انجام نشد: داده‌ی کافی دریافت نشد."})
        sys.exit(1)
    h4 = {s: bt.to_h4(df) for s, df in data.items()}
    start = min(df.index[0] for df in data.values())
    end = max(df.index[-1] for df in data.values())
    split = start + (end - start) * bt.SPLIT_FRACTION

    base_trades, _ = bt.run_backtest(data)
    blocks, grid_rows, total_combos = [], [], 0
    for key, title, fn, tf, symbols in bt.STRATEGIES:
        res = explore(key, fn, tf, symbols, data, h4, split)
        total_combos += len(res)
        a, b, ok_list = pick(res)
        stable = np.mean([r["mt"]["avg"] > 0 for r in ok_list]) * 100 if ok_list else 0
        base = [t for t in base_trades if t["strategy"] == key]
        mb = bt.metrics([t for t in base if t["entry_time"] >= split])
        ta, ra = block("A", a, key)
        tb, rb = block("B", b, key)
        pre = [bt.HEADER, bt.fmt_row("Base-Te", mb)]
        if ra:
            pre.append(ra)
        if rb:
            pre.append(rb)
        blocks.append(f"<b>{title}</b>\n<pre>" + "\n".join(pre) + f"</pre>\n{ta}\n{tb}\n"
                      f"پایداری: {stable:.0f}٪ از ترکیب‌های آموزش سودده بودند ({len(ok_list)} ترکیب معتبر)")
        for r in res:
            grid_rows.append({"strategy": key, **r["p"], "tp1": r["ex"][0], "tp2": r["ex"][1],
                              "train_n": r["mt"]["n"], "train_win": round(r["mt"]["wr"], 1),
                              "train_avgR": round(r["mt"]["avg"], 3), "train_pf": round(r["mt"]["pf"], 2),
                              "test_n": r["ms"]["n"], "test_win": round(r["ms"]["wr"], 1),
                              "test_avgR": round(r["ms"]["avg"], 3), "test_pf": round(r["ms"]["pf"], 2)})
    head = ("<b>گزارش بهینه‌سازی</b>\n"
            f"آزمون نهایی از: {split.strftime('%Y-%m-%d')} (در انتخاب پارامتر هیچ نقشی نداشته است)\n"
            f"تعداد ترکیب‌های آزموده‌شده: {total_combos}\n"
            "A = بهترین امید ریاضی (آموزش)، B = بالاترین وین‌ریت با سودده ماندن در آموزش.\n"
            "Base-Te = نتیجه‌ی پارامترهای پیش‌فرض روی آزمون.\n"
            f"منبع داده: {', '.join(sources)}\n")
    tail = ("\n⚠️ هرچه ترکیب بیشتری آزموده شود، شانس اینکه یکی فقط از روی اقبال خوب به‌نظر برسد بیشتر است؛ "
            "اگر نتیجه‌ی آزمون بدتر از آموزش بود، یعنی بیش‌برازش اتفاق افتاده. "
            "وین‌ریت بالا به‌تنهایی نشانه‌ی سودآوری نیست؛ ستون AvgR و PF را ببینید.")
    report = head + "\n" + "\n\n".join(blocks) + tail
    print(re.sub(r"<[^>]+>", "", report))
    pd.DataFrame(grid_rows).to_csv("grid.csv", index=False)
    for part in bt.split_message(report):
        bt.tg_send("sendMessage", {"text": part, "parse_mode": "HTML"})
    with open("grid.csv", "rb") as f:
        bt.tg_send("sendDocument", {"caption": "grid.csv (همه‌ی ترکیب‌ها)"}, {"document": f})


if __name__ == "__main__":
    main()
