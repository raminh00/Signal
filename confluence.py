"""
افزودن فیلترهای تأیید (کانفلوئنس) برای بالا بردن وین‌ریت، با ارزیابی صادقانه.

روش:
  - هشت فیلتر ثابت و از پیش تعریف‌شده (همه فقط از داده‌ی تا لحظه‌ی بسته شدن کندل استفاده می‌کنند).
  - برای هر استراتژی، فیلترها یکی‌یکی روی ۶۰٪ اول داده (آموزش) اضافه می‌شوند (حداکثر ۳ فیلتر):
    هر بار فیلتری انتخاب می‌شود که وین‌ریت آموزش را بالا ببرد، به شرط اینکه استراتژی روی آموزش سودده بماند
    (میانگین R >= 0.05 و PF >= 1.1) و حداقل ۶۰ معامله باقی بماند.
  - بعد، یک پروفایل خروج «وین‌ریت‌محور» (حد سود اول نزدیک‌تر) هم با همان شرط‌ها آزموده می‌شود.
  - ۴۰٪ آخر (آزمون) هرگز در انتخاب نقش ندارد و فقط یک‌بار گزارش می‌شود.
"""
import re
import sys

import numpy as np
import pandas as pd

import backtest as bt

FILTERS = {
    "htf": "هم‌جهت با روند تایم‌فریم بالاتر",
    "mom": "مومنتوم RSI هم‌جهت",
    "ext": "قیمت از EMA20 دور نشده",
    "vol": "نوسان نرمال (نه خیلی کم، نه خیلی زیاد)",
    "conf": "کندل تأیید قوی (بدنه >= نصف کندل)",
    "sess": "ساعات لندن/نیویورک",
    "wk": "حذف دوشنبه صبح و جمعه عصر",
    "adx": "قدرت روند ADX >= 20",
}
MAX_FILTERS = 3
MIN_TRAIN_TRADES = 60
MIN_AVG, MIN_PF = 0.05, 1.1
MIN_GAIN = 1.0                                   # حداقل افزایش وین‌ریت آموزش (درصد) برای پذیرش یک فیلتر
BASE_EXIT = (1.5, 3.0)
WIN_EXITS = [(0.8, 2.0), (1.0, 2.0), (1.0, 3.0)]


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def htf_bias_generic(df, base_h, rule, htf_h, n):
    hf = df.resample(rule).agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    bias = np.sign(hf["close"] - bt.ema(hf["close"], n))
    b = pd.Series(bias.to_numpy(), index=hf.index + pd.Timedelta(hours=htf_h))
    close_times = df.index + pd.Timedelta(hours=base_h)
    union = b.index.union(close_times)
    return b.reindex(union).ffill().reindex(close_times).fillna(0).to_numpy()


def build_masks(df, tf):
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    a = bt.atr(df).to_numpy()
    e20 = bt.ema(df["close"], 20).to_numpy()
    rs = rsi(df["close"]).to_numpy()
    ad = bt.adx(df).to_numpy()
    hours = df.index.hour.to_numpy()
    wd = df.index.dayofweek.to_numpy()
    if tf == "h1":
        bias = htf_bias_generic(df, 1, "4h", 4, 50)
    else:
        bias = htf_bias_generic(df, 4, "1D", 24, 20)
    atr_avg = pd.Series(a).rolling(100).mean().to_numpy()
    ratio = a / atr_avg
    rng, body = h - l, np.abs(c - o)
    all_true = np.ones(len(df), dtype=bool)
    sess = ((hours >= 7) & (hours <= 16)) if tf == "h1" else all_true
    bad_wk = ((wd == 4) & (hours >= 15)) | ((wd == 0) & (hours < 7))
    ext = np.abs(c - e20) <= 1.5 * a
    volok = (ratio >= 0.8) & (ratio <= 1.6)
    return {
        "htf": (bias > 0, bias < 0),
        "mom": (rs > 50, rs < 50),
        "ext": (ext, ext),
        "vol": (volok, volok),
        "conf": ((c > o) & (body >= 0.5 * rng), (c < o) & (body >= 0.5 * rng)),
        "sess": (sess, sess),
        "wk": (~bad_wk, ~bad_wk),
        "adx": (ad >= 20, ad >= 20),
    }


def apply_filters(sigs, masks, selected):
    out = []
    for s in sigs:
        k = 0 if s["side"] == 1 else 1
        if all(masks[f][k][s["i"]] for f in selected):
            out.append(s)
    return out


def evaluate(prepared, key, selected, ex, split):
    trades = []
    for sym, (df, sigs, masks) in prepared.items():
        fs = apply_filters(sigs, masks, selected)
        trades += bt.simulate(df, fs, bt.SYMBOLS[sym]["cost"], key, sym, tp1_r=ex[0], tp2_r=ex[1])
    train = [t for t in trades if t["entry_time"] < split]
    test = [t for t in trades if t["entry_time"] >= split]
    return bt.metrics(train), bt.metrics(test), test


def ok_train(m):
    return m["n"] >= MIN_TRAIN_TRADES and m["avg"] >= MIN_AVG and m["pf"] >= MIN_PF


def build_confluence(prepared, key, split, log):
    selected, ex = [], BASE_EXIT
    cur_tr, _, _ = evaluate(prepared, key, selected, ex, split)
    for step in range(MAX_FILTERS):
        best = None
        for f in FILTERS:
            if f in selected:
                continue
            m, ms, _ = evaluate(prepared, key, selected + [f], ex, split)
            log.append({"strategy": key, "step": step + 1, "filter": f, "train_n": m["n"],
                        "train_win": round(m["wr"], 1), "train_avgR": round(m["avg"], 3),
                        "train_pf": round(m["pf"], 2)})
            if ok_train(m) and m["wr"] >= cur_tr["wr"] + MIN_GAIN:
                if best is None or (m["wr"], m["avg"]) > (best[1]["wr"], best[1]["avg"]):
                    best = (f, m)
        if best is None:
            break
        selected.append(best[0])
        cur_tr = best[1]
    return selected


def best_win_exit(prepared, key, selected, split):
    best, best_m = None, None
    for ex in WIN_EXITS:
        m, _, _ = evaluate(prepared, key, selected, ex, split)
        if ok_train(m) and (best_m is None or (m["wr"], m["avg"]) > (best_m["wr"], best_m["avg"])):
            best, best_m = ex, m
    return best


def row_block(label, mt, ms, test_trades, n_total):
    ci = bt.bootstrap_ci(test_trades)
    p = ci[2] if ci else 1.0
    ok = bt.verdict(mt["n"] + ms["n"], ms, p)
    rows = f"{bt.fmt_row(label + '-Tr', mt)}\n{bt.fmt_row(label + '-Te', ms)}"
    return rows, ok, p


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
        bt.tg_send("sendMessage", {"text": "❌ اجرا انجام نشد: داده‌ی کافی دریافت نشد."})
        sys.exit(1)
    h4 = {s: bt.to_h4(df) for s, df in data.items()}
    start = min(df.index[0] for df in data.values())
    end = max(df.index[-1] for df in data.values())
    split = start + (end - start) * bt.SPLIT_FRACTION

    log, blocks = [], []
    for key, title, fn, tf, symbols in bt.STRATEGIES:
        prepared = {}
        for sym in symbols:
            if sym not in data:
                continue
            df = h4[sym] if tf == "h4" else data[sym]
            prepared[sym] = (df, fn(df), build_masks(df, tf))
        mb_tr, mb_te, tb = evaluate(prepared, key, [], BASE_EXIT, split)
        sel = build_confluence(prepared, key, split, log)
        mf_tr, mf_te, tf_ = evaluate(prepared, key, sel, BASE_EXIT, split)
        ex2 = best_win_exit(prepared, key, sel, split)
        pre = [bt.HEADER, bt.fmt_row("Base-Tr", mb_tr), bt.fmt_row("Base-Te", mb_te)]
        lines = []
        rows_f, ok_f, p_f = row_block("F", mf_tr, mf_te, tf_, 0)
        pre += rows_f.split("\n")
        names = " + ".join(FILTERS[f] for f in sel) if sel else "هیچ فیلتری شرایط را نداشت"
        lines.append(f"F) {'✅ قبول' if ok_f else '❌ رد'} | بی‌برتری: {p_f * 100:.0f}٪\nفیلترها: {names}")
        if ex2 and ex2 != BASE_EXIT:
            mx_tr, mx_te, tx = evaluate(prepared, key, sel, ex2, split)
            rows_x, ok_x, p_x = row_block("X", mx_tr, mx_te, tx, 0)
            pre += rows_x.split("\n")
            lines.append(f"X) {'✅ قبول' if ok_x else '❌ رد'} | بی‌برتری: {p_x * 100:.0f}٪\n"
                         f"فیلترها + خروج {ex2[0]}R/{ex2[1]}R (وین‌ریت‌محور)")
        blocks.append(f"<b>{title}</b>\n<pre>" + "\n".join(pre) + "</pre>\n" + "\n".join(lines))
    head = ("<b>گزارش فیلترهای تأیید (کانفلوئنس)</b>\n"
            f"آزمون نهایی از: {split.strftime('%Y-%m-%d')} (در انتخاب فیلتر هیچ نقشی نداشته است)\n"
            f"تعداد فیلتر آزموده‌شده: {len(log)} (حداکثر {MAX_FILTERS} فیلتر برای هر استراتژی)\n"
            "Base = بدون فیلتر، F = با فیلترهای انتخاب‌شده، X = فیلترها + خروج وین‌ریت‌محور.\n"
            f"منبع داده: {', '.join(sources)}\n")
    tail = ("\n⚠️ فیلتر بیشتر یعنی معامله‌ی کمتر و نمونه‌ی کوچک‌تر؛ وین‌ریت روی نمونه‌ی کوچک زود بالا می‌رود ولی "
            "همیشه واقعی نیست. به ستون‌های AvgR، PF و «بی‌برتری» در آزمون (Te) نگاه کنید، نه فقط Win%.")
    report = head + "\n" + "\n\n".join(blocks) + tail
    print(re.sub(r"<[^>]+>", "", report))
    pd.DataFrame(log).to_csv("confluence_log.csv", index=False)
    for part in bt.split_message(report):
        bt.tg_send("sendMessage", {"text": part, "parse_mode": "HTML"})
    with open("confluence_log.csv", "rb") as f:
        bt.tg_send("sendDocument", {"caption": "confluence_log.csv (همه‌ی فیلترهای آزموده‌شده روی آموزش)"}, {"document": f})


if __name__ == "__main__":
    main()
