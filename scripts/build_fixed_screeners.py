"""Four fixed EOD screeners and a deduplicated union from one private snapshot.

Offline: this builder never requests a key or calls a market-data API.
RS ranks use the full snapshot's CS/ADR population with valid horizon returns.
The separate SPY test compares unadjusted-for-dividends price performance.
"""
import argparse
import json
import math
import os
from pathlib import Path
from uuid import uuid4

if __package__:
    from .fixed_screener_rules import finite, passes_common_rules, with_ema_flags, combine_presets
else:
    from fixed_screener_rules import finite, passes_common_rules, with_ema_flags, combine_presets

HORIZONS = {"1w": ("1 Woche", 5), "1m": ("1 Monat", 21), "3m": ("3 Monate", 63), "6m": ("6 Monate", 126)}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def percentile_ranks(values):
    # Existing rank convention: position / population * 100, one decimal;
    # alphabetical ticker order breaks equal-return ties deterministically.
    ordered = sorted(((symbol, value) for symbol, value in values.items() if finite(value)),
                     key=lambda item: (item[1], item[0]))
    return {symbol: round((i + 1) / len(ordered) * 100, 1) for i, (symbol, _) in enumerate(ordered)}


def atr_extension(bars, close, sma50):
    if len(bars) < 15 or not finite(sma50) or sma50 <= 0:
        return None
    tail = bars[-15:]
    if any(not all(finite(bar.get(k)) for k in ("h", "l", "c")) for bar in tail):
        return None
    ranges = [max(b["h"]-b["l"], abs(b["h"]-a["c"]), abs(b["l"]-a["c"])) for a,b in zip(tail,tail[1:])]
    atr = sum(ranges) / 14
    atr_pct = round(atr / close * 100, 3) if close > 0 else 0
    return round(((close-sma50) / sma50 * 100) / atr_pct, 2) if atr_pct > 0 else None


def build(store):
    store = store.resolve()
    manifest = read(store / "latest.json")  # Pin a single immutable revision.
    day, version = manifest["as_of_date"], manifest["version"]
    revision = (store / "snapshots" / version).resolve()
    if not revision.is_relative_to(store / "snapshots"):
        raise ValueError("Invalid EOD revision path")

    def pinned(relative):
        path = (store / relative).resolve()
        if not path.is_relative_to(revision):
            raise ValueError("Mixed snapshot revisions")
        payload = read(path)
        if payload.get("as_of_date") != day:
            raise ValueError("Mixed session dates")
        return payload

    universe = pinned(manifest["screener"])["rows"]
    spy = pinned(manifest["charts"] + "SPY.json")
    bars = spy.get("bars", [])
    if spy.get("symbol") != "SPY" or len(bars) < 127 or bars[-1]["date"] != day:
        raise ValueError("SPY history is incomplete or stale")
    spy_returns = {}
    for horizon, (_, sessions) in HORIZONS.items():
        prices = [bars[-sessions-1].get("c"), bars[-1].get("c")]
        if not all(finite(p) and p > 0 for p in prices):
            raise ValueError("Invalid SPY price")
        spy_returns[horizon] = (prices[1] / prices[0] - 1) * 100
    symbols = [row["symbol"] for row in universe]
    if len(symbols) != len(set(symbols)):
        raise ValueError("Duplicate source symbol")
    ranks, population = {}, {}
    for horizon, (_, sessions) in HORIZONS.items():
        ranks[horizon] = percentile_ranks({r["symbol"]:r.get(f"return_{sessions}d_pct") for r in universe})
        population[horizon] = len(ranks[horizon])
    candidates = []
    for source in universe:
        # Cheap gates precede reading the individual chart; zero extra requests.
        row = with_ema_flags({**source, "as_of_date":day, "atr_extension":0})
        if not passes_common_rules(row):
            continue
        symbol = source["symbol"]
        if not symbol or any(c not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-" for c in symbol):
            raise ValueError("Unsafe ticker in EOD universe")
        chart = pinned(manifest["charts"] + symbol + ".json")
        candles = chart.get("bars", [])
        if chart.get("symbol") != symbol or not candles or candles[-1].get("date") != day:
            raise ValueError(f"Stale chart for {symbol}")
        last = candles[-1]
        if any(not finite(last.get(k)) or not math.isclose(last[k],source[field],abs_tol=1e-8,rel_tol=1e-10)
               for k,field in (("c","close"),("ema10","ema10"),("ema20","ema20"),("sma50","sma50"),("sma200","sma200"))):
            raise ValueError(f"Chart and screener disagree for {symbol}")
        row["atr_extension"] = atr_extension(candles,row["close"],row["sma50"])
        if not passes_common_rules(row):
            continue
        row["rs_rank"] = {h:ranks[h].get(symbol) for h in HORIZONS}
        row["returns_pct"] = {h:source.get(f"return_{n}d_pct") for h,(_,n) in HORIZONS.items()}
        row["outperformance_spy_pp"] = {
            h:round(row["returns_pct"][h]-spy_returns[h],6) if finite(row["returns_pct"][h]) else None for h in HORIZONS}
        candidates.append(row)
    presets = {}
    for horizon in HORIZONS:
        hits = [r for r in candidates if finite(r['rs_rank'][horizon]) and r['rs_rank'][horizon] > 85
                and finite(r['outperformance_spy_pp'][horizon]) and r['outperformance_spy_pp'][horizon] > 0]
        hits.sort(key=lambda r:(-r['rs_rank'][horizon],r['symbol']))
        presets[horizon] = hits
    combined = combine_presets(presets)
    return {
        "meta": {"as_of_date":day,"eod_version":version,"benchmark":"SPY","universe_size":len(universe),
                 "rs_population_by_horizon":population,"rs_rule":"rank > 85 and stock return > SPY return",
                 "rs_tie_rule":"equal returns ordered by ticker, canonical position percentile",
                 "ema_proximity_pct":4,"ema_is_optional":True,
                 "common_filters":{"above_sma50":True,"above_sma200":True,"adtv20_usd_min":10_000_000,"adr20_gt":4,"atr_extension_lt":5},
                 "spy_returns_pct":{h:round(v,6) for h,v in spy_returns.items()}},
        "presets": {h:{"name":name,"sessions":n,"count":len(presets[h]),"symbols":[r['symbol'] for r in presets[h]]}
                    for h,(name,n) in HORIZONS.items()},
        "union": {"name":"Alle kombiniert","count":len(combined),"symbols":[r['symbol'] for r in combined]},
        "rows": combined,
    }


def write_output(path, payload):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_name('.'+path.name+'.'+uuid4().hex+'.tmp')
    try:
        temporary.write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n',encoding='utf-8')
        os.replace(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)


def export_hover_charts(store, payload, output):
    """Export only screener hits, pinned to the same immutable EOD revision."""
    meta = payload['meta']
    root = (store.resolve() / 'snapshots').resolve()
    revision = (root / meta['eod_version']).resolve()
    if revision.parent != root:
        raise ValueError('Invalid chart revision')
    exported = []
    for row in payload['rows']:
        symbol = row['symbol']
        if not symbol or any(c not in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-' for c in symbol):
            raise ValueError('Unsafe chart ticker')
        source = read(revision / 'charts' / (symbol + '.json'))
        bars = source.get('bars', [])[-126:]
        if source.get('symbol') != symbol or source.get('as_of_date') != meta['as_of_date'] or len(bars) < 2 or bars[-1]['date'] != meta['as_of_date']:
            raise ValueError('Stale hover chart')
        for key, field in [('c','close'),('ema10','ema10'),('ema20','ema20'),('sma50','sma50')]:
            a,b=bars[-1][key],row[field]
            if not (a is None and b is None) and (not finite(a) or not finite(b) or not math.isclose(a,b,abs_tol=1e-8,rel_tol=1e-10)):
                raise ValueError('Hover chart differs from screener')
        exported.append((symbol, {'symbol':symbol, 'as_of_date':meta['as_of_date'],
                                  'eod_version':meta['eod_version'],
                                  'bars':[{k:b[k] for k in ('date','o','h','l','c','v','ema10','ema20','sma50')} for b in bars]}))
    destination = output.parent / 'screener_charts' / meta['eod_version']
    for symbol, chart in exported:
        write_output(destination / (symbol + '.json'), chart)
    meta['hover_chart_sessions'] = 126
    meta['hover_chart_format'] = 1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path('data/fixed_screeners.json'))
    args=parser.parse_args()
    payload=build(args.store)
    if __package__:
        from .momentum_followthrough import archive
    else:
        from momentum_followthrough import archive
    archive(args.store,payload)
    export_hover_charts(args.store,payload,args.output)
    write_output(args.output,payload)
    print(json.dumps({'as_of_date':payload['meta']['as_of_date'],'counts':{h:p['count'] for h,p in payload['presets'].items()},'union':payload['union']['count']}))


if __name__=='__main__':
    main()
