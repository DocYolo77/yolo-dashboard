"""Offline reference monitor. Never derive returns from unadjusted ETF bars."""
import argparse
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import sqlite3

if __package__:
    from .etf_universe import load_universe, DEFAULT_CONFIG
    from .build_fixed_screeners import write_output
else:
    from etf_universe import load_universe, DEFAULT_CONFIG
    from build_fixed_screeners import write_output

PERIODS={'1w':5,'1m':21,'3m':63,'6m':126}
MAP_LOOKBACK=5


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def finite(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)


def period_return(prices,sessions,index,length):
    if index<length:
        return None
    window=sessions[index-length:index+1]
    if len(window)!=length+1 or not all(finite(prices.get(day)) and prices[day]>0 for day in window):
        return None
    return round((prices[window[-1]]/prices[window[0]]-1)*100,6)


def map_history(prices,benchmark,sessions):
    """Historical map coordinates use each day's own 21/63-session SPY return."""
    result=[]
    for index in range(max(0,len(sessions)-MAP_LOOKBACK-1),len(sessions)):
        row={'date':sessions[index]}
        for axis,length in [('x',21),('y',63)]:
            own=period_return(prices,sessions,index,length)
            spy=period_return(benchmark,sessions,index,length)
            row[axis]=round(own-spy,6) if own is not None and spy is not None else None
        result.append(row)
    return result


def map_returns(prices,sessions):
    """Return coordinates before subtracting a comparison ETF."""
    return [
        {'date':sessions[index],'x':period_return(prices,sessions,index,21),
         'y':period_return(prices,sessions,index,63)}
        for index in range(max(0,len(sessions)-MAP_LOOKBACK-1),len(sessions))
    ]


def build(store,config_path=DEFAULT_CONFIG):
    config=load_universe(config_path)
    store=store.resolve()
    # One read transaction prevents mixing an in-progress ingest with its manifest.
    with closing(sqlite3.connect((store/'market_history.sqlite3').as_uri()+'?mode=ro',uri=True)) as db:
        db.execute('BEGIN')
        manifest=read(store/'latest.json')
        day,version=manifest['as_of_date'],manifest['version']
        revision=(store/'snapshots'/version).resolve()
        if revision.parent!=(store/'snapshots').resolve():
            raise ValueError('Unsafe snapshot revision')
        if db.execute('SELECT MAX(session) FROM sessions').fetchone()[0]!=day:
            raise ValueError('ETF history store and pinned snapshot differ; retry after ingest')
        sessions=[r[0] for r in db.execute('SELECT session FROM sessions WHERE session<=? ORDER BY session',(day,))]
        symbols=sorted(s for g in config['groups'] for s in [g['primary'],*g['comparisons']])
        products={};histories={}
        extra=store/'reference-charts'/version
        extra_manifest=read(extra/'manifest.json') if (extra/'manifest.json').is_file() else None
        if extra_manifest and (extra_manifest.get('eod_version')!=version or extra_manifest.get('as_of_date')!=day or extra_manifest.get('adjusted') is not True or set(extra_manifest.get('symbols',[]))!=set(symbols)):
            raise ValueError('Invalid reference chart extension')
        for symbol in symbols:
            raw=db.execute('SELECT c FROM bars WHERE symbol=? AND session=?',(symbol,day)).fetchone()
            quote=raw[0] if raw and finite(raw[0]) and raw[0]>0 else None
            row={'symbol':symbol,'as_of_date':day,'close':quote,'returns_pct':{p:None for p in PERIODS},
                 'outperformance_spy_pp':{p:None for p in PERIODS},'history_sessions':0,
                 'history_status':'pending_adjusted_history' if quote is not None else 'missing_quote',
                 'price_basis':'split_adjusted_price_return_no_dividends'}
            path=revision/'charts'/(symbol+'.json')
            if not path.is_file() and extra_manifest:
                path=extra/(symbol+'.json')
            if path.is_file():
                chart=read(path)
                bars=chart.get('bars',[])
                dates=[b['date'] for b in bars]
                if chart.get('symbol')!=symbol or chart.get('as_of_date')!=day or not dates or dates[-1]!=day or dates!=sorted(set(dates)) or any(d>day for d in dates):
                    raise ValueError(f'Mixed or stale reference chart for {symbol}')
                prices={b['date']:b['c'] for b in bars}
                if not all(finite(v) and v>0 for v in prices.values()):
                    raise ValueError(f'Invalid reference prices for {symbol}')
                if quote is None or not math.isclose(quote,prices[day],rel_tol=1e-9,abs_tol=1e-8):
                    raise ValueError(f'ETF quote and adjusted chart disagree for {symbol}')
                row['history_sessions']=len(bars)
                row['history_status']='ready'
                histories[symbol]=prices
                for period,n in PERIODS.items():
                    row['returns_pct'][period]=period_return(prices,sessions,len(sessions)-1,n)
            products[symbol]=row
        for row in products.values():
            for period in PERIODS:
                value,benchmark=row['returns_pct'][period],products['SPY']['returns_pct'][period]
                if value is not None and benchmark is not None:
                    row['outperformance_spy_pp'][period]=round(value-benchmark,6)
            row['map_history']=map_history(histories.get(row['symbol'],{}),histories.get('SPY',{}),sessions)
            row['map_returns']=map_returns(histories.get(row['symbol'],{}),sessions)
    return {'meta':{'as_of_date':day,'eod_version':version,'selection_id':config['selection_id'],
                    'selection_hash':hashlib.sha256(Path(config_path).read_bytes()).hexdigest(),
                    'source':'Massive EOD','product_count':len(products),'group_count':len(config['groups']),
                    'ready_histories':sum(p['history_status']=='ready' for p in products.values()),
                    'map_lookback_sessions':MAP_LOOKBACK,
                    'map_comparison_date':sessions[-MAP_LOOKBACK-1] if len(sessions)>MAP_LOOKBACK else None,
                    'quotes_available':sum(p['close'] is not None for p in products.values()),
                    'method':'Rendite des primären Referenzprodukts; splitbereinigt, ohne Dividenden. Vergleichsprodukte werden separat gezeigt.'},
            'categories':config['categories'],'groups':config['groups'],'products':products}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store',type=Path,required=True)
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--output',type=Path,default=Path('data/etf_monitor.json'))
    args=parser.parse_args()
    payload=build(args.store,args.config)
    write_output(args.output,payload)
    print(json.dumps(payload['meta'],ensure_ascii=False))


if __name__=='__main__':
    main()
