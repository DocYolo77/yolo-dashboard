"""Independent Martin-Luk-style screens from the pinned Massive CS/ADR history.

No YOLO rank, SMA200 or ADR20 gate is inherited. Potent covers all industries:
the source's selected industry list is unpublished. Fundamentals stay private.
"""
import argparse
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
import os
from pathlib import Path
import sqlite3

from scripts import build_eod_snapshot as eod
from scripts.build_fixed_screeners import read, write_output, export_hover_charts

METHOD = 'martin-massive-v1'
PRESETS = ('premarket', 'leader', 'potent')


def finite(value):
    import math
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def ema(closes, period):
    value = closes[0]
    alpha = 2 / (period + 1)
    for close in closes[1:]:
        value += alpha * (close - value)
    return value if len(closes) >= period else None


def metrics(bars, day):
    """TradingView field definitions: calendar week and 30-calendar-day performance."""
    if not bars or bars[-1]['date'] != day:
        raise ValueError('Stale Martin screener bars')
    current = date.fromisoformat(day)
    close = bars[-1]['c']
    week_start = (current - timedelta(days=current.weekday())).isoformat()
    week = [b for b in bars if b['date'] >= week_start]
    volatility = [b for b in bars if b['date'] > (current-timedelta(days=7)).isoformat()]
    month = [b for b in bars if b['date'] <= (current-timedelta(days=30)).isoformat()]
    closes = [b['c'] for b in bars]
    result = {
        'as_of_date': day, 'close': close,
        'avg_volume_10d': sum(b['v'] for b in bars[-10:])/10 if len(bars) >= 10 else None,
        'turnover_day_usd': close * bars[-1]['v'],
        'turnover_week_usd': close * sum(b['v'] for b in week),
        'volatility_1w_pct': sum((b['h']-b['l'])/abs(b['l'])*100 for b in volatility)/len(volatility),
        'performance_1m_pct': (close/month[-1]['o']-1)*100 if month else None,
        'change_from_open_pct': (close/bars[-1]['o']-1)*100,
        'change_pct': (close/bars[-2]['c']-1)*100 if len(bars)>1 else None,
        'ema21': ema(closes,21), 'ema50': ema(closes,50),
    }
    return result


def qualifies(row, preset, *, require_cap=True):
    above=lambda key, boundary: finite(row.get(key)) and row[key] > boundary
    if require_cap and not above('market_cap_usd',100_000_000):
        return False
    if preset == 'leader':
        return above('avg_volume_10d',500_000) and above('turnover_week_usd',300_000_000)
    common=above('turnover_day_usd',50_000_000) and above('volatility_1w_pct',3.5)
    if preset == 'premarket':
        return common and above('avg_volume_10d',500_000)
    if preset != 'potent':
        raise ValueError('Unknown Martin screener')
    return (common and finite(row.get('ema50')) and row['close'] > row['ema50']
            and finite(row.get('ema21')) and row['close'] >= row['ema21']
            and finite(row.get('change_from_open_pct')) and abs(row['change_from_open_pct']) > .5)


def prepare(store):
    store=Path(store).resolve()
    manifest=read(store/'latest.json'); day=manifest['as_of_date']
    revision=store/'snapshots'/manifest['version']
    if revision.resolve().parent != (store/'snapshots').resolve():
        raise ValueError('Invalid Martin EOD revision')
    source=read(store/manifest['screener'])
    if source['as_of_date'] != day: raise ValueError('Mixed Martin source dates')
    splits=read(revision/'splits.json')['events']
    candidates=[]
    # A read transaction prevents a concurrent ingest from changing raw bars mid-build.
    with closing(sqlite3.connect(store/'market_history.sqlite3')) as db:
        db.execute('BEGIN')
        if db.execute('SELECT MAX(session) FROM sessions').fetchone()[0] != day:
            raise ValueError('Raw history and pinned Martin revision differ')
        for item in source['rows']:
            symbol=item['symbol']
            if not eod.SYMBOL.fullmatch(symbol): raise ValueError('Unsafe Martin ticker')
            chart=read(revision/'charts'/(symbol+'.json'))
            if chart['as_of_date'] != day or chart['symbol'] != symbol:
                raise ValueError('Mixed Martin chart revision')
            bars=chart['bars']
            row=metrics(bars,day)
            # Cheap volume gates avoid reading full histories for illiquid stocks.
            if not (row['turnover_day_usd']>50_000_000 or row['turnover_week_usd']>300_000_000): continue
            raw=db.execute('SELECT session,o,h,l,c,v,vw FROM bars WHERE symbol=? ORDER BY session',(symbol,))
            adjusted=[eod.adjust(r,splits.get(symbol,())) for r in raw]
            full=[dict(zip(('date','o','h','l','c','v','vw'),r)) for r in adjusted]
            row=metrics(full,day)
            row.update({key:item.get(key) for key in ('symbol','name','ema10','ema20','sma50')})
            for n in (10,20):
                row[f'ema{n}_distance_pct']=(row['close']/row[f'ema{n}']-1)*100
            row['near_either_ema']=any(abs(row[f'ema{n}_distance_pct'])<=4 for n in (10,20))
            row['matched_presets']=[p for p in PRESETS if qualifies(row,p,require_cap=False)]
            if row['matched_presets']:
                # Adjusted closes let cached cap follow splits without false cap collapses.
                row['_closes']={b['date']:b['c'] for b in full}
                candidates.append(row)
    if read(store/'latest.json')['version'] != manifest['version']:
        raise ValueError('EOD revision changed during Martin build; retry')
    return manifest,candidates,len(source['rows'])


def cap_for(row, record):
    if not record: return None
    age=(date.fromisoformat(row['as_of_date'])-date.fromisoformat(record['as_of_date'])).days
    previous=row['_closes'].get(record['as_of_date'])
    cap=record.get('market_cap')
    if not 0 <= age <= 45 or not finite(cap) or cap<=0 or not finite(previous) or previous<=0:
        return None
    return cap * row['close']/previous


def refresh_reference(store, manifest, candidates, client, *, max_requests=100):
    """Fetch only price/volume candidates; reuse and rotate dated cap references.

Daily cap is the reported cap scaled by split-adjusted price since its reference
date. Near the $100m boundary, refresh daily. Rotate older records in bounded
batches; absent/expired records are excluded and counted in coverage.
"""
    path=Path(store)/'martin-reference.json'
    cache=read(path) if path.is_file() else {'records':{}}
    records=cache['records']; day=manifest['as_of_date']; pending=[]
    for row in candidates:
        record=records.get(row['symbol']); cap=cap_for(row,record)
        age=(date.fromisoformat(day)-date.fromisoformat(record['as_of_date'])).days if record else 9999
        if record and age==0: continue
        if record and record.get('market_cap') is None and 0<=age<20: continue
        if cap is None or 80_000_000<=cap<=120_000_000 or age>=20:
            pending.append((cap is not None, -age,row['symbol']))
    for _,_,symbol in sorted(pending)[:max_requests]:
        response=client.get('/v3/reference/tickers/'+symbol,date=day)
        result=response.get('results',{})
        records[symbol]={'as_of_date':day,'market_cap':result.get('market_cap'),
                         'sic_code':result.get('sic_code'),'sic_description':result.get('sic_description')}
        write_output(path,cache) # resume a bounded refresh after interruption
    return records


def build(store, prepared=None):
    manifest,candidates,population=prepared or prepare(store)
    path=Path(store)/'martin-reference.json'; records=read(path)['records'] if path.is_file() else {}
    rows=[];missing=[];unreported=[]
    for source in candidates:
        record=records.get(source['symbol']); cap=cap_for(source,record)
        if cap is None:
            (unreported if record and record.get('market_cap') is None else missing).append(source['symbol'])
            continue
        row={k:v for k,v in source.items() if not k.startswith('_')}
        row.update(market_cap_usd=cap,cap_reference_date=record['as_of_date'])
        row['matched_presets']=[p for p in PRESETS if qualifies(row,p)]
        if row['matched_presets']: rows.append(row)
    presets={}
    for preset,key in [('leader','performance_1m_pct'),('potent','change_pct'),('premarket','volatility_1w_pct')]:
        hits=sorted((r for r in rows if preset in r['matched_presets']),
                    key=lambda r:(not finite(r.get(key)),-r[key] if finite(r.get(key)) else 0,r['symbol']))
        presets[preset]={'count':len(hits),'symbols':[r['symbol'] for r in hits]}
    return {'meta':{'methodology_id':METHOD,'as_of_date':manifest['as_of_date'],'eod_version':manifest['version'],
                    'source':'Massive','universe_size':population,'candidate_count':len(candidates),
                    'missing_reference_count':len(missing),'unreported_cap_count':len(unreported),
                    'status':'partial' if missing else 'ready','industry_scope':'all',
                    'market_cap_method':'dated Massive market cap scaled by split-adjusted close; reference <=45 calendar days',
                    'premarket_basis':'previous completed EOD; separate dated early-trading snapshot required'},
            'presets':presets,'rows':rows}


def run(store, output, *, client=None):
    prepared=prepare(store)
    if client is not None: refresh_reference(store,prepared[0],prepared[1],client)
    payload=build(store,prepared)
    export_hover_charts(Path(store),payload,Path(output))
    write_output(Path(output),payload)
    return payload


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path('data/martin_screeners.json'))
    parser.add_argument('--refresh-reference',action='store_true')
    parser.add_argument('--request-delay',type=float,default=12.1)
    args=parser.parse_args()
    client=eod.Massive(os.environ['MASSIVE_API_KEY'],args.request_delay) if args.refresh_reference else None
    payload=run(args.store,args.output,client=client)
    print({k:v['count'] for k,v in payload['presets'].items()})
