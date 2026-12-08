"""Dated Massive early-trading changes, separate from the preceding EOD screen.

After the open Massive retains the last early-session change. Regular-session
change/price are never substituted. Missing data and split mismatches are counted.
"""
import argparse
from datetime import datetime, timedelta, timezone
import math
import os
from pathlib import Path
from zoneinfo import ZoneInfo

from scripts.build_eod_snapshot import Massive
from scripts.build_fixed_screeners import read, write_output
from scripts.build_martin_screeners import finite, METHOD


def build(screen, snapshots, now=None):
    import exchange_calendars
    now=now or datetime.now(timezone.utc)
    local=now.astimezone(ZoneInfo('America/New_York')); day=local.date().isoformat()
    calendar=exchange_calendars.get_calendar('XNYS')
    sessions=calendar.sessions_in_range(local.date()-timedelta(days=14),local.date())
    previous=[s.date().isoformat() for s in sessions if s.date()<local.date()]
    is_session=any(s.date()==local.date() for s in sessions)
    valid_basis=is_session and bool(previous) and screen['meta']['as_of_date']==previous[-1]
    phase='completed' if (local.hour,local.minute)>=(9,30) else 'premarket'
    if local.hour<4: valid_basis=False
    symbols=set(screen['presets']['premarket']['symbols'])
    source={r['symbol']:r for r in screen['rows'] if r['symbol'] in symbols}
    rows=[]; seen=set(); mismatches=0
    for snap in snapshots:
        ticker=snap.get('ticker')
        if ticker not in source: continue
        if ticker in seen: raise ValueError('Duplicate premarket snapshot')
        seen.add(ticker)
        session=snap.get('session') or {}
        previous_close=session.get('previous_close'); change=session.get('early_trading_change')
        pct=session.get('early_trading_change_percent'); stamp=session.get('last_updated')
        if not valid_basis or not all(finite(v) for v in (previous_close,change,pct,stamp)) or previous_close<=0: continue
        stamp_day=datetime.fromtimestamp(stamp/1e9,timezone.utc).astimezone(ZoneInfo('America/New_York')).date().isoformat()
        if stamp_day != day: continue
        base=source[ticker]
        if not math.isclose(previous_close,base['close'],abs_tol=.015,rel_tol=.0001):
            mismatches+=1; continue
        price=previous_close+change
        if price<=0 or not math.isclose(change/previous_close*100,pct,abs_tol=.03): continue
        rows.append({'symbol':ticker,'premarket_price':price,'premarket_change_pct':pct,
                     'snapshot_updated_at':datetime.fromtimestamp(stamp/1e9,timezone.utc).isoformat(),
                     'timeframe':(snap.get('last_trade') or {}).get('timeframe','DELAYED')})
    rows.sort(key=lambda r:(-r['premarket_change_pct'],r['symbol']))
    return {'meta':{'methodology_id':METHOD,'as_of_date':day,'basis_as_of_date':screen['meta']['as_of_date'],
                    'eod_version':screen['meta']['eod_version'],'fetched_at':now.isoformat(),'phase':phase,
                    'status':'ready' if valid_basis and rows else 'unavailable','source':'Massive early trading',
                    'candidate_count':len(symbols),'available_count':len(rows),
                    'missing_count':len(symbols)-len(rows),'previous_close_mismatches':mismatches,
                    'delayed':True},'rows':rows}


def refresh(screen, client, now=None):
    symbols=screen['presets']['premarket']['symbols']; snapshots=[]
    for start in range(0,len(symbols),200):
        snapshots.extend(client.pages('/v3/snapshot',**{'ticker.any_of':','.join(symbols[start:start+200]),'limit':250}))
    return build(screen,snapshots,now)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store',type=Path,help='Read the validated daily package; write a separate private premarket export')
    parser.add_argument('--input',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--request-delay',type=float,default=12.1)
    args=parser.parse_args()
    if args.store:
        store=args.store.resolve(); pointer=read(store/'daily-latest.json')
        directory=(store/pointer['directory']).resolve()
        if directory.parent!=(store/'daily-releases').resolve():raise ValueError('Invalid daily export pointer')
        args.input=directory/'data/martin_screeners.json'
        args.output=store/'martin-premarket.json'
    if not args.input or not args.output:parser.error('Use --store or both --input and --output')
    result=refresh(read(args.input),Massive(os.environ['MASSIVE_API_KEY'],args.request_delay))
    write_output(args.output,result)
    print(result['meta'])
