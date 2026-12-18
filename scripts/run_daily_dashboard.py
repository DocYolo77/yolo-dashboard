"""Build and validate a complete daily export, then atomically switch its pointer.

No website deployment, repository push, or raw-store upload is performed here.
The seeded private store must live on persistent storage outside the checkout.
"""
import argparse
from contextlib import closing
from datetime import date, datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
from uuid import uuid4

from scripts.market_diagnostics import CONFIG as DIAGNOSTIC_CONFIG
from scripts import build_eod_snapshot as eod
from scripts.run_nightly_screeners import run as run_screeners
from scripts.build_fixed_screeners import read, write_output
from scripts.build_etf_monitor import build as build_monitor
from scripts.build_etf_narratives import build as build_narratives
from scripts.build_market_overview import build as build_overview, validate_active_breadth
from scripts.refresh_market_context import refresh as refresh_context
from scripts.etf_market_regime import CONFIG as REGIME_CONFIG
from scripts.build_martin_screeners import run as run_martin, METHOD as MARTIN_METHOD, PRESETS as MARTIN_PRESETS, qualifies


EXPORTS=('market_overview','market_diagnostics','etf_monitor','etf_narratives','fixed_screeners','nasdaq_breadth','martin_screeners')
EXPORT_SCHEMA_VERSION=2


def validate_context(context, expected):
    json.dumps(context,allow_nan=False)
    vix=context.get('vix') or [{}]
    if vix[0].get('as_of_date')!=expected or not isinstance(vix[0].get('price'),(int,float)) or vix[0]['price']<=0:
        raise ValueError('VIX context is missing or stale')
    if not any(row.get('price') is not None for key in ('futures','europe','global','crypto','commodities') for row in context.get(key,[])):
        raise ValueError('Global market context unavailable')


def validate_exports(directory, expected):
    directory=Path(directory)
    if date.fromisoformat(expected).isoformat()!=expected:
        raise ValueError('Expected session must be an ISO date')
    payloads={name:read(directory/(name+'.json')) for name in EXPORTS}
    version=payloads['market_overview']['meta']['eod_version']
    if not re.fullmatch(re.escape(expected)+r'-[a-f0-9]{32}',version):
        raise ValueError('Invalid daily export revision')
    for name,payload in payloads.items():
        if payload['meta']['as_of_date']!=expected or payload['meta']['eod_version']!=version:
            raise ValueError('Mixed or stale daily export: '+name)
        # Reject NaN/Infinity even if a permissive JSON reader accepted them.
        json.dumps(payload,allow_nan=False)
    overview=payloads['market_overview'];screen=payloads['fixed_screeners'];monitor=payloads['etf_monitor']
    validate_active_breadth(payloads['nasdaq_breadth'],expected,version)
    last=overview['qqq_chart']['bars'][-1]
    if (overview['health']['as_of_date']!=expected or overview['benchmarks']['QQQ']['date']!=expected
            or last['date']!=expected or not (last['c']==overview['benchmarks']['QQQ']['c']
                ==overview['health']['price_structure']['close']==payloads['market_diagnostics']['qqq']['close'])
            or overview['diagnostics']!=payloads['market_diagnostics']
            or overview['nasdaq']!=payloads['nasdaq_breadth']):
        raise ValueError('QQQ chart and scores disagree')
    products=monitor['products']
    if (monitor['meta']['quotes_available']!=monitor['meta']['product_count']
            or monitor['meta']['selection_hash']!=payloads['etf_narratives']['meta']['selection_hash']
            or len(products)!=monitor['meta']['product_count']
            or any(p['as_of_date']!=expected or not isinstance(p.get('close'),(int,float))
                   or not math.isfinite(p['close']) or p['close']<=0 for p in products.values())):
        raise ValueError('Incomplete ETF quotes')
    rows={r['symbol']:r for r in screen['rows']}
    union=screen['union']['symbols']
    if len(rows)!=len(screen['rows']) or len(union)!=len(set(union)) or set(rows)!=set(union) or screen['union']['count']!=len(union):
        raise ValueError('Screener union is inconsistent')
    selected=set()
    for preset in screen['presets'].values():
        if preset['count']!=len(preset['symbols']) or len(preset['symbols'])!=len(set(preset['symbols'])):
            raise ValueError('Screener preset count is inconsistent')
        selected.update(preset['symbols'])
    if selected!=set(union):raise ValueError('Screener presets differ from combined list')
    for symbol,row in rows.items():
        if not eod.SYMBOL.fullmatch(symbol):raise ValueError('Unsafe hover-chart symbol')
        chart=read(directory/'screener_charts'/version/(symbol+'.json'))
        json.dumps(chart,allow_nan=False)
        if (row['as_of_date']!=expected or chart['as_of_date']!=expected or chart['eod_version']!=version
                or chart['symbol']!=symbol or chart['bars'][-1]['date']!=expected
                or any(chart['bars'][-1][k]!=row[field] for k,field in
                       (('c','close'),('ema10','ema10'),('ema20','ema20'),('sma50','sma50')))):
            raise ValueError('Hover chart differs from result: '+symbol)
    martin=payloads['martin_screeners']
    if martin['meta'].get('methodology_id')!=MARTIN_METHOD:
        raise ValueError('Unknown Martin screener methodology')
    martin_rows={r['symbol']:r for r in martin['rows']}
    if len(martin_rows)!=len(martin['rows']):raise ValueError('Duplicate Martin ticker')
    if set(martin['presets'])!=set(MARTIN_PRESETS):raise ValueError('Unexpected Martin screener presets')
    included=set()
    for preset in MARTIN_PRESETS:
        group=martin['presets'][preset];symbols=group['symbols']
        expected_symbols={s for s,r in martin_rows.items() if qualifies(r,preset)}
        if group['count']!=len(symbols) or len(symbols)!=len(set(symbols)) or set(symbols)!=expected_symbols:
            raise ValueError('Inconsistent Martin screener preset: '+preset)
        included.update(symbols)
    if included!=set(martin_rows):raise ValueError('Unmatched Martin rows')
    for symbol,row in martin_rows.items():
        if not eod.SYMBOL.fullmatch(symbol):raise ValueError('Unsafe Martin ticker')
        chart=read(directory/'screener_charts'/version/(symbol+'.json'))
        if (row['as_of_date']!=expected or chart['as_of_date']!=expected or chart['eod_version']!=version
                or chart['symbol']!=symbol or chart['bars'][-1]['date']!=expected
                or any(chart['bars'][-1][k]!=row[field] for k,field in
                       (('c','close'),('ema10','ema10'),('ema20','ema20'),('sma50','sma50')))):
            raise ValueError('Martin chart differs from result: '+symbol)
    context=read(directory/'snapshot.json')
    validate_context(context,expected)
    if overview['meta']['snapshot_updated_at']!=context['meta']['updated_at']:
        raise ValueError('Overview has stale market context')
    files={p.relative_to(directory).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
           for p in directory.rglob('*.json')}
    return {'as_of_date':expected,'eod_version':version,'regime_methodology_id':overview['regime']['methodology_id'],
            'martin_methodology_id':MARTIN_METHOD,'martin_counts':{k:v['count'] for k,v in martin['presets'].items()},'qqq_close':last['c'],
            'screener_counts':{k:v['count'] for k,v in screen['presets'].items()},
            'unique_hits':len(union),'etf_quotes':monitor['meta']['quotes_available'],
            'context_warnings':context.get('meta',{}).get('failures',[]),'files':files}


def run(store, now=None, force=False):
    import exchange_calendars
    now=now or datetime.now(timezone.utc);store=Path(store).resolve()
    checkout=Path(__file__).resolve().parents[1]
    if store.is_relative_to(checkout):raise ValueError('Private store must stay outside the checkout')
    if not (store/'latest.json').is_file() or not (store/'market_history.sqlite3').is_file():
        raise ValueError('Seed the existing private EOD store first; no cold import will run')
    staging_root=(store/'daily-staging').resolve()
    release_root=(store/'daily-releases').resolve()
    if staging_root.parent!=store or release_root.parent!=store:
        raise ValueError('Daily exports must remain inside the private store')
    target=eod.select_sessions(exchange_calendars.get_calendar('XNYS'),now,'evening')[-1]
    pointer=store/'daily-latest.json'
    with closing(sqlite3.connect(store/'daily-export-lock.sqlite3',timeout=5)) as lock:
        with lock:
            lock.execute('BEGIN IMMEDIATE')
            current=read(pointer) if pointer.is_file() else None
            manifest=read(store/'latest.json')
            cached_data=None
            if (not force and current and current['as_of_date']==target and current['eod_version']==manifest['version']
                    and current.get('regime_methodology_id')==read(REGIME_CONFIG)['methodology_id']
                    and current.get('diagnostic_methodology_id')==read(DIAGNOSTIC_CONFIG)['methodology_id']
                    and current.get('martin_methodology_id')==MARTIN_METHOD):
                previous=(store/current['directory']).resolve()
                if previous.parent!=release_root:raise ValueError('Invalid daily export pointer')
                audit=validate_exports(previous/'data',target)
                if audit['files']!=current['files']:raise ValueError('Daily export checksum mismatch')
                if current.get('export_schema_version')==EXPORT_SCHEMA_VERSION:
                    return {'status':'already_current','as_of_date':target,'directory':str(previous)}
                cached_data=previous/'data'
            stage=staging_root/uuid4().hex;data=stage/'data'
            data.mkdir(parents=True)
            try:
                if cached_data is None:
                    context=refresh_context(now.astimezone(timezone.utc).date().isoformat(),us_session=target)
                    validate_context(context,target)
                    write_output(data/'snapshot.json',context)
                    run_screeners(store,data/'fixed_screeners.json',now=now,etf_output=data/'etf_monitor.json',nasdaq_output=data/'nasdaq_breadth.json',refresh_holdings=True)
                    client=eod.Massive(os.environ['MASSIVE_API_KEY'],12.1) if os.environ.get('MASSIVE_API_KEY') else None
                    run_martin(store,data/'martin_screeners.json',client=client)
                else:
                    # The ETF export shape changed. All other validated same-session artifacts can be reused.
                    shutil.copytree(cached_data,data,dirs_exist_ok=True)
                    monitor=build_monitor(store)
                    narratives=build_narratives(store,monitor)
                    write_output(data/'etf_monitor.json',monitor)
                    write_output(data/'etf_narratives.json',narratives)
                write_output(data/'market_overview.json',build_overview(data,store))
                audit=validate_exports(data,target)
                receipt={**audit,'export_schema_version':EXPORT_SCHEMA_VERSION,'diagnostic_methodology_id':read(DIAGNOSTIC_CONFIG)['methodology_id'],'started_at':now.isoformat(),'completed_at':datetime.now(timezone.utc).isoformat(),
                         'status':'validated','deployment_performed':False}
                write_output(stage/'receipt.json',receipt)
                destination=release_root/(target+'-'+uuid4().hex)
                destination.parent.mkdir(exist_ok=True)
                stage.replace(destination)
                write_output(pointer,{**receipt,'directory':destination.relative_to(store).as_posix()})
                return {**receipt,'status':'built','directory':str(destination)}
            finally:
                # Only this invocation's generated staging directory is removable.
                resolved=stage.resolve()
                if stage.exists() and not stage.is_symlink() and resolved.parent==staging_root and resolved.is_relative_to(store):
                    shutil.rmtree(resolved)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store',type=Path)
    parser.add_argument('--force',action='store_true')
    parser.add_argument('--validate-only',type=Path,help='Validate an existing data folder without fetching or publishing')
    parser.add_argument('--expected-session',help='Required for offline validation')
    args=parser.parse_args()
    try:
        if args.validate_only:
            if not args.expected_session:parser.error('--expected-session is required with --validate-only')
            result={'status':'validated',**validate_exports(args.validate_only,args.expected_session)}
        else:
            if not args.store:parser.error('--store is required for a daily build')
            result=run(args.store,force=args.force)
        # Checksums remain in the private receipt, not in the workflow log.
        print(json.dumps({k:v for k,v in result.items() if k!='files'},ensure_ascii=False))
    except (ValueError,OSError,KeyError,IndexError,sqlite3.Error,eod.DataError) as error:
        parser.exit(1,f'Daily dashboard failed: {error}\n')


if __name__=='__main__':main()
