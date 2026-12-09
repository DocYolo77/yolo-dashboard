"""Incremental EOD + fixed screeners on a runner with a private persistent store.

Never silently performs a cold import. An existing Phase-1 store must be seeded
on the runner first. This command does not publish a site or push repository data.
"""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3

if __package__:
    from . import build_eod_snapshot as eod
    from .build_fixed_screeners import build as build_screeners, read, write_output, export_hover_charts
else:
    import build_eod_snapshot as eod
    from build_fixed_screeners import build as build_screeners, read, write_output, export_hover_charts


def prune_snapshots(store, keep):
    """Optional retention of generated exports only; protect latest + fallback."""
    if keep < 2:
        raise ValueError('Keep at least the latest snapshot and one fallback')
    store=store.resolve()
    snapshots=(store/'snapshots').resolve()
    if snapshots.parent!=store or not snapshots.is_relative_to(store):
        raise ValueError('Snapshot root must remain inside the private store')
    removed=[]
    with closing(sqlite3.connect(store/'run_lock.sqlite3',timeout=5)) as lock:
        with lock:
            lock.execute('BEGIN IMMEDIATE')
            current=read(store/'latest.json')['version']
            current_path=(snapshots/current).resolve()
            if current_path.parent!=snapshots or not current_path.is_dir() or (snapshots/current).is_symlink():
                raise ValueError('Current snapshot must exist before pruning older exports')
            revisions=[p for p in snapshots.iterdir() if p.is_dir() and not p.is_symlink()
                       and re.fullmatch(r'\d{4}-\d{2}-\d{2}-[a-f0-9]{32}',p.name)]
            others=sorted((p for p in revisions if p.name!=current),key=lambda p:(p.stat().st_mtime,p.name),reverse=True)
            for path in others[keep-1:]:
                resolved=path.resolve()
                if resolved.parent!=snapshots or not resolved.is_relative_to(snapshots) or resolved.name==current:
                    raise ValueError('Unsafe snapshot retention target')
                shutil.rmtree(resolved)
                removed.append(path.name)
    return removed


def run(store, output, *, now=None, slot='evening', delay=12.1, keep_versions=None, etf_output=None, refresh_holdings=False, nasdaq_output=None):
    store=store.resolve()
    checkout=Path(__file__).resolve().parents[1]
    if store.is_relative_to(checkout):
        raise ValueError('The persistent EOD store must stay outside the checkout')
    if not (store/'market_history.sqlite3').is_file() or not (store/'latest.json').is_file():
        raise ValueError('Existing private EOD store missing; seed the completed Phase-1 store first. No cold import started.')
    import exchange_calendars
    dates=eod.select_sessions(exchange_calendars.get_calendar('XNYS'),now or datetime.now(timezone.utc),slot)
    manifest=read(store/'latest.json')
    def export_diagnostics(payload):
        if __package__:
            from .momentum_followthrough import archive
            from .build_market_diagnostics import build as build_diagnostics
            from .build_market_overview import build as build_overview
        else:
            from momentum_followthrough import archive
            from build_market_diagnostics import build as build_diagnostics
            from build_market_overview import build as build_overview
        archive(store,payload,now)
        if etf_output is not None and nasdaq_output is not None:
            diagnostics=build_diagnostics(store,payload,now)
            overview=build_overview(checkout/'data',store,narratives_payload=narratives,diagnostics_payload=diagnostics)
            write_output(etf_output.parent/'market_diagnostics.json',diagnostics)
            write_output(etf_output.parent/'market_overview.json',overview)
    if manifest['as_of_date']>dates[-1]:
        raise ValueError('Refusing to roll back the existing EOD session')
    if manifest['as_of_date']<dates[-1]:
        key=os.environ.get('MASSIVE_API_KEY')
        if not key:
            raise ValueError('MASSIVE_API_KEY is required for an incremental update')
        eod.build(store,eod.Massive(key,delay),dates)
        manifest=read(store/'latest.json')
    if nasdaq_output is not None:
        if __package__:
            from .build_nasdaq_breadth import build as build_breadth
        else:
            from build_nasdaq_breadth import build as build_breadth
        target=store/'nasdaq-breadth'/manifest['version']/'nasdaq_breadth.json'
        if not target.is_file():
            breadth,history,coverage=build_breadth(store)
            write_output(target,breadth)
            history.join(coverage.add_prefix('coverage_')).to_csv(target.parent/'history.csv',index_label='date')
        breadth=read(target)
        if breadth['meta']['as_of_date']!=manifest['as_of_date'] or breadth['meta']['eod_version']!=manifest['version']:
            raise ValueError('Mixed nightly Nasdaq breadth revision')
        write_output(nasdaq_output,breadth)
    if etf_output is not None:
        if __package__:
            from .build_etf_monitor import build as build_etf_monitor
        else:
            from build_etf_monitor import build as build_etf_monitor
        if refresh_holdings:
            if __package__:
                from .refresh_etf_holdings import refresh
            else:
                from refresh_etf_holdings import refresh
            refresh(store)
        if __package__:
            from .build_etf_narratives import build as build_etf_narratives
        else:
            from build_etf_narratives import build as build_etf_narratives
        monitor=build_etf_monitor(store)
        narratives=build_etf_narratives(store,monitor)
        write_output(etf_output,monitor)
        write_output(etf_output.parent/'etf_narratives.json',narratives)
    if output.is_file():
        previous=read(output)
        if previous.get('meta',{}).get('eod_version')==manifest['version']:
            export_hover_charts(store,previous,output)
            write_output(output,previous)
            export_diagnostics(previous)
            if keep_versions is not None:
                prune_snapshots(store,keep_versions)
            return {'status':'already_current','as_of_date':manifest['as_of_date']}
    payload=build_screeners(store)
    export_hover_charts(store,payload,output)
    write_output(output,payload)
    export_diagnostics(payload)
    if keep_versions is not None:
        prune_snapshots(store,keep_versions)
    return {'status':'built','as_of_date':payload['meta']['as_of_date'],
            'counts':{h:p['count'] for h,p in payload['presets'].items()},'union':payload['union']['count']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--etf-output',type=Path,help='Also export the configured reference products privately')
    parser.add_argument('--nasdaq-output',type=Path,help='Also rebuild all Nasdaq breadth indicators privately')
    parser.add_argument('--refresh-holdings',action='store_true',help='Refresh separately attributed ETFIQ holdings before the ETF export')
    parser.add_argument('--slot',choices=['evening','next-morning'],default='evening')
    parser.add_argument('--request-delay',type=float,default=12.1)
    parser.add_argument('--keep-versions',type=int,help='Opt-in cleanup of generated exports; minimum 2. Raw SQLite history is never removed.')
    args=parser.parse_args()
    if not math.isfinite(args.request_delay) or args.request_delay<0:
        parser.error('--request-delay must be finite and nonnegative')
    if args.keep_versions is not None and args.keep_versions<2:
        parser.error('--keep-versions must be at least 2')
    try:
        print(json.dumps(run(args.store,args.output,slot=args.slot,delay=args.request_delay,keep_versions=args.keep_versions,etf_output=args.etf_output,refresh_holdings=args.refresh_holdings,nasdaq_output=args.nasdaq_output)))
    except (ValueError,OSError,eod.DataError) as error:
        parser.exit(1,f'Nightly screener failed: {error}\n')


if __name__=='__main__':
    main()
