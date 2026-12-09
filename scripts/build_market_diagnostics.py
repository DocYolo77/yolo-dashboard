"""Build version-pinned descriptive market diagnostics and archive actual hits."""
import argparse
import json
from pathlib import Path

if __package__:
    from .build_fixed_screeners import build as build_screeners,read,write_output
    from .etf_universe import load_universe
    from .momentum_followthrough import archive,evaluate
    from .market_diagnostics import build as diagnose
    from .build_market_overview import validate_active_breadth
else:
    from build_fixed_screeners import build as build_screeners,read,write_output
    from etf_universe import load_universe
    from momentum_followthrough import archive,evaluate
    from market_diagnostics import build as diagnose
    from build_market_overview import validate_active_breadth


def build(store,payload=None,now=None):
    store=Path(store).resolve();manifest=read(store/'latest.json')
    day,version=manifest['as_of_date'],manifest['version']
    revision=(store/'snapshots'/version).resolve()
    if revision.parent!=store/'snapshots':raise ValueError('Invalid diagnostic revision')
    payload=payload or build_screeners(store)
    if payload['meta']['as_of_date']!=day or payload['meta']['eod_version']!=version:raise ValueError('Mixed diagnostic screener revision')
    archive(store,payload,now)
    def chart(symbol):
        if not symbol or any(c not in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-' for c in symbol):raise ValueError('Unsafe diagnostic symbol')
        path=revision/'charts'/(symbol+'.json')
        if not path.is_file():path=store/'reference-charts'/version/(symbol+'.json')
        value=read(path) if path.is_file() else None
        if value and value.get('as_of_date')!=day:raise ValueError('Mixed diagnostic chart session')
        return value
    calendar=[b['date'] for b in chart('SPY')['bars']]
    momentum=evaluate(store,payload,chart,calendar)
    breadth=read(store/'nasdaq-breadth'/version/'nasdaq_breadth.json')
    validate_active_breadth(breadth,day,version)
    return diagnose(day,version,breadth,load_universe()['groups'],chart,calendar,momentum)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path('data/market_diagnostics.json'))
    args=parser.parse_args();result=build(args.store);write_output(args.output,result)
    print(json.dumps({'date':result['meta']['as_of_date'],'regime':result['regime']['state'],'momentum':result['momentum']['status']}))
