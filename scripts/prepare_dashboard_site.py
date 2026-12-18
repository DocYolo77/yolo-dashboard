"""Assemble a reviewable static website from a validated daily release only."""
import argparse
import math
from pathlib import Path
import re
import shutil

from scripts.build_fixed_screeners import read, write_output
from scripts.eod_checkpoint import ROOT, inside
from scripts.run_daily_dashboard import validate_exports, EXPORTS
from scripts.build_relative_setups import build as build_relative_setups, fetch_fund_assets


def map_charts(store, data, version, day):
    """Emit only public chart fields for the two maps from the pinned revision."""
    monitor=read(data/'etf_monitor.json')
    quotes={}
    for group in read(data/'etf_narratives.json')['groups']:
        product=monitor['products'][group['primary']]
        if all(product['outperformance_spy_pp'].get(h) is not None for h in ('1m','3m')) or group.get('daily_pct') is not None:
            quotes[group['primary']]=product['close']
        if group['category']=='theme' and (group.get('assessment') or {}).get('rs_rank') is not None:
            for member in group['members']:
                if member.get('is_equity') and member.get('daily_pct') is not None:
                    quotes[member['symbol']]=member['close']
    count=0
    for symbol,close in quotes.items():
        if not re.fullmatch(r'[A-Z0-9][A-Z0-9.-]*',symbol):
            raise ValueError('Unsafe map symbol')
        target=data/'screener_charts'/version/(symbol+'.json')
        if target.exists():
            continue
        source=inside(store,f'snapshots/{version}/charts/{symbol}.json')
        if not source.is_file():
            source=inside(store,f'reference-charts/{version}/{symbol}.json')
        chart=read(source)
        bars=chart['bars'][-63:]
        if (chart['symbol']!=symbol or chart['as_of_date']!=day or len(bars)<2 or
                bars[-1]['date']!=day or not math.isclose(bars[-1]['c'],close,rel_tol=1e-8)):
            raise ValueError('Mismatched map chart '+symbol)
        write_output(target,dict(symbol=symbol,as_of_date=day,eod_version=version,
            bars=[{k:b[k] for k in ('date','o','h','l','c','v','ema10','ema20','sma50')} for b in bars]))
        count+=1
    return count


def prepare(store, output):
    store, output = Path(store).resolve(), Path(output).resolve()
    if output.exists() or output.is_relative_to(ROOT) or output.is_relative_to(store):
        raise ValueError('Site package requires a new directory outside the checkout and store')
    pointer = read(store / 'daily-latest.json')
    release = inside(store, pointer['directory'] + '/receipt.json').parent
    if release.parent != store / 'daily-releases':
        raise ValueError('Invalid daily export pointer')
    audit = validate_exports(release / 'data', pointer['as_of_date'])
    if audit['files'] != pointer['files'] or audit['eod_version'] != pointer['eod_version']:
        raise ValueError('Site export checksum mismatch')
    public = {name + '.json' for name in (*EXPORTS, 'snapshot')}
    version = audit['eod_version']
    for name in ('fixed_screeners', 'martin_screeners'):
        for row in read(release / 'data' / (name + '.json'))['rows']:
            if not re.fullmatch(r'[A-Z0-9][A-Z0-9.-]*', row['symbol']):
                raise ValueError('Unsafe public chart symbol')
            public.add(f"screener_charts/{version}/{row['symbol']}.json")
    if set(audit['files']) != public:
        raise ValueError('Unexpected files in the public daily package')
    output.mkdir(parents=True)
    for path in ROOT.glob('*.html'):
        shutil.copyfile(path, output / path.name)
    shutil.copytree(ROOT / 'assets', output / 'assets')
    for name in audit['files']:
        source = (release / 'data' / name).resolve()
        target = (output / 'data' / name).resolve()
        if not source.is_relative_to(release / 'data') or not target.is_relative_to(output / 'data') or source.is_symlink():
            raise ValueError('Unsafe public export path')
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    extra=0
    if (store/'latest.json').is_file():
        day=audit['as_of_date']
        extra=map_charts(store,output/'data',version,day)
        monitor=read(output/'data'/'etf_monitor.json')
        write_output(output/'data'/'relative_setups.json',
                     build_relative_setups(store,monitor,version,day,fund_assets=fetch_fund_assets()))
        extra+=1
    (output / '.nojekyll').touch()
    write_output(output / 'release.json', {'as_of_date': audit['as_of_date'], 'eod_version': audit['eod_version']})
    return {'as_of_date': audit['as_of_date'], 'eod_version': audit['eod_version'], 'data_files': len(audit['files'])+extra}


def write_actions_outputs(path, result):
    with Path(path).open('a', encoding='utf8') as handle:
        handle.write('ready=true\nas_of_date=' + result['as_of_date'] + '\neod_version=' + result['eod_version'] + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--github-output', type=Path, help='Append the validated release identifiers to GITHUB_OUTPUT')
    args = parser.parse_args()
    result = prepare(args.store, args.output)
    if args.github_output:
        write_actions_outputs(args.github_output, result)
    print(result)


if __name__ == '__main__':
    main()
