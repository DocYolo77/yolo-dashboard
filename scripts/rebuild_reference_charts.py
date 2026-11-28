"""Offline, version-pinned reference charts from raw bars and audited splits.

Does not rewrite the immutable Phase-1 revision. The complete split response
must cover all configured references and the full stored interval, including no-event
tickers. It is not acceptable to infer an empty split history from missing data.
"""
import argparse,csv,json,sqlite3
from contextlib import closing
from pathlib import Path
if __package__:
    from .etf_universe import reference_symbols
    from .build_eod_snapshot import adjust,chart_bars
    from .build_fixed_screeners import write_output
else:
    from etf_universe import reference_symbols
    from build_eod_snapshot import adjust,chart_bars
    from build_fixed_screeners import write_output

def build(store,split_file,start,end):
    store=Path(store).resolve();manifest=json.loads((store/'latest.json').read_text())
    if end!=manifest['as_of_date']:raise ValueError('Split coverage must end on pinned session')
    symbols=reference_symbols();events={s:[] for s in symbols}
    for event in csv.DictReader(Path(split_file).read_text().splitlines()):
        if event['ticker'] not in symbols or not start<=event['execution_date']<=end:raise ValueError('Split outside coverage')
        ratio=float(event['split_from'])/float(event['split_to'])
        if ratio<=0:raise ValueError('Invalid split ratio')
        events[event['ticker']].append((event['execution_date'],ratio))
    root=store/'reference-charts'/manifest['version'];root.mkdir(parents=True,exist_ok=True)
    with closing(sqlite3.connect((store/'market_history.sqlite3').as_uri()+'?mode=ro',uri=True)) as db:
        first=db.execute('SELECT MIN(session) FROM sessions').fetchone()[0]
        if first<start:raise ValueError('Split coverage starts after raw history')
        for symbol in sorted(symbols):
            raw=db.execute('SELECT session,o,h,l,c,v,vw FROM bars WHERE symbol=? AND session<=? ORDER BY session',(symbol,end))
            bars=chart_bars([adjust(row,events[symbol]) for row in raw])
            if not bars or bars[-1]['date']!=end:raise ValueError('Incomplete reference history')
            write_output(root/f'{symbol}.json',{'symbol':symbol,'as_of_date':end,'bars':bars})
    write_output(root/'manifest.json',{'eod_version':manifest['version'],'as_of_date':end,'symbols':sorted(symbols),
                 'split_coverage':[start,end],'split_source':'Massive /stocks/v1/splits','adjusted':True})
    return len(symbols)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--store',type=Path,required=True)
    p.add_argument('--splits',type=Path,required=True);p.add_argument('--start',required=True);p.add_argument('--end',required=True)
    a=p.parse_args();print(build(a.store,a.splits,a.start,a.end))
