"""Refresh dated ETF books from ETFIQ, explicitly attributed to the issuer.

This is a separate, public holdings source, not part of a Massive subscription.
Raw books stay in the private EOD store. No legacy taxonomy is consulted.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
from urllib.request import Request, urlopen

if __package__:
    from .etf_universe import load_universe
    from .build_fixed_screeners import write_output
else:
    from etf_universe import load_universe
    from build_fixed_screeners import write_output


def refresh(store,symbols=None):
    root=Path(store)/'holdings-source';root.mkdir(parents=True,exist_ok=True)
    allowed={g['primary'] for g in load_universe()['groups'] if g['category'] in ('theme','sector')}
    if symbols is not None and not set(symbols)<=allowed:raise ValueError('Requested holdings outside the configured equity ETF groups')
    symbols=sorted(allowed if symbols is None else set(symbols))
    def fetch(symbol):
        url=f'https://etfiq.com/data/books/{symbol.lower()}.json'
        try:
            with urlopen(Request(url,headers={'User-Agent':'YOLO-Dashboard-local-research/1.0'}),timeout=35) as response:
                book=json.load(response)
            if book.get('t')!=symbol or not book.get('asOf') or not isinstance(book.get('h'),list):
                raise ValueError('Unexpected holdings schema')
            record={'downloaded_at':datetime.now(timezone.utc).isoformat(),'provider':'ETFIQ',
                    'provider_url':url,'book':book}
            # Retain dated books: today's holdings must not rewrite past membership.
            write_output(root/f'{symbol}-{book["asOf"]}.json',record)
            return {'symbol':symbol,'as_of_date':book['asOf'],'rows':len(book['h']),'status':'downloaded'}
        except Exception as error:
            # Keep the last successful dated book; expose failures, never invent members.
            return {'symbol':symbol,'status':'failed','error':type(error).__name__}
    with ThreadPoolExecutor(max_workers=3) as pool: results=list(pool.map(fetch,symbols))
    write_output(root/'refresh-status.json',{'results':results})
    return results


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--store',type=Path,required=True)
    parser.add_argument('--symbols',nargs='+',help='Refresh only these configured equity reference ETFs')
    args=parser.parse_args();print(json.dumps(refresh(args.store,args.symbols)))
