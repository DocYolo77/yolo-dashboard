"""Extend archived adjusted history from incremental EOD bars, without API calls.

Call while holding the EOD run lock. Retired securities retain their historical
observations; split events apply only once, after each file's own final date.
"""
from datetime import datetime,time
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

if __package__:
    from .calibrate_market_history import read_series
    from .build_eod_snapshot import adjust
else:
    from calibrate_market_history import read_series
    from build_eod_snapshot import adjust


def extend(store,manifest):
    root=store/'calibration';day=manifest['as_of_date'];marker=root/'archive-state.json'
    if marker.is_file() and json.loads(marker.read_text()).get('eod_version')==manifest['version']:
        return {'status':'already_current','as_of_date':day}
    spy=read_series(root/'prices/SPY.csv')
    if spy.index[-1]>day:raise ValueError('Cannot roll back the calibration archive')
    if spy.index[-1]==day and not marker.is_file():
        marker.write_text(json.dumps({'as_of_date':day,'eod_version':manifest['version']})+'\n')
        return {'status':'already_current','as_of_date':day}
    record=json.loads((store/'snapshots'/manifest['version']/'splits.json').read_text())
    if record.get('complete') is not True or record['end']!=day:raise ValueError('Missing complete corporate actions for archive extension')
    state=json.loads(marker.read_text()) if marker.is_file() else {}
    prior_events=state.get('corporate_actions')
    if prior_events is None and state.get('eod_version'):
        prior_file=store/'snapshots'/state['eod_version']/'splits.json'
        if prior_file.is_file():prior_events=json.loads(prior_file.read_text())['events']
    staging=root/('.update-'+manifest['version']);staging.mkdir(exist_ok=True)
    prepared=[]
    already_adjusted=[]
    revised_actions=[]
    with closing(sqlite3.connect((store/'market_history.sqlite3').as_uri()+'?mode=ro',uri=True)) as db:
        db.execute('BEGIN')
        calendar=[r[0] for r in db.execute('SELECT session FROM sessions ORDER BY session')]
        if not calendar or calendar[-1]!=day or calendar[0]>record['start']:
            raise ValueError('Archive extension and EOD calendar disagree')
        for path in sorted((root/'prices').glob('*.csv')):
            symbol=path.stem
            if not re.fullmatch('[A-Z0-9.]+',symbol):raise ValueError('Unsafe archived ticker')
            previous=read_series(path)
            raw=list(db.execute('SELECT session,o,h,l,c,v,vw FROM bars WHERE symbol=? AND session<=? ORDER BY session',(symbol,day)))
            if not raw:continue
            events=record['events'].get(symbol,[])
            last=previous.index[-1]
            if raw[-1][0]<last:continue
            unmodified=previous.copy()
            new_events=[(execution,ratio) for execution,ratio in events if last<execution<=day]
            if prior_events is not None:
                # Vendor corrections can add or revise an action BEFORE the
                # archive's last session. Rebase only the documented delta;
                # the OHLC overlap check below still has to verify that basis.
                import math
                old={d:math.prod(r for x,r in prior_events.get(symbol,[]) if x==d)
                     for d,_ in prior_events.get(symbol,[]) if record['start']<=d<=last}
                new={d:math.prod(r for x,r in events if x==d)
                     for d,_ in events if record['start']<=d<=last}
                deltas=[(d,new.get(d,1)/old.get(d,1)) for d in old.keys()|new.keys()
                        if not math.isclose(new.get(d,1),old.get(d,1),rel_tol=1e-12)]
                if deltas:revised_actions.append(symbol)
                new_events+=deltas
            for execution,ratio in new_events:
                previous.loc[previous.index<execution,['o','h','l','c']]*=ratio
                previous.loc[previous.index<execution,'v']/=ratio
            rows=[]
            for row in raw:
                session,o,h,l,c,v,_=adjust(row,events)
                timestamp=int(datetime.combine(datetime.fromisoformat(session).date(),time(),ZoneInfo('America/New_York')).timestamp()*1000)
                rows.append({'date':session,'o':o,'h':h,'l':l,'c':c,'v':v,'t':timestamp})
            fresh=pd.DataFrame(rows).set_index('date')
            common=previous.index.intersection(fresh.index)
            # The correction window may legitimately replace the latest bars.
            # The older overlap must retain the same adjusted price units.
            anchor=common[:-5]
            if len(anchor) and not np.allclose(previous.loc[anchor,'c'],fresh.loc[anchor,'c'],rtol=1e-5,atol=1e-6):
                # Historical adjusted downloads can already include a split
                # after their requested end date. Accept that basis only when
                # every old OHLC anchor agrees with the split-adjusted raw store.
                keys=['o','h','l','c']
                # Adjusted aggregates are rounded to four decimals by the API.
                if new_events and np.allclose(unmodified.loc[anchor,keys],fresh.loc[anchor,keys],rtol=1e-5,atol=0.000051):
                    previous=unmodified
                    already_adjusted.append(symbol)
                else:
                    raise ValueError(f'Inconsistent historical price basis while extending {symbol}')
            merged=pd.concat([previous.loc[previous.index<fresh.index[0]],fresh]).sort_index()
            if not merged.index.is_unique:raise ValueError('Duplicate archive extension sessions')
            target=staging/path.name;merged.to_csv(target,index=False)
            read_series(target)
            prepared.append((target,path))
    for source,target in prepared:source.replace(target)
    marker.write_text(json.dumps({'as_of_date':day,'eod_version':manifest['version'],
                                 'previously_adjusted_splits':already_adjusted,
                                 'revised_actions':revised_actions,'corporate_actions':record['events']})+'\n')
    return {'status':'extended','as_of_date':day,'updated_series':len(prepared),'previously_adjusted_splits':already_adjusted,'revised_actions':revised_actions}
