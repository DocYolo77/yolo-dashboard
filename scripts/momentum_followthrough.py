"""Archive actual screener cohorts and measure only completed, timely cohorts.

No reconstructed current-membership backtest and no forecast probabilities.
Raw cohort rows remain private. Missing constituent prices invalidate a cohort.
"""
from datetime import datetime, time, timezone
import hashlib
import json
import math
import re
from pathlib import Path
from zoneinfo import ZoneInfo

if __package__:
    from .build_fixed_screeners import write_output, read
else:
    from build_fixed_screeners import write_output, read

RULE_VERSION='fixed-screeners-v1'
PRESETS=('1w','1m','3m','6m','union')


def fingerprint(payload):
    meta=payload['meta']
    rules={key:meta.get(key) for key in ('benchmark','rs_rule','rs_tie_rule','common_filters','ema_proximity_pct','ema_is_optional')}
    rules['implementation']=RULE_VERSION
    return hashlib.sha256(json.dumps(rules,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def archive(store,payload,now=None):
    if now is not None and now.tzinfo is None:raise ValueError('Capture time must have a timezone')
    stamp=(now or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat()
    day=payload['meta']['as_of_date'];version=payload['meta']['eod_version']
    # UUID snapshots are immutable; replay cannot replace a prior capture time.
    datetime.fromisoformat(day)
    if version[:10]!=day or not re.fullmatch(r'\d{4}-\d{2}-\d{2}-[a-f0-9]{32}',version):
        raise ValueError('Unsafe screener cohort revision')
    root=Path(store)/'momentum-cohorts'/day
    path=root/(version+'.json')
    frozen={'meta':{k:v for k,v in payload['meta'].items() if not k.startswith('hover_')},'presets':payload['presets'],'union':payload['union'],'rows':payload['rows']}
    digest=hashlib.sha256(json.dumps(frozen,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if path.exists():
        record=read(path)
        if record['payload_sha256']!=digest:raise ValueError('Same screener revision changed after capture')
        return record
    record={'recorded_at':stamp,'rule_fingerprint':fingerprint(payload),'payload_sha256':digest,'payload':frozen}
    write_output(path,record)
    return record


def evaluate(store,payload,chart_loader,calendar):
    day=payload['meta']['as_of_date']
    if not calendar or calendar[-1]!=day or calendar!=sorted(set(calendar)):
        raise ValueError('Momentum calendar differs from pinned session')
    current=fingerprint(payload);records=[]
    for path in sorted((Path(store)/'momentum-cohorts').glob('????-??-??/*.json')):
        record=read(path);signal=record['payload']['meta']['as_of_date']
        actual=hashlib.sha256(json.dumps(record['payload'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
        if actual!=record['payload_sha256'] or record['rule_fingerprint']!=fingerprint(record['payload']):
            raise ValueError('Archived cohort integrity mismatch')
        if signal<=day and record['rule_fingerprint']==current:records.append(record)
    cache={}
    def bars(symbol):
        if symbol not in cache:
            chart=chart_loader(symbol)
            if chart is None:cache[symbol]={}
            else:
                if chart.get('as_of_date')!=day or chart.get('symbol')!=symbol:
                    raise ValueError('Mixed momentum price date/symbol')
                cache[symbol]={b['date']:b for b in chart['bars'] if b['date']<=day}
        return cache[symbol]
    output={'status':'collecting_history','as_of_date':day,'rule_fingerprint':current,
            'archive_cohorts':len(records),'horizons':{},'late_capture_cohorts':0,
            'interpretation':'Observed gross price outcomes of past selections, not a forecast or executable strategy; optional EMA filters are not applied.'}
    late=set()
    for horizon in (5,21):
        eligible={};pending=0
        for record in records:
            source=record['payload'];signal=source['meta']['as_of_date']
            if signal not in calendar:continue
            index=calendar.index(signal)
            if index+1>=len(calendar):pending+=1;continue
            entry=calendar[index+1]
            opening=datetime.combine(datetime.fromisoformat(entry).date(),time(9,30),ZoneInfo('America/New_York'))
            stamp=datetime.fromisoformat(record['recorded_at'])
            if stamp.tzinfo is None:raise ValueError('Undated screener capture timezone')
            if stamp>opening:
                late.add(source['meta']['eod_version']);continue
            if index+horizon>=len(calendar):pending+=1;continue
            if signal not in eligible or stamp>datetime.fromisoformat(eligible[signal]['recorded_at']):eligible[signal]=record
        if not eligible:
            output['horizons'][str(horizon)]={'status':'collecting_history','pending_cohorts':pending,'cohort_date':None,'presets':{}}
            continue
        signal=max(eligible);source=eligible[signal]['payload'];index=calendar.index(signal)
        entry,exit_day=calendar[index+1],calendar[index+horizon]
        result={'status':'ready','cohort_date':signal,'entry_date':entry,'exit_date':exit_day,
                'matured_cohort_days':len(eligible),'pending_cohorts':pending,'presets':{}}
        benchmark=bars('SPY');start=benchmark.get(entry,{}).get('o');end=benchmark.get(exit_day,{}).get('c')
        if not all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) and v>0 for v in (start,end)):
            raise ValueError('Missing momentum benchmark prices')
        spy=100*(end/start-1)
        for preset in PRESETS:
            symbols=source[preset]['symbols'] if preset=='union' else source['presets'][preset]['symbols']
            if len(set(symbols))!=len(symbols):raise ValueError('Duplicate momentum cohort members')
            values=[];missing=[]
            for symbol in symbols:
                if not symbol or any(c not in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-' for c in symbol):raise ValueError('Unsafe cohort ticker')
                history=bars(symbol);a=history.get(entry,{}).get('o');b=history.get(exit_day,{}).get('c')
                if not all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) and v>0 for v in (a,b)):missing.append(symbol)
                else:values.append(100*(b/a-1))
            complete=bool(symbols) and not missing
            mean=sum(values)/len(values) if complete else None
            result['presets'][preset]={'status':'ready' if complete else 'no_hits' if not symbols else 'missing_prices',
                'selected_count':len(symbols),'priced_count':len(values),'missing_count':len(missing),
                'mean_return_pct':round(mean,3) if complete else None,
                'excess_spy_pp':round(mean-spy,3) if complete else None,
                'positive_share_pct':round(100*sum(v>0 for v in values)/len(values),1) if complete else None}
        if any(v['status']=='missing_prices' for v in result['presets'].values()):result['status']='incomplete_prices'
        elif not any(v['status']=='ready' for v in result['presets'].values()):result['status']='no_hits'
        output['horizons'][str(horizon)]=result
    output['late_capture_cohorts']=len(late)
    output['status']='ready' if any(h['status']=='ready' for h in output['horizons'].values()) else 'incomplete_prices' if any(h['status']=='incomplete_prices' for h in output['horizons'].values()) else 'no_hits' if any(h['status']=='no_hits' for h in output['horizons'].values()) else 'collecting_history'
    return output
