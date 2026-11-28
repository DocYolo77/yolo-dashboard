"""Point-in-time ETF RS and rotation, using one fixed peer set per category."""
import math
from datetime import date

PERIODS={'1m':21,'3m':63,'6m':126}

def finite(x):
    return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)

def mid_percentiles(values):
    result={};ordered=sorted(set(values.values()));below=0
    for value in ordered:
        peers=[key for key,v in values.items() if v==value]
        result.update({key:100*(below+len(peers)/2)/len(values) for key in peers})
        below+=len(peers)
    return result

def rank_positions(values):
    """One is strongest. Ties receive the same average position."""
    result={};above=0
    for value in sorted(set(values.values()),reverse=True):
        peers=[key for key,v in values.items() if v==value]
        result.update({key:above+(len(peers)+1)/2 for key in peers})
        above+=len(peers)
    return result


def admitted_groups(groups,calendar,lookback=5):
    """Known launch dates, never missing prices, determine admission.

    Every admitted fund needs a full 126-session return at both comparison
    dates. Missing prices of seasoned funds still invalidate their cohort.
    """
    required=max(PERIODS.values())+lookback+1
    start=calendar[-required] if len(calendar)>=required else None
    active=[];pending=[]
    for group in groups:
        inception=group.get('inception_date')
        if inception:date.fromisoformat(inception)
        (pending if inception and (start is None or inception>start) else active).append(group)
    return active,pending

def rotation(groups,histories,calendar,weights,lookback=5,*,admission_lookback=None):
    if set(weights)!=set(PERIODS) or any(not finite(w) or w<0 for w in weights.values()) or not math.isclose(sum(weights.values()),1):
        raise ValueError('RS weights must cover 1M/3M/6M and sum to one')
    if not isinstance(lookback,int) or lookback<1:raise ValueError('Invalid momentum lookback')
    if calendar!=sorted(set(calendar)):raise ValueError('Invalid trading calendar')
    configured=groups
    groups,pending=admitted_groups(groups,calendar,lookback if admission_lookback is None else admission_lookback)
    daily=[]
    for offset in range(lookback,-1,-1):
        index=len(calendar)-1-offset
        day=calendar[index] if index>=0 else None
        returns={}
        for group in groups:
            prices=histories.get(group['primary'],{})
            values={}
            for h,n in PERIODS.items():
                required=calendar[index-n:index+1] if index>=n else []
                if len(required)==n+1 and all(finite(prices.get(d)) and prices[d]>0 for d in required):
                    values[h]=100*(prices[day]/prices[required[0]]-1)
            if len(values)==len(PERIODS):returns[group['id']]=values
        # Never compare today's ranks against a smaller historical peer universe.
        complete=len(returns)==len(groups) and bool(groups)
        scores={};percentiles={};positions={}
        if complete:
            percentiles={h:mid_percentiles({g['id']:returns[g['id']][h] for g in groups}) for h in PERIODS}
            scores={g['id']:round(sum(weights[h]*percentiles[h][g['id']] for h in PERIODS),12) for g in groups}
            positions=rank_positions(scores)
        daily.append({'date':day,'scores':scores,'positions':positions,'percentiles':percentiles,'returns':returns,'complete':complete})
    now,before=daily[-1],daily[0]
    result={}
    for group in configured:
        key=group['id'];score=now['scores'].get(key);position=now['positions'].get(key)
        previous=before['positions'].get(key)
        delta=previous-position if position is not None and previous is not None else None
        result[key]={'rs_score':round(score,2) if score is not None else None,'rs_rank':position,'peer_count':len(groups),
                     'horizon_percentiles':{h:now['percentiles'].get(h,{}).get(key) for h in PERIODS},
                     'momentum_places':delta,'momentum_per_session':round(delta/lookback,3) if delta is not None else None,
                     'momentum_lookback_sessions':lookback,'momentum_comparison_date':before['date'],
                     'previous_rs_rank':previous,'status':'ready' if score is not None else 'unavailable',
                     'momentum_status':'ready' if delta is not None else 'insufficient_history',
                     'rank_history':[{'date':d['date'],'rank':d['positions'].get(key),'rs_score':round(d['scores'][key],2) if key in d['scores'] else None} for d in daily]}
        if group in pending:
            result[key].update(status='insufficient_history',momentum_status='insufficient_history',
                               history_note=f'Für den vollständigen 1M/3M/6M-Rang und {lookback}T-Vergleich sind {max(PERIODS.values())+lookback+1} Handelssitzungen seit Fondsstart erforderlich.')
    return result,now['returns']

def spy_environment(themes,returns,spy_returns,weights,methodology):
    returns={g['id']:returns[g['id']] for g in themes if g['id'] in returns}
    complete=bool(themes) and all(g['id'] in returns for g in themes) and all(finite(spy_returns.get(h)) for h in weights)
    shares={h:100*sum(returns[g['id']][h]>spy_returns[h] for g in themes)/len(themes) if complete else None for h in weights}
    return {'score':round(sum(weights[h]*shares[h] for h in weights),1) if complete else None,
            'outperformance_spy_pct':shares,'ready_themes':len(returns),'total_themes':len(themes),
            'coverage_pct':round(100*len(returns)/len(themes),1) if themes else 0,
            'methodology_id':methodology,'weighting':'equal_primary_theme','legacy_fallback':False,
            'measure':'share_of_themes_outperforming_spy_not_average_rs_rank'}
