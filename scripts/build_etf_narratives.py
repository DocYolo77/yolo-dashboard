"""ETF-defined themes, constituent drill-down and a versioned structural score.

No legacy taxonomy, semantic classifier or legacy basket score is read here.
All price observations come from one immutable private Massive EOD revision.
"""
import argparse
from collections import defaultdict
from datetime import date
import json,math,re
from pathlib import Path

if __package__:
    from .etf_universe import load_universe
    from .build_etf_monitor import build as build_monitor
    from .build_fixed_screeners import read,write_output
else:
    from etf_universe import load_universe
    from build_etf_monitor import build as build_monitor
    from build_fixed_screeners import read,write_output

CONFIG=Path(__file__).resolve().parents[1]/'config/etf_narrative_scoring.json'
HORIZONS={'1w':5,'1m':21,'3m':63,'6m':126,'12m':252}

def finite(x):return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)

def ranks(values):
    """Midranks: identical returns get identical scores, not alphabetic bias."""
    buckets=defaultdict(list)
    for key,value in values.items():
        if finite(value):buckets[value].append(key)
    total=sum(map(len,buckets.values()));result={};below=0
    for value,keys in sorted(buckets.items()):
        rank=100*(below+len(keys)/2)/total
        result.update({key:rank for key in keys});below+=len(keys)
    return result

def adjusted_share(positive,n,prior=10):
    return 100*(positive+prior/2)/(n+prior) if n else None

def average(values):
    values=[v for v in values if finite(v)]
    return sum(values)/len(values) if values else None

def load_book(root,symbol,day):
    candidates=[]
    for path in root.glob(f'{symbol}-????-??-??.json'):
        record=read(path);book=record['book']
        if book.get('t')!=symbol:raise ValueError('ETF holdings ticker mismatch')
        book_date=book.get('asOf')
        date.fromisoformat(book_date)
        if book_date<=day:candidates.append((book_date,record))
    return max(candidates,key=lambda pair:pair[0])[1] if candidates else None

def member_metrics(revision,rows,day,needed=None):
    """CS/ADR members only. No screener price/ADR/liquidity/sector exclusion."""
    result={}
    cfg=read(CONFIG);weights=cfg['stock_rs_weights']
    # Ranks use every CS/ADR, even though only actual holdings need chart I/O.
    percentile={h:ranks({r['symbol']:r.get(f'return_{HORIZONS[h]}d_pct') for r in rows}) for h in weights}
    calendar=[b['date'] for b in read(revision/'charts/SPY.json')['bars']]
    for row in rows:
        symbol=row['symbol']
        if needed is not None and symbol not in needed:continue
        if not re.fullmatch(r'[A-Z0-9][A-Z0-9.\-]*',symbol):raise ValueError('Unsafe member ticker')
        path=revision/'charts'/f'{symbol}.json'
        if not path.is_file():continue
        chart=read(path);bars=chart.get('bars',[])
        if chart.get('symbol')!=symbol or chart.get('as_of_date')!=day or not bars or bars[-1]['date']!=day:
            raise ValueError('Mixed member chart dates')
        dates=[b['date'] for b in bars]
        if dates!=sorted(set(dates)):raise ValueError('Invalid member session order')
        last=bars[-1];close=last['c'];sma=last.get('sma50');by_date={b['date']:b for b in bars}
        if not finite(close) or close<=0 or not finite(row.get('close')) or not math.isclose(close,row['close'],rel_tol=1e-9,abs_tol=1e-8):
            raise ValueError('Member quote and chart disagree')
        prior=by_date.get(calendar[-21],{}).get('sma50') if len(calendar)>=21 else None
        returns={h:row.get(f'return_{n}d_pct') for h,n in HORIZONS.items()}
        result[symbol]={'symbol':symbol,'name':row.get('name') or symbol,'as_of_date':day,'close':close,
                        'returns_pct':returns,'above_rising_sma50':close>sma and sma>prior if all(finite(v) and v>0 for v in (close,sma,prior)) else None,
                        'ema10_distance_pct':100*(close/last['ema10']-1) if finite(last.get('ema10')) and last['ema10']>0 else None,
                        'ema20_distance_pct':100*(close/last['ema20']-1) if finite(last.get('ema20')) and last['ema20']>0 else None}
    for s,m in result.items():
        available=[h for h in weights if s in percentile[h]]
        m['structural_rs_horizons']=available
        m['structural_rs']=sum(weights[h]*percentile[h][s] for h in available)/sum(weights[h] for h in available) if all(h in available for h in ('1m','3m','6m')) else None
    return result

def score_members(members,price_strength,config,*,holdings_fresh=True,complete=True):
    """Equal-title shares, neutral-prior smoothing, strict coverage gates."""
    equities=[m for m in members if m['is_equity'] and (m.get('weight_pct') is None or m['weight_pct']>0)]
    valid=[m for m in equities if finite(m.get('structural_rs')) and m.get('above_rising_sma50') is not None and finite(m.get('returns_pct',{}).get('1m'))]
    total=len(equities);n=len(valid);count_coverage=n/total if total else 0
    weighted=[m for m in equities if finite(m.get('weight_pct'))]
    total_weight=sum(m['weight_pct'] for m in weighted)
    weight_coverage=sum(m.get('weight_pct') or 0 for m in valid)/total_weight if total_weight else None
    components={'price_strength':price_strength};raw={};counts={}
    conditions={'trend_participation':lambda m:m['above_rising_sma50'],
                'leadership':lambda m:m['structural_rs']>=config['leadership_threshold'],
                'positive_month':lambda m:m['returns_pct']['1m']>0}
    for key,test in conditions.items():
        positive=sum(bool(test(m)) for m in valid);counts[key]={'positive':positive,'valid':n}
        raw[key]=100*positive/n if n else None
        components[key]=adjusted_share(positive,n,config['neutral_prior_titles'])
    reasons=[]
    if not complete:reasons.append('incomplete_holdings')
    if not holdings_fresh:reasons.append('stale_holdings')
    if n<config['minimum_usable_members']:reasons.append('too_few_members')
    if count_coverage<config['minimum_member_coverage']:reasons.append('insufficient_member_coverage')
    if weight_coverage is not None and weight_coverage<config['minimum_weight_coverage']:reasons.append('insufficient_weight_coverage')
    if price_strength is None:reasons.append('missing_etf_history')
    score=round(sum(components[k]*w for k,w in config['component_weights'].items()),1) if not reasons else None
    return {'structural_score':score,'status':'ready' if not reasons else 'unavailable','reasons':reasons,
            'components':components,'raw_shares_pct':raw,'counts':counts,'total_equities':total,'valid_equities':n,
            'member_coverage_pct':round(count_coverage*100,1),'weight_coverage_pct':round(weight_coverage*100,1) if weight_coverage is not None else None,
            'small_sample':n<20,'neutral_prior_titles':config['neutral_prior_titles']}

def build(store,monitor=None):
    store=Path(store).resolve();config=read(CONFIG);monitor=monitor or build_monitor(store)
    manifest=read(store/'latest.json');day=manifest['as_of_date'];version=manifest['version']
    if monitor['meta']['as_of_date']!=day or monitor['meta']['eod_version']!=version:raise ValueError('Mixed monitor session/version')
    revision=(store/'snapshots'/version).resolve()
    if revision.parent!=(store/'snapshots').resolve():raise ValueError('Invalid snapshot revision')
    screener=read(store/manifest['screener'])
    if screener['as_of_date']!=day:raise ValueError('Mixed member universe dates')
    groups=load_universe()['groups'];themes=[g for g in groups if g['category']=='theme']
    books={g['primary']:load_book(store/'holdings-source',g['primary'],day) for g in groups if g['category'] in ('theme','sector')}
    needed={record['book'].get('tk',{}).get(str(i),h[1]) for record in books.values() if record for i,h in enumerate(record['book']['h'])}
    metrics=member_metrics(revision,screener['rows'],day,needed)
    # Rank ONLY the 45 primary themes; comparison, sector, macro ETFs add no votes.
    price_ranks={h:ranks({g['id']:monitor['products'][g['primary']]['returns_pct'][h] for g in themes}) for h in config['etf_strength_weights']}
    output=[]
    for group in groups:
        g={**group,'members':[],'holdings':None,'assessment':None}
        if group['category'] in ('theme','sector'):
            record=books[group['primary']]
            if record:
                book=record['book'];seen={}
                for i,holding in enumerate(book['h']):
                    name,symbol,_,weight=holding[:4];kind=holding[4] if len(holding)>4 else 'EC'
                    display=book.get('tk',{}).get(str(i),symbol)
                    key=(symbol,name,kind)
                    if key in seen:
                        previous=seen[key]
                        if finite(previous['weight_pct']) and finite(weight):previous['weight_pct']+=weight
                        continue
                    # Never strip a foreign exchange suffix and accidentally match a US ticker.
                    m=metrics.get(display,{}) if re.fullmatch(r'[A-Z0-9][A-Z0-9.\-]*',display or '') else {}
                    g['members'].append({**m,'symbol':display or '—','name':name,'weight_pct':weight,
                        'is_equity':kind not in ('CASH','BOND','FI','FUTURE','OPTION','MM') and display not in config['cash_equivalent_symbols'],
                                         'kind':kind,'price_status':'available' if m else 'no_us_eod_history'})
                    seen[key]=g['members'][-1]
                age=(date.fromisoformat(day)-date.fromisoformat(book['asOf'])).days
                listed=sum(1 for h in book['h'] if len(h)<5 or h[4]!='CASH')
                complete=listed==book.get('n')
                g['holdings']={'as_of_date':book['asOf'],'age_days':age,'fresh':age<=config['maximum_holdings_age_days'],
                               'complete':complete,'reported_positions':book.get('n'),'provider':'ETFIQ',
                               'provider_url':record['provider_url'],'issuer':book.get('cite',{}).get('source'),
                               'issuer_url':book.get('src'),'downloaded_at':record['downloaded_at']}
            weights=config['etf_strength_weights']
            strength=sum(price_ranks[h][g['id']]*w for h,w in weights.items()) if group['category']=='theme' and all(g['id'] in price_ranks[h] for h in weights) else None
            if group['category']=='theme':
                g['assessment']=score_members(g['members'],strength,config,holdings_fresh=bool(g['holdings'] and g['holdings']['fresh']),complete=bool(g['holdings'] and g['holdings']['complete']))
        output.append(g)
    scored=[g for g in output if g['category']=='theme' and g['assessment']['status']=='ready']
    coverage=len(scored)/len(themes)
    environment={'score':round(average([g['assessment']['structural_score'] for g in scored]),1) if coverage>=config['minimum_regime_theme_coverage'] else None,
                 'ready_themes':len(scored),'total_themes':len(themes),'coverage_pct':round(coverage*100,1),
                 'methodology_id':config['methodology_id'],'weighting':'equal_theme','legacy_fallback':False}
    return {'meta':{'as_of_date':day,'eod_version':version,'selection_id':monitor['meta']['selection_id'],
                    'methodology_id':config['methodology_id'],'legacy_memberships_used':False,
                    'stock_rs_population':len(screener['rows']),'stock_rs_12m_available':sum('12m' in m['structural_rs_horizons'] for m in metrics.values()),
                    'holdings_source':'ETFIQ, issuer disclosures; not Massive','calibration_status':config['calibration_status']},
            'scoring':config,'groups':output,'environment':environment}

def apply_regime(regime,narratives,config):
    """Replace the old 30% contribution; never silently redistribute missing weight."""
    result={**regime,'components':{**regime.get('components',{}),'narrative_environment':narratives['environment']},
            'methodology_id':narratives['meta']['methodology_id'],'prev_score':None,'score_delta':None}
    weights=config['market_regime_v1']['final_weights']
    values={key:result['components'].get(key,{}).get('score') for key in weights}
    result['score']=round(sum(values[k]*w for k,w in weights.items()),1) if all(finite(v) for v in values.values()) else None
    result['state']='UNAVAILABLE' if result['score'] is None else next((t['state'] for t in config['market_regime_v1']['state_thresholds'] if result['score']>=t['min']),'UNAVAILABLE')
    result['data_status']='ready' if result['score'] is not None else 'incomplete_new_theme_coverage'
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--store',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path('data/etf_narratives.json'));a=p.parse_args()
    result=build(a.store);write_output(a.output,result);print(json.dumps(result['environment']))
