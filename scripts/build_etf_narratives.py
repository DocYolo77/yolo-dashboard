"""ETF relative strength, rank rotation and optional constituent drill-down.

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
    from .etf_market_regime import build_comparisons,build_inputs,build_environment,combine_scores,REGIME_LOOKBACKS,CONFIG as REGIME_CONFIG
else:
    from etf_universe import load_universe
    from build_etf_monitor import build as build_monitor
    from build_fixed_screeners import read,write_output
    from etf_market_regime import build_comparisons,build_inputs,build_environment,combine_scores,REGIME_LOOKBACKS,CONFIG as REGIME_CONFIG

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
        previous=by_date.get(calendar[-2],{}).get('c') if len(calendar)>1 else None
        result[symbol]={'daily_pct':round(100*(close/previous-1),4) if finite(previous) and previous>0 else None,'symbol':symbol,'name':row.get('name') or symbol,'as_of_date':day,'close':close,
                        'returns_pct':returns,'above_rising_sma50':close>sma and sma>prior if all(finite(v) and v>0 for v in (close,sma,prior)) else None,
                        'ema10_distance_pct':100*(close/last['ema10']-1) if finite(last.get('ema10')) and last['ema10']>0 else None,
                        'ema20_distance_pct':100*(close/last['ema20']-1) if finite(last.get('ema20')) and last['ema20']>0 else None}
    for s,m in result.items():
        available=[h for h in weights if s in percentile[h]]
        m['structural_rs_horizons']=available
        m['structural_rs']=sum(weights[h]*percentile[h][s] for h in available)/sum(weights[h] for h in available) if all(h in available for h in ('1m','3m','6m')) else None
    return result

def build(store,monitor=None):
    store=Path(store).resolve();config=read(CONFIG);monitor=monitor or build_monitor(store)
    manifest=read(store/'latest.json');day=manifest['as_of_date'];version=manifest['version']
    if monitor['meta']['as_of_date']!=day or monitor['meta']['eod_version']!=version:raise ValueError('Mixed monitor session/version')
    revision=(store/'snapshots'/version).resolve()
    if revision.parent!=(store/'snapshots').resolve():raise ValueError('Invalid snapshot revision')
    screener_path=store/manifest['screener']
    screener=read(screener_path) if screener_path.is_file() else {'rows':[],'as_of_date':day}
    if screener['as_of_date']!=day:screener={'rows':[],'as_of_date':day}
    groups=load_universe()['groups'];themes=[g for g in groups if g['category']=='theme']
    books={}
    for g in groups:
        if g['category'] in ('theme','sector'):
            try:books[g['primary']]=load_book(store/'holdings-source',g['primary'],day)
            except (OSError,ValueError,KeyError):books[g['primary']]=None
    needed={record['book'].get('tk',{}).get(str(i),h[1]) for record in books.values() if record for i,h in enumerate(record['book']['h'])}
    try:metrics=member_metrics(revision,screener['rows'],day,needed)
    except (OSError,ValueError,KeyError,TypeError):metrics={}
    if __package__:
        from .etf_relative_strength import rotation
    else:
        from etf_relative_strength import rotation
    calendar=[b['date'] for b in read(revision/'charts/SPY.json')['bars']]
    if not calendar or calendar[-1]!=day:raise ValueError('Stale RS calendar')
    histories={};latest={}
    comparison_bars={calendar[-1-n]:{} for n in REGIME_LOOKBACKS if len(calendar)>n}
    for symbol in monitor['products']:
        path=revision/'charts'/f'{symbol}.json'
        if not path.is_file():path=store/'reference-charts'/version/f'{symbol}.json'
        if not path.is_file():continue
        chart=read(path);bars=chart.get('bars',[]);dates=[b['date'] for b in bars]
        if chart.get('symbol')!=symbol or chart.get('as_of_date')!=day or not bars or dates!=sorted(set(dates)) or dates[-1]!=day:
            raise ValueError('Mixed or invalid RS chart')
        prices={b['date']:b['c'] for b in bars}
        if any(not finite(v) or v<=0 for v in prices.values()):raise ValueError('Invalid RS prices')
        if not math.isclose(prices[day],monitor['products'][symbol]['close'],rel_tol=1e-9,abs_tol=1e-8):raise ValueError('RS chart/quote mismatch')
        histories[symbol]=prices
        latest[symbol]=bars[-1]
        for bar in bars:
            if bar['date'] in comparison_bars:
                comparison_bars[bar['date']][symbol]=bar
        previous=prices.get(calendar[-2]) if len(calendar)>1 else None
        monitor['products'][symbol]['daily_pct']=round(100*(prices[day]/previous-1),4) if previous else None
    assessments={}
    for category in config['ranked_categories']:
        cohort=[g for g in groups if g['category']==category]
        results,returns=rotation(cohort,histories,calendar,config['etf_strength_weights'],config['momentum_lookback_sessions'])
        medium,_=rotation(cohort,histories,calendar,config['etf_strength_weights'],config['momentum_medium_lookback_sessions'],admission_lookback=config['momentum_lookback_sessions'])
        for key,value in results.items():
            m=medium[key]
            value.update(momentum_20_places=m['momentum_places'],momentum_20_per_session=m['momentum_per_session'],
                         momentum_20_comparison_date=m['momentum_comparison_date'],momentum_20_status=m['momentum_status'])
        for g in cohort:
            if g['id'] in returns:
                for h,value in returns[g['id']].items():
                    exported=monitor['products'][g['primary']]['returns_pct'].get(h)
                    if not finite(exported) or not math.isclose(value,exported,abs_tol=1e-5):raise ValueError('RS/monitor return mismatch')
        assessments.update(results)
    output=[]
    for group in groups:
        g={**group,'daily_pct':monitor['products'][group['primary']].get('daily_pct'),'members':[],'holdings':None,'assessment':None}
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
            g['assessment']=assessments.get(g['id'])
        output.append(g)
    regime_config=read(REGIME_CONFIG)
    environment=build_environment(groups,monitor['products'],calendar,config['etf_strength_weights'],regime_config)
    regime_inputs=build_inputs(groups,monitor['products'],latest,regime_config)
    regime_inputs['comparisons']=build_comparisons(groups,histories,calendar,comparison_bars,config['etf_strength_weights'],regime_config)
    scoring_coverage={'total_themes':len(themes),
                      'ready_themes':sum(assessments[g['id']]['rs_score'] is not None for g in themes),
                      'ranking_peers':next((assessments[g['id']]['peer_count'] for g in themes),0),
                      'pending_history':[g['primary'] for g in themes if assessments[g['id']]['status']=='insufficient_history']}
    return {'meta':{'as_of_date':day,'eod_version':version,'selection_id':monitor['meta']['selection_id'],
                    'methodology_id':config['methodology_id'],'legacy_memberships_used':False,
                    'selection_hash':monitor['meta'].get('selection_hash'),
                    'stock_rs_population':len(screener['rows']),'stock_rs_12m_available':sum('12m' in m['structural_rs_horizons'] for m in metrics.values()),
                    'holdings_source':'ETFIQ, issuer disclosures; not Massive','calibration_status':config['calibration_status']},
            'scoring':config,'scoring_coverage':scoring_coverage,'groups':output,'environment':environment,'regime_inputs':regime_inputs}

def apply_regime(regime,narratives,config):
    """Replace the old 30% contribution; never silently redistribute missing weight."""
    inputs=narratives.get('regime_inputs',{})
    result={'components':{'breadth':inputs.get('breadth',{'score':None}),'momentum':inputs.get('momentum',{'score':None}),'narrative_environment':narratives['environment']},
            'methodology_id':inputs.get('methodology_id','etf-market-regime-v5'),'prev_score':None,'score_delta':None,
            'calibration':inputs.get('calibration',{}),
            'vix':regime.get('vix'),'basis':f"{inputs.get('breadth',{}).get('total_etfs',0)}_etfs_and_{inputs.get('momentum',{}).get('total_etfs',0)}_market_etfs",'legacy_stock_selection_used':False}
    weights=inputs.get('weights',config['market_regime_v1']['final_weights'])
    result['score']=combine_scores(result['components'],weights)
    result['comparisons']={}
    for horizon,comparison in inputs.get('comparisons',{}).items():
        prior=comparison['score']
        delta=round(result['score']-prior,1) if finite(result['score']) and finite(prior) else None
        result['comparisons'][horizon]={**comparison,'delta':delta}
    yesterday=result['comparisons'].get('1',{})
    result['prev_score']=yesterday.get('score')
    result['score_delta']=yesterday.get('delta')
    result['state']='UNAVAILABLE' if result['score'] is None else next((t['state'] for t in config['market_regime_v1']['state_thresholds'] if result['score']>=t['min']),'UNAVAILABLE')
    result['data_status']='ready' if result['score'] is not None else 'incomplete_etf_inputs'
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--store',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path('data/etf_narratives.json'));a=p.parse_args()
    result=build(a.store);write_output(a.output,result);print(json.dumps(result['environment']))
