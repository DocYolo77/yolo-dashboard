"""ETF-only Market Regime inputs, independent of the old stock selection."""
import json,math
from datetime import date
from pathlib import Path
if __package__:
    from .build_etf_monitor import PERIODS,period_return
else:
    from build_etf_monitor import PERIODS,period_return

CONFIG=Path(__file__).resolve().parents[1]/'config/market_regime_etf.json'
REGIME_LOOKBACKS=(1,5)

def finite(x):return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)

def theme_groups(groups,config):
    actual=[g for g in groups if g['category']==config['breadth_category']]
    symbols=config.get('theme_symbols')
    if symbols is None:return actual
    if len(symbols)!=len(set(symbols)) or not symbols:
        raise ValueError('Invalid regime theme selection')
    if config.get('theme_selection')=='all_configured_themes' and set(symbols)!={g['primary'] for g in actual}:
        raise ValueError('Regime must include every configured theme exactly once')
    selected=[g for g in actual if g['primary'] in symbols]
    if len(selected)!=len(symbols):raise ValueError('Regime themes missing from the display universe')
    return selected


def build_environment(groups,products,calendar,weights,config=None):
    """Equal votes per horizon; only known launch dates permit warmup exclusions.

    Missing returns of seasoned ETFs invalidate the result. A new fund joins
    each comparison once its own full period is available; horizon weights
    remain 40/30/30 and missing returns never become zero or proxy returns.
    """
    config=config or json.loads(CONFIG.read_text(encoding='utf-8'))
    themes=theme_groups(groups,config);periods={'1m':21,'3m':63,'6m':126}
    if (set(weights)!=set(periods) or not all(finite(w) and w>=0 for w in weights.values())
            or not math.isclose(sum(weights.values()),1)):
        raise ValueError('Environment weights must cover 1M/3M/6M and sum to one')
    if calendar!=sorted(set(calendar)):raise ValueError('Invalid environment calendar')
    for day in calendar:date.fromisoformat(day)
    spy=products.get('SPY',{}).get('returns_pct',{})
    shares={};coverage={};fully_ready={g['primary'] for g in themes}
    for horizon,length in periods.items():
        start=calendar[-length-1] if len(calendar)>length else None
        eligible=[];pending=[];missing=[];ready=[]
        for group in themes:
            symbol=group['primary'];launch=group.get('inception_date')
            if launch:date.fromisoformat(launch)
            if start is None or launch and launch>start:
                pending.append(symbol);fully_ready.discard(symbol);continue
            eligible.append(symbol)
            value=products.get(symbol,{}).get('returns_pct',{}).get(horizon)
            if finite(value):ready.append(symbol)
            else:missing.append(symbol);fully_ready.discard(symbol)
        complete=bool(eligible) and not missing and finite(spy.get(horizon))
        shares[horizon]=100*sum(products[s]['returns_pct'][horizon]>spy[horizon] for s in ready)/len(eligible) if complete else None
        coverage[horizon]={'total_themes':len(themes),'eligible_themes':len(eligible),'ready_themes':len(ready),
                           'pending_history':pending,'missing_returns':missing}
    complete=all(finite(v) for v in shares.values())
    return {'score':round(sum(weights[h]*shares[h] for h in weights),1) if complete else None,
            'outperformance_spy_pct':shares,'ready_themes':len(fully_ready),'total_themes':len(themes),
            'symbols':[g['primary'] for g in themes],'coverage_by_horizon':coverage,
            'coverage_pct':round(100*len(fully_ready)/len(themes),1) if themes else 0,
            'methodology_id':config['methodology_id'],'weighting':'equal_primary_theme',
            'coverage_policy':'all_eligible_etfs_required','legacy_fallback':False,
            'measure':'share_of_themes_outperforming_spy_not_average_rs_rank'}


def build_inputs(groups,products,latest,config=None):
    config=config or json.loads(CONFIG.read_text(encoding='utf8'))
    theme_groups(groups,config)
    themes=sorted({s for g in groups for s in [g['primary'],*g.get('comparisons',[])]})
    market=[g['primary'] for g in groups if g['category']==config['momentum_category']]
    breadth={'basis':'all_unique_etf_products','symbols':themes,'total_etfs':len(themes)}
    for field,ma in [('pct_above_ema10','ema10'),('pct_above_ema20','ema20'),('pct_above_sma50','sma50')]:
        valid=[s for s in themes if finite(latest.get(s,{}).get('c')) and finite(latest.get(s,{}).get(ma)) and latest[s][ma]>0]
        breadth[field]=round(100*sum(latest[s]['c']>latest[s][ma] for s in valid)/len(themes),1) if themes and len(valid)==len(themes) else None
    breadth['score']=round(sum(breadth[k]*w for k,w in config['breadth_weights'].items()),1) if all(finite(breadth.get(k)) for k in config['breadth_weights']) else None
    momentum={'basis':'market_etfs','symbols':market,'total_etfs':len(market)}
    for h in config['momentum_horizons']:
        values=[products.get(s,{}).get('returns_pct',{}).get(h) for s in market]
        momentum['pct_positive_'+h]=round(100*sum(v>0 for v in values)/len(market),1) if market and all(finite(v) for v in values) else None
    values=[momentum['pct_positive_'+h] for h in config['momentum_horizons']]
    momentum['score']=round(sum(values)/len(values),1) if all(finite(v) for v in values) else None
    return {'breadth':breadth,'momentum':momentum,'methodology_id':config['methodology_id'],
            'weights':config['final_weights'],'breadth_weights':config['breadth_weights'],
            'calibration':config.get('calibration',{})}


def combine_scores(components,weights):
    values={key:components.get(key,{}).get('score') for key in weights}
    return round(sum(values[k]*w for k,w in weights.items()),1) if all(finite(v) for v in values.values()) else None


def build_comparisons(groups,histories,calendar,bars_by_date,environment_weights,config):
    """Recalculate the same regime on the exact earlier trading sessions."""
    result={}
    for sessions_ago in REGIME_LOOKBACKS:
        index=len(calendar)-1-sessions_ago
        if index<0:continue
        day=calendar[index]
        products={symbol:{'returns_pct':{period:period_return(prices,calendar,index,length)
                                        for period,length in PERIODS.items()}}
                  for symbol,prices in histories.items()}
        components=build_inputs(groups,products,bars_by_date.get(day,{}),config)
        components['narrative_environment']=build_environment(groups,products,calendar[:index+1],environment_weights,config)
        result[str(sessions_ago)]={'date':day,'score':combine_scores(components,config['final_weights'])}
    return result
