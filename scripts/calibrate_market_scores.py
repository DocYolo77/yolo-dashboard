"""Chronological calibration diagnostics; never promote an unsupported setting.

Raw prices and per-session scores stay in the private EOD store. Reports expose
sample counts, purged holdouts and explicit data/membership limitations.
"""
import argparse
import json
import math
from pathlib import Path
import sqlite3

import pandas as pd

if __package__:
    from .build_nasdaq_breadth import load_prices
    from .nasdaq_breadth import calculate
    from .build_dashboard_states import calc_mco_score, calc_mcsi_score, calc_high_low_score, calc_qqq_health_score
else:
    from build_nasdaq_breadth import load_prices
    from nasdaq_breadth import calculate
    from build_dashboard_states import calc_mco_score, calc_mcsi_score, calc_high_low_score, calc_qqq_health_score

ROOT = Path(__file__).resolve().parents[1]
HORIZONS = {'1w':5, '1m':21, '3m':63, '6m':126}


def forward_outcomes(close, low, horizon):
    """Labels begin strictly after the observation; incomplete labels stay null."""
    future_min = low.shift(-1).iloc[::-1].rolling(horizon, min_periods=horizon).min().iloc[::-1]
    return pd.DataFrame({'return':100*(close.shift(-horizon)/close-1),
                         'adverse_excursion':100*(future_min/close-1)})


def split_sample(frame, horizon=21):
    """Purge any training label extending into the final 40% holdout."""
    boundary = int(len(frame)*.6)
    return frame.iloc[:max(0,boundary-horizon)], frame.iloc[boundary:]


def risk_metrics(frame, score, cutoff):
    valid=frame[[score,'adverse_excursion']].dropna()
    risk=valid.adverse_excursion.le(-5)
    warning=valid[score].lt(cutoff)
    tp=int((risk & warning).sum()); fn=int((risk & ~warning).sum())
    fp=int((~risk & warning).sum()); tn=int((~risk & ~warning).sum())
    balanced=(tp/(tp+fn)+tn/(tn+fp))/2 if tp+fn and tn+fp else None
    return {'observations':len(valid),'downside_events':int(risk.sum()),'warnings':int(warning.sum()),
            'true_positive':tp,'false_positive':fp,'false_negative':fn,'true_negative':tn,
            'balanced_accuracy':round(balanced,4) if balanced is not None else None}


def threshold_diagnostic(frame, score, baseline):
    available=frame.dropna(subset=[score,'adverse_excursion'])
    train,validation=split_sample(available)
    candidates=[{'cutoff':cutoff,**risk_metrics(train,score,cutoff)} for cutoff in range(10,66,5)]
    usable=[c for c in candidates if c['balanced_accuracy'] is not None]
    best=max(usable,key=lambda c:(c['balanced_accuracy'],-abs(c['cutoff']-baseline))) if usable else None
    # Overlapping daily labels are NOT independent samples. Count disjoint windows
    # conservatively; never let hundreds of overlapping rows look like years.
    disjoint_train=len(train)//21;disjoint_validation=len(validation)//21
    reasons=[]
    if disjoint_train<20:reasons.append('fewer_than_20_disjoint_training_windows')
    if disjoint_validation<10:reasons.append('fewer_than_10_disjoint_validation_windows')
    reasons.append('fixed_current_cohort_not_point_in_time_membership')
    return {'score':score,'target':'next_21_sessions_intraday_adverse_excursion_le_minus_5_percent',
            'label_is_warning_diagnostic_not_trading_strategy':True,'baseline_cutoff':baseline,
            'train_dates':[str(train.index[0]),str(train.index[-1])] if len(train) else [],
            'validation_dates':[str(validation.index[0]),str(validation.index[-1])] if len(validation) else [],
            'purge_sessions':21,'training_disjoint_windows':disjoint_train,'validation_disjoint_windows':disjoint_validation,
            'baseline_train':risk_metrics(train,score,baseline),'baseline_validation':risk_metrics(validation,score,baseline),
            'training_only_candidate':best,
            'candidate_validation':risk_metrics(validation,score,best['cutoff']) if best else None,
            'promotion_allowed':False,'not_promoted_reasons':reasons,'candidates_training_only':candidates}


def history(store, nasdaq_splits, reference_splits):
    manifest=json.loads((store/'latest.json').read_text(encoding='utf8'))
    cfg=json.loads((ROOT/'config/nasdaq_breadth.json').read_text(encoding='utf8'))
    with sqlite3.connect((store/'market_history.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
        start=db.execute('SELECT MIN(session) FROM sessions').fetchone()[0]
        raw_qqq=pd.read_sql_query("SELECT session,o,h,l,c FROM bars WHERE symbol='QQQ' AND session<=? ORDER BY session",db,params=[manifest['as_of_date']],index_col='session')
    nasdaq_prices=load_prices(store,nasdaq_splits,start,manifest['as_of_date'],cfg,manifest)
    breadth,coverage=calculate(nasdaq_prices,cfg)
    universe=json.loads((ROOT/'config/etf_universe.json').read_text(encoding='utf8'))
    etf_symbols=[s for g in universe['groups'] for s in [g['primary'],*g['comparisons']]]
    etf_prices=load_prices(store,reference_splits,start,manifest['as_of_date'],{**cfg,'symbols':etf_symbols},manifest)
    dates=etf_prices.index
    returns={h:100*(etf_prices/etf_prices.shift(n)-1) for h,n in HORIZONS.items()}
    themes=[g['primary'] for g in universe['groups'] if g['category']=='theme']
    markets=[g['primary'] for g in universe['groups'] if g['category']=='market']
    result=pd.DataFrame(index=dates)
    theme_close=etf_prices[themes]
    theme_parts={}
    for key,window,kind in [('ema10',10,'ema'),('ema20',20,'ema'),('sma50',50,'sma')]:
        avg=theme_close.ewm(span=window,adjust=True).mean() if kind=='ema' else theme_close.rolling(window).mean()
        valid=theme_close.notna() & avg.notna()
        theme_parts[key]=(100*theme_close.gt(avg).sum(axis=1)/len(themes)).where(valid.all(axis=1)).round(1)
    result['theme_breadth']=(.4*theme_parts['ema10']+.35*theme_parts['ema20']+.25*theme_parts['sma50']).round(1)
    positive={h:(100*returns[h][markets].gt(0).sum(axis=1)/len(markets)).where(returns[h][markets].notna().all(axis=1)).round(1) for h in ['1w','1m','3m']}
    result['market_momentum']=sum(positive.values()).div(3).round(1)
    env={h:(100*returns[h][themes].gt(returns[h].SPY,axis=0).sum(axis=1)/len(themes)).where(returns[h][themes+['SPY']].notna().all(axis=1)) for h in ['1m','3m','6m']}
    result['theme_environment']=(.4*env['1m']+.3*env['3m']+.3*env['6m']).round(1)
    result['market_regime']=(.4*result.theme_breadth+.3*result.market_momentum+.3*result.theme_environment).round(1)
    qqq=etf_prices.QQQ
    ema10=qqq.ewm(span=10,adjust=True).mean();ema20=qqq.ewm(span=20,adjust=True).mean()
    sma50=qqq.rolling(50).mean();sma200=qqq.rolling(200).mean()
    trend=(25*qqq.gt(ema10)+25*qqq.gt(ema20)+20*ema10.gt(ema20)+15*qqq.gt(sma50)+15*qqq.gt(sma200)).where(sma200.notna())
    qcfg=json.loads((ROOT/'config/narrative_engine.json').read_text(encoding='utf8'))['qqq_health_v1']
    result['qqq_trend']=trend
    result['nasdaq_breadth']=sum(breadth[k].round(1)*w for k,w in qcfg['breadth_component_weights'].items()).round(1)
    # Use the same rounded public observations as the live canonical scorer.
    result['mco']=breadth.mco_zscore.round(2).map(lambda v:calc_mco_score(v) if pd.notna(v) else None)
    result['mcsi']=[calc_mcsi_score(z,s,qcfg['mcsi_weights']) if pd.notna(z) and pd.notna(s) else None for z,s in zip(breadth.summation_zscore.round(2),breadth.summation_zscore_sma10.round(2))]
    result['high_low']=[calc_high_low_score(breadth.hl_osc.iloc[max(0,i-119):i+1].dropna().tolist(),len(cfg['symbols']),120) if pd.notna(breadth.hl_osc.iloc[i]) else None for i in range(len(breadth))]
    components=['qqq_trend','nasdaq_breadth','mco','mcsi','high_low']
    result['qqq_health']=[calc_qqq_health_score(*row,qcfg['final_weights']) if all(pd.notna(v) for v in row) else None for row in result[components].itertuples(index=False,name=None)]
    for prefix,symbol in [('qqq','QQQ'),('spy','SPY')]:
        # A split does not alter relative low/close; scale OHLC with the adjusted
        # close factor, rather than treating a stock split as an adverse move.
        low=raw_qqq.l*(etf_prices.QQQ/raw_qqq.c) if symbol=='QQQ' else etf_prices.SPY
        labels=forward_outcomes(etf_prices[symbol],low,21)
        result[prefix+'_forward_return']=labels['return']
        result[prefix+'_adverse_excursion']=labels.adverse_excursion
    return result,manifest


def run(store,nasdaq_splits,reference_splits,output):
    frame,manifest=history(store,nasdaq_splits,reference_splits)
    reports=[]
    for score,prefix,baseline in [('qqq_health','qqq',40),('market_regime','spy',30)]:
        subset=frame[[score,prefix+'_adverse_excursion']].rename(columns={prefix+'_adverse_excursion':'adverse_excursion'})
        report=threshold_diagnostic(subset,score,baseline)
        report['risk_measure']='intraday_low' if prefix=='qqq' else 'closing_price_low'
        reports.append(report)
    payload={'as_of_date':manifest['as_of_date'],'eod_version':manifest['version'],
             'status':'diagnostic_only_not_ready_for_parameter_promotion',
             'weights_changed':False,'thresholds_changed':False,
             'available_history':[frame.index[0],frame.index[-1]],'sessions':len(frame),
             'latest':{k:float(v) if pd.notna(v) else None for k,v in frame.iloc[-1].items()},
             'reports':reports}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8')
    frame.to_csv(output.with_suffix('.csv'),index_label='date')
    return payload


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store',type=Path,required=True)
    parser.add_argument('--nasdaq-splits',type=Path,required=True)
    parser.add_argument('--reference-splits',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    report=run(args.store,args.nasdaq_splits,args.reference_splits,args.output)
    print(json.dumps({k:report[k] for k in ['status','sessions','latest']}))
