"""Multi-year, point-in-time calibration from privately archived Massive CSVs.

Training: 2023-24. Validation: 2025. Subsequent retrospective test: 2026.
Candidate selection never reads either later interval. No settings are changed
by this command; a rejected candidate is a valid calibration result.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .nasdaq_membership import load_books, membership_on, symbols, mask
    from .nasdaq_breadth import calculate, export
    from .calibrate_market_scores import forward_outcomes, risk_metrics
    from .build_dashboard_states import calc_mco_score, calc_mcsi_score, calc_high_low_score
else:
    from nasdaq_membership import load_books, membership_on, symbols, mask
    from nasdaq_breadth import calculate, export
    from calibrate_market_scores import forward_outcomes, risk_metrics
    from build_dashboard_states import calc_mco_score, calc_mcsi_score, calc_high_low_score

ROOT=Path(__file__).resolve().parents[1]
BASE_WEIGHTS={'qqq_health':{'trend':.25,'breadth':.30,'mco':.20,'mcsi':.15,'high_low':.10},
              'market_regime':{'breadth':.4,'momentum':.3,'environment':.3}}
CANDIDATE_WEIGHTS={
    'qqq_health':[
        BASE_WEIGHTS['qqq_health'],
        dict(trend=.3,breadth=.35,mco=.15,mcsi=.1,high_low=.1),
        dict(trend=.2,breadth=.4,mco=.15,mcsi=.15,high_low=.1),
        dict(trend=.4,breadth=.25,mco=.15,mcsi=.1,high_low=.1),
        dict(trend=.2,breadth=.2,mco=.2,mcsi=.2,high_low=.2),
        dict(trend=.2,breadth=.25,mco=.25,mcsi=.2,high_low=.1)],
    'market_regime':[
        BASE_WEIGHTS['market_regime'],dict(breadth=.5,momentum=.25,environment=.25),
        dict(breadth=.3,momentum=.4,environment=.3),dict(breadth=.3,momentum=.3,environment=.4),
        dict(breadth=.4,momentum=.4,environment=.2),dict(breadth=1/3,momentum=1/3,environment=1/3)]}


def read_series(path):
    raw=pd.read_csv(path)
    required=['o','h','l','c','v','t']
    if not set(required)<=set(raw.columns):raise ValueError(f'Invalid archived bars: {path.name}')
    raw.index=pd.to_datetime(raw.t,unit='ms',utc=True).dt.tz_convert('America/New_York').dt.strftime('%Y-%m-%d')
    if not raw.index.is_unique or not raw.index.is_monotonic_increasing:raise ValueError('Duplicated/unordered archived sessions')
    if not np.isfinite(raw[required].to_numpy()).all() or raw.c.le(0).any():raise ValueError('Invalid archived price')
    if (raw.l.gt(raw[['o','c']].min(axis=1)) | raw.h.lt(raw[['o','c']].max(axis=1))).any():raise ValueError('Invalid archived OHLC bounds')
    raw.loc[:,['o','h','l','c','v']]=raw[['o','h','l','c','v']].astype(float)
    return raw[required].astype({'o':float,'h':float,'l':float,'c':float,'v':float})


def load_history(store,include_etfs=True):
    root=store/'calibration';books=load_books(root/'membership')
    universe=json.loads((ROOT/'config/etf_universe.json').read_text())
    regime_config=json.loads((ROOT/'config/market_regime_etf.json').read_text())
    groups=[g for g in universe['groups'] if g['category']=='market' or
            (g['category']=='theme' and g['primary'] in regime_config['theme_symbols'])] if include_etfs else []
    needed=sorted(set(symbols(books))|{g['primary'] for g in groups}|{'SPY','QQQ'})
    data={s:read_series(root/'prices'/f'{s}.csv') for s in needed}
    # A documented symbol rename is one company, not a newly listed company.
    # Extend the new ticker's MA warmup with its predecessor only when the
    # provider has not already supplied the pre-rename history.
    if 'FB' in data and 'META' in data:
        old=data['FB'].loc[data['FB'].index<'2022-06-09']
        data['META']=data['META'].combine_first(old).sort_index()
    manifest=json.loads((store/'latest.json').read_text())
    day=manifest['as_of_date'];dates=data['SPY'].index[data['SPY'].index<=day]
    if dates[0]>'2022-01-04' or dates[-1]!=day:raise ValueError('Incomplete extended benchmark calendar')
    official=json.loads((ROOT/'config/nasdaq_breadth.json').read_text())
    if membership_on(books,official['source_as_of'])!=set(official['symbols']):
        raise ValueError('Reconstructed membership differs from official Nasdaq snapshot')
    # Cross-check terminal prices against the immutable Phase-1 charts. Uniform
    # post-session split rebasing can be undone, but arbitrary corrections cannot.
    checks={}
    for symbol in sorted(membership_on(books,day)|{g['primary'] for g in groups}):
        chart_path=store/manifest['charts']/f'{symbol}.json'
        if not chart_path.is_file():chart_path=store/'reference-charts'/manifest['version']/f'{symbol}.json'
        chart=json.loads(chart_path.read_text())
        overlap={b['date']:b['c'] for b in chart['bars'] if b['date'] in data[symbol].index}
        if day not in overlap:raise ValueError(f'Missing pinned comparison for {symbol}')
        ratios=pd.Series(overlap)/data[symbol].c.reindex(overlap)
        scale=float(ratios.loc[day])
        if not np.allclose(ratios,scale,rtol=1e-5,atol=1e-7):
            raise ValueError(f'Historical provider/pinned price basis differs for {symbol}')
        data[symbol].loc[:,['o','h','l','c']]*=scale
        checks[symbol]=scale
    prices=pd.DataFrame({s:frame.c for s,frame in data.items()},index=dates)
    member_mask=mask(books,prices.index,symbols(books))
    cfg={**official,'methodology_id':'nasdaq-breadth-v3',
         'symbols':sorted(membership_on(books,day)),
         'membership_basis':'historical_effective_date_membership_reconstructed'}
    breadth,coverage=calculate(prices[symbols(books)],cfg,member_mask)
    return prices,data,breadth,coverage,books,groups,cfg,manifest,checks


def assemble(prices,data,breadth,coverage,groups):
    """Same documented weights/rounding as the active scorers, past data only."""
    frame=pd.DataFrame(index=prices.index)
    themes=[g['primary'] for g in groups if g['category']=='theme']
    markets=[g['primary'] for g in groups if g['category']=='market']
    returns={n:100*(prices/prices.shift(n)-1) for n in [5,21,63,126]}
    theme_prices=prices[themes]
    ma=[theme_prices.ewm(span=n,adjust=True).mean() for n in [10,20]]+[theme_prices.rolling(50).mean()]
    parts=[(100*theme_prices.gt(avg).sum(axis=1)/len(themes)).where((theme_prices.notna()&avg.notna()).all(axis=1)).round(1) for avg in ma]
    frame['regime_breadth']=(.4*parts[0]+.35*parts[1]+.25*parts[2]).round(1)
    lower=[];upper=[]
    for avg in ma:
        valid=theme_prices.notna()&avg.notna()
        winners=(theme_prices.gt(avg)&valid).sum(axis=1)
        missing=(~valid).sum(axis=1)
        lower.append((100*winners/len(themes)).round(1))
        upper.append((100*(winners+missing)/len(themes)).round(1))
    frame['regime_breadth_lower']=(.4*lower[0]+.35*lower[1]+.25*lower[2]).round(1)
    frame['regime_breadth_upper']=(.4*upper[0]+.35*upper[1]+.25*upper[2]).round(1)
    positive=[(100*returns[n][markets].gt(0).sum(axis=1)/len(markets)).where(returns[n][markets].notna().all(axis=1)).round(1) for n in [5,21,63]]
    frame['regime_momentum']=(sum(positive)/3).round(1)
    environment=[(100*returns[n][themes].gt(returns[n].SPY,axis=0).sum(axis=1)/len(themes)).where(returns[n][themes+['SPY']].notna().all(axis=1)) for n in [21,63,126]]
    frame['regime_environment']=(.4*environment[0]+.3*environment[1]+.3*environment[2]).round(1)
    env_lower=[];env_upper=[]
    for n in [21,63,126]:
        valid=returns[n][themes].notna() & pd.DataFrame({s:returns[n].SPY.notna() for s in themes})
        winners=(returns[n][themes].gt(returns[n].SPY,axis=0)&valid).sum(axis=1)
        env_lower.append(100*winners/len(themes))
        env_upper.append(100*(winners+(~valid).sum(axis=1))/len(themes))
    frame['regime_environment_lower']=(.4*env_lower[0]+.3*env_lower[1]+.3*env_lower[2]).round(1)
    frame['regime_environment_upper']=(.4*env_upper[0]+.3*env_upper[1]+.3*env_upper[2]).round(1)
    q=prices.QQQ;ema10=q.ewm(span=10,adjust=True).mean();ema20=q.ewm(span=20,adjust=True).mean()
    sma50=q.rolling(50).mean();sma200=q.rolling(200).mean()
    frame['qqq_trend']=(25*q.gt(ema10)+25*q.gt(ema20)+20*ema10.gt(ema20)+15*q.gt(sma50)+15*q.gt(sma200)).where(sma200.notna())
    frame['qqq_breadth']=(.25*breadth.ema10.round(1)+.35*breadth.ema21.round(1)+.25*breadth.sma50.round(1)+.15*breadth.sma200.round(1)).round(1)
    frame['qqq_mco']=breadth.mco_zscore.round(2).map(lambda v:calc_mco_score(v) if pd.notna(v) else None)
    frame['qqq_mcsi']=[calc_mcsi_score(z,s,{'level':.7,'trend':.3}) if pd.notna(z) and pd.notna(s) else None for z,s in zip(breadth.summation_zscore.round(2),breadth.summation_zscore_sma10.round(2))]
    hl=[]
    for i in range(len(breadth)):
        start=max(0,i-119);values=breadth.hl_osc.iloc[start:i+1];counts=coverage.high_low.iloc[start:i+1]
        hl.append(calc_high_low_score(values.tolist(),int(counts.iloc[-1]),120,counts.tolist()) if values.notna().all() and counts.gt(0).all() else None)
    frame['qqq_high_low']=hl
    for model,prefix in [('qqq_health','qqq'),('market_regime','regime')]:
        frame[model]=weighted_score(frame,prefix,BASE_WEIGHTS[model])
        frame[model+'_lower']=weighted_score(frame,prefix,BASE_WEIGHTS[model],bound='lower')
        frame[model+'_upper']=weighted_score(frame,prefix,BASE_WEIGHTS[model],bound='upper')
    for symbol,prefix in [('QQQ','qqq'),('SPY','spy')]:
        for horizon in [5,21,63]:
            labels=forward_outcomes(prices[symbol],data[symbol].l.reindex(prices.index),horizon)
            frame[f'{prefix}_return_{horizon}']=labels['return']
            frame[f'{prefix}_adverse_{horizon}']=labels.adverse_excursion
        frame[prefix+'_current_drawdown_63']=100*(prices[symbol]/prices[symbol].rolling(63).max()-1)
    frame['label_end_21']=pd.Series(frame.index,index=frame.index).shift(-21)
    return frame


def weighted_score(frame,prefix,weights,bound=None):
    columns={k:f'{prefix}_{k}_{bound}' if bound and f'{prefix}_{k}_{bound}' in frame else f'{prefix}_{k}' for k in weights}
    return sum(frame[columns[k]]*w for k,w in weights.items()).where(frame[list(columns.values())].notna().all(axis=1)).round(1)


def fixed_splits(frame):
    train=frame.loc[(frame.index>='2023-01-01')&(frame.index<='2024-12-31')&(frame.label_end_21<'2025-01-01')]
    validation=frame.loc[(frame.index>='2025-01-01')&(frame.index<='2025-12-31')&(frame.label_end_21<'2026-01-01')]
    subsequent=frame.loc[(frame.index>='2026-01-01')&frame.label_end_21.notna()]
    return {'training':train,'validation':validation,'subsequent_test':subsequent}


def metrics(frame,score,cutoff,prefix):
    lower=score+'_lower';upper=score+'_upper';outcome=f'{prefix}_adverse_21'
    if lower not in frame or upper not in frame:
        return risk_metrics(frame[[score,outcome]].rename(columns={outcome:'adverse_excursion'}),score,cutoff)
    valid=frame[[lower,upper,outcome]].dropna();risk=valid[outcome].le(-5)
    certain=valid[upper].lt(cutoff);possible=valid[lower].lt(cutoff)
    tp=int((risk&certain).sum());fn=int((risk&~certain).sum())
    tn=int((~risk&~possible).sum());fp=int((~risk&possible).sum())
    n_risk=int(risk.sum());n_safe=len(valid)-n_risk
    lo=(tp/n_risk+tn/n_safe)/2 if n_risk and n_safe else None
    hi=(int((risk&possible).sum())/n_risk+int((~risk&~certain).sum())/n_safe)/2 if n_risk and n_safe else None
    return {'observations':len(valid),'downside_events':n_risk,'warnings':int(certain.sum()),
            'warnings_upper_bound':int(possible.sum()),'uncertain_classifications':int((possible&~certain).sum()),
            'true_positive':tp,'false_negative':fn,'true_negative':tn,'false_positive':fp,
            'balanced_accuracy':round(lo,4) if lo is not None else None,
            'balanced_accuracy_upper_bound':round(hi,4) if hi is not None else None}


def select_candidate(training,model):
    prefix='qqq' if model=='qqq_health' else 'regime';outcome='qqq' if model=='qqq_health' else 'spy'
    baseline=40 if model=='qqq_health' else 30
    results=[]
    for number,weights in enumerate(CANDIDATE_WEIGHTS[model]):
        scored=training.assign(candidate=weighted_score(training,prefix,weights),
                               candidate_lower=weighted_score(training,prefix,weights,'lower'),
                               candidate_upper=weighted_score(training,prefix,weights,'upper'))
        for cutoff in range(10,71,5):
            item=metrics(scored,'candidate',cutoff,outcome)
            if item['balanced_accuracy'] is not None:
                results.append({'weights':weights,'cutoff':cutoff,'weight_candidate':number,**item})
    if not results:raise ValueError('No valid calibration candidate')
    return max(results,key=lambda x:(x['balanced_accuracy'],x['weight_candidate']==0,-abs(x['cutoff']-baseline))),results


def block_bootstrap_difference(frame,baseline,candidate,baseline_cutoff,candidate_cutoff,prefix,repeats=500):
    usable=frame[[baseline,candidate,f'{prefix}_adverse_21']].dropna()
    if len(usable)<42:return [None,None]
    rng=np.random.default_rng(20261128);differences=[];n=len(usable)
    for _ in range(repeats):
        starts=rng.integers(0,max(1,n-21+1),size=(n+20)//21)
        index=np.concatenate([np.arange(s,min(n,s+21)) for s in starts])[:n]
        sample=usable.iloc[index]
        a=metrics(sample,baseline,baseline_cutoff,prefix)['balanced_accuracy']
        b=metrics(sample,candidate,candidate_cutoff,prefix)['balanced_accuracy']
        if a is not None and b is not None:differences.append(b-a)
    return [round(float(v),4) for v in np.quantile(differences,[.025,.975])] if differences else [None,None]


def evaluate(frame,model,chosen):
    prefix='qqq' if model=='qqq_health' else 'regime';outcome='qqq' if model=='qqq_health' else 'spy'
    baseline_cutoff=40 if model=='qqq_health' else 30
    scored=frame.assign(candidate=weighted_score(frame,prefix,chosen['weights']),
                        candidate_lower=weighted_score(frame,prefix,chosen['weights'],'lower'),
                        candidate_upper=weighted_score(frame,prefix,chosen['weights'],'upper'))
    parts=fixed_splits(scored);report={}
    for name,part in parts.items():
        valid=part.dropna(subset=[model+'_lower',model+'_upper','candidate_lower','candidate_upper',f'{outcome}_adverse_21'])
        report[name]={'dates':[valid.index[0],valid.index[-1]] if len(valid) else [],
                      'disjoint_windows':len(valid)//21,
                      'baseline':metrics(valid,model,baseline_cutoff,outcome),
                      'candidate':metrics(valid,'candidate',chosen['cutoff'],outcome)}
    interval=block_bootstrap_difference(parts['validation'],model,'candidate',baseline_cutoff,chosen['cutoff'],outcome)
    reasons=[]
    if report['training']['disjoint_windows']<20 or report['validation']['disjoint_windows']<10:reasons.append('insufficient_independent_windows')
    if interval[0] is None or interval[0]<=0:reasons.append('validation_improvement_not_established_by_block_bootstrap')
    test=report['subsequent_test']
    if test['candidate']['balanced_accuracy'] is None or test['baseline']['balanced_accuracy'] is None or test['candidate']['balanced_accuracy']<test['baseline']['balanced_accuracy']:
        reasons.append('subsequent_test_does_not_improve_baseline')
    # The 45 ETF references were selected now. A retrospective diagnostic of
    # this fixed model is useful, but cannot establish a historical ETF-selection
    # strategy or replace the separately required forward acceptance sessions.
    if model=='market_regime':reasons.append('theme_selection_is_current_fixed_universe_requires_forward_acceptance')
    return {'model':model,'chosen_using_training_only':chosen,'intervals':report,
            'validation_paired_block_bootstrap_95pct_difference':interval,
            'parameter_promotion_allowed':not reasons,'retain_baseline_reasons':reasons,
            'baseline_cutoff':baseline_cutoff,'baseline_weights':BASE_WEIGHTS[model]}


def run(store,output):
    prices,data,breadth,coverage,books,groups,cfg,manifest,checks=load_history(store)
    frame=assemble(prices,data,breadth,coverage,groups)
    train=fixed_splits(frame)['training'];chosen={};all_candidates={}
    for model in BASE_WEIGHTS:chosen[model],all_candidates[model]=select_candidate(train,model)
    # Archive the frozen selection BEFORE computing any validation/test result.
    output.parent.mkdir(parents=True,exist_ok=True)
    selected_path=output.with_name(output.stem+'-selected.json')
    selected_path.write_text(json.dumps(chosen,indent=2)+'\n',encoding='utf8')
    reports={model:evaluate(frame,model,chosen[model]) for model in BASE_WEIGHTS}
    payload={'as_of_date':manifest['as_of_date'],'eod_version':manifest['version'],
             'status':'multi_year_retrospective_calibration_completed',
             'training_years':[2023,2024],'validation_year':2025,'subsequent_test_year':2026,
             'subsequent_test_is_retrospective_not_an_untouched_live_test':True,
             'weights_changed':False,'thresholds_changed':False,
             'sessions':len(frame),'history_dates':[frame.index[0],frame.index[-1]],
             'membership_sources':[{k:b[k] for k in ['year','source','sha256']} for b in books],
             'selected_parameters_sha256':hashlib.sha256(selected_path.read_bytes()).hexdigest(),
             'primary_target':'at_least_5pct_adverse_excursion_in_next_21_sessions',
             'target_is_a_diagnostic_not_the_definition_of_current_market_health':True,
             'reports':reports,
             'latest':{k:float(v) if pd.notna(v) else None for k,v in frame.iloc[-1].items() if k!='label_end_21'},
             'data_quality':{'current_price_series_crosschecked':len(checks),'historical_membership':True,
                             'etf_theme_universe_fixed_by_design':True,
                             'missing_historical_etf_data_is_bounded_not_imputed':True,
                             'training_max_regime_interval_width':float((train.market_regime_upper-train.market_regime_lower).max())}}
    payload['decision']='retain_existing_weights_and_state_thresholds'
    payload['forecast_claim']='No reliable prediction of subsequent drawdowns established. Scores describe the current market state.'
    payload['breadth_reference_diagnostics']={}
    for key in ['mco_zscore','summation_zscore']:
        payload['breadth_reference_diagnostics'][key]={}
        for phase,start,end in [('training','2023-01-01','2024-12-31'),('validation','2025-01-01','2025-12-31'),('subsequent_test','2026-01-01',manifest['as_of_date'])]:
            values=breadth.loc[start:end,key].dropna()
            payload['breadth_reference_diagnostics'][key][phase]={'n':len(values),'q025':round(float(values.quantile(.025)),3),
                'median':round(float(values.median()),3),'q975':round(float(values.quantile(.975)),3),
                'fraction_outside_two_sigma':round(float(values.abs().gt(2).mean()),4)}
    output.write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8')
    frame.to_csv(output.with_suffix('.csv'),index_label='date')
    cfg['symbols']=sorted(membership_on(books,manifest['as_of_date']))
    current=export(breadth,coverage,cfg,day=manifest['as_of_date'],version=manifest['version'])
    current['meta']['historical_membership_sources']=payload['membership_sources']
    current['meta']['calibration_price_history_start']=frame.index[0]
    current['meta']['historical_membership_reconstructed']=True
    output.with_name('nasdaq_breadth_historical.json').write_text(json.dumps(current,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n',encoding='utf8')
    return payload


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--summary-output',type=Path,help='Optional local aggregate report; contains no underlying individual prices')
    args=parser.parse_args();report=run(args.store,args.output)
    if args.summary_output:
        args.summary_output.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'status':report['status'],'sessions':report['sessions'],
                     'models':{k:{'cutoff':v['chosen_using_training_only']['cutoff'],
                                  'promotion':v['parameter_promotion_allowed'],'reasons':v['retain_baseline_reasons']} for k,v in report['reports'].items()}}))
