"""Explain market state with separate trend, participation, change and outcomes."""
import json
import math
from pathlib import Path

CONFIG=Path(__file__).resolve().parents[1]/'config/market_diagnostics.json'


def finite(value):return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)


def delta(values,lag):
    return round(values[-1]-values[-lag-1],2) if len(values)>lag and finite(values[-1]) and finite(values[-lag-1]) else None


def trend(chart,day):
    if not chart:raise ValueError('Required trend chart is missing')
    if chart.get('as_of_date')!=day:raise ValueError('Trend chart has a different session')
    bars=chart['bars'];dates=[b['date'] for b in bars]
    if not dates or dates!=sorted(set(dates)) or dates[-1]!=day:raise ValueError('Trend history is stale or unordered')
    last=bars[-1];close=last.get('c')
    if not finite(close) or close<=0:raise ValueError('Invalid trend close')
    above={k:close>last[k] if finite(close) and finite(last.get(k)) and last[k]>0 else None for k in ('ema10','ema20','sma50','sma200')}
    slope={k:round(100*(last[k]/bars[-21][k]-1),3) if len(bars)>20 and finite(last.get(k)) and finite(bars[-21].get(k)) and bars[-21][k]>0 else None for k in ('sma50','sma200')}
    up=above['sma50'] is True and finite(slope['sma50']) and slope['sma50']>0
    down=above['sma50'] is False and finite(slope['sma50']) and slope['sma50']<0
    state='uptrend' if up else 'downtrend' if down else 'sideways' if finite(slope['sma50']) and above['sma50'] is not None else 'unavailable'
    previous=bars[-6].get('c') if len(bars)>5 else None
    peak=max((b['c'] for b in bars[-63:] if finite(b.get('c'))),default=None)
    return {'state':state,'label':{'uptrend':'Aufwärtstrend','downtrend':'Abwärtstrend','sideways':'Übergang / Seitwärts','unavailable':'Daten unvollständig'}[state],
            'close':close,'above':above,'ma_change_20_pct':slope,
            'return_5_pct':round(100*(close/previous-1),3) if finite(close) and finite(previous) and previous>0 else None,
            'drawdown_63_pct':round(100*(close/peak-1),3) if finite(close) and finite(peak) and peak>0 else None}


def sector_breadth(groups,chart_loader,calendar,day):
    sectors=[g for g in groups if g['category']=='sector'];histories={}
    for g in sectors:
        chart=chart_loader(g['primary'])
        if chart is None or chart.get('as_of_date')!=day:raise ValueError('Sector chart date differs from pinned session')
        histories[g['primary']]={b['date']:b for b in chart['bars'] if b['date']<=day}
    series=[]
    for date in calendar[-120:]:
        values=[]
        for g in sectors:
            b=histories[g['primary']].get(date,{})
            if finite(b.get('c')) and finite(b.get('sma50')) and b['sma50']>0:values.append(b['c']>b['sma50'])
        series.append(round(100*sum(values)/len(sectors),2) if sectors and len(values)==len(sectors) else None)
    return {'basis':'eleven_us_sector_etfs_not_us_stock_breadth','symbols':[g['primary'] for g in sectors],
            'total':len(sectors),'above_sma50_pct':series[-1] if series else None,
            'delta_5_pp':delta(series,5),'delta_20_pp':delta(series,20),'dates':calendar[-120:],'history':series}


def regime_state(spy,nasdaq,sectors,config):
    level=nasdaq['sma50_pct'];change=nasdaq['delta_5_pp'];medium=nasdaq['delta_20_pp'];sector=sectors['above_sma50_pct']
    if spy['state']=='unavailable' or not all(finite(v) for v in (level,change,medium,sector)):
        return {'state':'unavailable','label':'Daten unvollständig','reasons':['Trend oder Beteiligung ist nicht vollständig verfügbar.']}
    limit=config['breadth_change_pp']
    if (spy['drawdown_63_pct'] is not None and spy['drawdown_63_pct']<=config['recovery_drawdown_pct']
            and spy['return_5_pct'] is not None and spy['return_5_pct']>0 and change>=limit and spy['state']!='uptrend'):
        return {'state':'early_recovery','label':'Frühe Erholung','reasons':['Positive 5T-Indexrendite nach deutlichem Rückgang.','Nasdaq-Beteiligung nimmt zu; stabiler Aufwärtstrend noch nicht bestätigt.']}
    if spy['state']=='downtrend' and level<config['breadth_low_pct'] and medium<=-limit:
        return {'state':'stress','label':'Stress / Abwärtstrend','reasons':['SPY unter fallender SMA50.','Wenige Nasdaq-Titel über SMA50; Beteiligung nimmt über 20 Sitzungen ab.']}
    if spy['state']=='uptrend':
        if min(level,sector)>=config['breadth_high_pct'] and change>-limit:
            return {'state':'broad_uptrend','label':'Breiter Aufwärtstrend','reasons':['SPY über steigender SMA50.','Breite Beteiligung der Nasdaq-Titel und der US-Sektoren.']}
        return {'state':'selective_leadership','label':'Selektive Führung','reasons':['SPY bleibt über steigender SMA50.','Beteiligung ist schmal oder nimmt kurzfristig ab.']}
    if spy['state']=='downtrend':return {'state':'downtrend','label':'Abwärtstrend','reasons':['SPY liegt unter fallender SMA50.','Beteiligung und ihre Veränderung werden getrennt ausgewiesen.']}
    return {'state':'rotation','label':'Übergang / Rotation','reasons':['Kurslage und SMA50-Steigung ergeben keinen eindeutigen Trend.']}


def build(day,version,nasdaq,groups,chart_loader,calendar,momentum):
    config=json.loads(CONFIG.read_text(encoding='utf8'))
    if nasdaq['meta']['as_of_date']!=day or nasdaq['meta']['eod_version']!=version:raise ValueError('Diagnostic breadth revision mismatch')
    if momentum.get('as_of_date')!=day:raise ValueError('Diagnostic momentum date mismatch')
    histories=nasdaq.get('kma_history',{});sma50=histories.get('sma50',[]);sma200=histories.get('sma200',[])
    participation={'basis':'nasdaq_100_historical_members','sma50_pct':sma50[-1] if sma50 else None,
                   'sma200_pct':sma200[-1] if sma200 else None,'delta_5_pp':delta(sma50,5),'delta_20_pp':delta(sma50,20),
                   'sma200_delta_20_pp':delta(sma200,20),'valid_sma50':nasdaq['coverage_now']['sma50'],
                   'valid_sma200':nasdaq['coverage_now']['sma200'],'configured':nasdaq['meta']['configured_components']}
    change=participation['delta_5_pp'];level=participation['sma50_pct']
    participation['direction']='zunehmend' if finite(change) and change>=config['breadth_change_pp'] else 'abnehmend' if finite(change) and change<=-config['breadth_change_pp'] else 'stabil' if finite(change) else 'unbekannt'
    participation['level']='breit' if finite(level) and level>=config['breadth_high_pct'] else 'schmal' if finite(level) and level<config['breadth_low_pct'] else 'gemischt' if finite(level) else 'unbekannt'
    qqq=trend(chart_loader('QQQ'),day);spy=trend(chart_loader('SPY'),day)
    sectors=sector_breadth(groups,chart_loader,calendar,day)
    reference={s:chart_loader(s) for s in ('RSP','SPY')};returns={}
    for s,chart in reference.items():
        by_date={b['date']:b['c'] for b in chart['bars']};a=by_date.get(calendar[-22]) if len(calendar)>=22 else None;b=by_date.get(day)
        returns[s]=100*(b/a-1) if finite(a) and a>0 and finite(b) else None
    rsp_spy=round(returns['RSP']-returns['SPY'],3) if all(finite(v) for v in returns.values()) else None
    return {'meta':{'as_of_date':day,'eod_version':version,'methodology_id':config['methodology_id'],
                    'predictive_validity_established':False,'threshold_status':config['threshold_status']},
            'qqq':qqq,'spy':spy,'nasdaq_participation':participation,'sectors':sectors,
            'rsp_vs_spy_1m_pp':rsp_spy,'regime':regime_state(spy,participation,sectors,config),
            'momentum':momentum,'rules':config,
            'interpretation':'Trend, participation, change and realized screener outcomes are separate. No probability of future profit is asserted.'}
