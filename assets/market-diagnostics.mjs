import {fmt,signed,tone,escape} from './dashboard-charts.mjs?v=20261129b';

const card=(title,value,detail='',numeric=null)=>`<article class="card"><h2>${escape(title)}</h2><div class="metric-value ${tone(numeric)}">${escape(value)}</div>${detail?`<p class="metric-description">${escape(detail)}</p>`:''}</article>`;
const percent=v=>v==null?'—':fmt(v)+' %';
const change=v=>signed(v,' PP');

export function momentumRegimePanels(d){
  if(!d)return card('Momentum Regime','Nicht verfügbar');
  const b=d.nasdaq_participation,s=d.sectors;
  return card('QQQ · 1W',signed(d.qqq?.return_5_pct,' %'),'',d.qqq?.return_5_pct)+
    card('SPY · 1W',signed(d.spy?.return_5_pct,' %'),'',d.spy?.return_5_pct)+
    card('RSP vs. SPY · 1M',change(d.rsp_vs_spy_1m_pp),'',d.rsp_vs_spy_1m_pp)+
    card('Nasdaq 100 · über SMA50',percent(b.sma50_pct),`5T ${change(b.delta_5_pp)} · 20T ${change(b.delta_20_pp)}`)+
    card('Nasdaq 100 · über SMA200',percent(b.sma200_pct),`20T ${change(b.sma200_delta_20_pp)}`)+
    card('US-Sektoren · über SMA50',percent(s.above_sma50_pct),`5T ${change(s.delta_5_pp)} · 20T ${change(s.delta_20_pp)}`);
}

export function breadthPanels(d){
  if(!d)return card('Marktbreite','Nicht verfügbar');
  const b=d.nasdaq_participation;
  return card('Nasdaq 100 · über SMA50',percent(b.sma50_pct),`5T ${change(b.delta_5_pp)} · 20T ${change(b.delta_20_pp)}`)+
    card('Nasdaq 100 · über SMA200',percent(b.sma200_pct),`20T ${change(b.sma200_delta_20_pp)}`)+
    card('US-Sektoren · über SMA50',percent(d.sectors.above_sma50_pct));
}
