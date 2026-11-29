import {fmt,signed,tone,escape} from './dashboard-charts.mjs?v=20261129b';

const card=(title,value,detail='',numeric=null)=>`<article class="card"><h2>${escape(title)}</h2><div class="metric-value ${tone(numeric)}">${escape(value)}</div>${detail?`<p class="metric-description">${escape(detail)}</p>`:''}</article>`;
const percent=v=>v==null?'—':fmt(v)+' %';
const change=v=>signed(v,' PP');
const scoreValue=v=>typeof v==='number'&&Number.isFinite(v)&&v>=0&&v<=100;
const regimeStates={'STRONG OFFENSIVE':'strong-offensive',OFFENSIVE:'offensive',SELECTIVE:'selective',DEFENSIVE:'defensive','RISK OFF':'risk-off'};

export function regimeScore(regime){
  const components=[['breadth','Breadth'],['momentum','Momentum'],['narrative_environment','Narratives']];
  const ready=scoreValue(regime?.score)&&Object.hasOwn(regimeStates,regime?.state)&&components.every(([key])=>scoreValue(regime.components?.[key]?.score));
  const value=ready?fmt(regime.score):'—';
  const state=ready?`<span class="regime-score-badge is-${regimeStates[regime.state]}">${escape(regime.state)}</span>`:'';
  const delta=ready&&scoreValue(regime.prev_score)&&Number.isFinite(regime.score_delta)?`<span class="regime-score-delta ${tone(regime.score_delta)}">${signed(regime.score_delta)} vs. Vortag</span>`:'';
  const bars=components.map(([key,label])=>{
    const score=regime?.components?.[key]?.score,valid=scoreValue(score);
    return `<div class="regime-score-component"><span>${label}</span><div class="regime-score-track" ${valid?`role="meter" aria-label="${label}" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${score}"`:''}>${valid?`<i style="width:${score}%"></i>`:''}</div><b>${fmt(valid?score:null)}</b></div>`;
  }).join('');
  const vix=regime?.vix,hasVix=typeof vix?.price==='number'&&Number.isFinite(vix.price)&&vix.price>0;
  return `<article class="card regime-score-card" aria-label="Regime-Score"><h2>Regime-Score</h2><div class="regime-score-heading"><strong>${value}</strong><span class="regime-score-scale">/ 100</span>${state}${delta}</div><div class="regime-score-components">${bars}</div>${hasVix?`<div class="regime-score-context"><span>VIX <b>${fmt(vix.price,2)}</b></span>${vix.zone?`<span class="regime-vix-zone">${escape(vix.zone)}</span>`:''}</div>`:''}</article>`;
}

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
