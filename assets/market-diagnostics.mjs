import {fmt,signed,tone,escape} from './dashboard-charts.mjs?v=20261129b';

const card=(title,value,detail='',numeric=null,help='')=>{
  if(!value||value.includes('—')||value==='Nicht verfügbar')return '';
  const heading=`<h2>${escape(title)}</h2>`;
  return `<article class="card">${help?`<div class="breadth-title">${heading}${help}</div>`:heading}<div class="metric-value ${tone(numeric)}">${escape(value)}</div>${detail?`<p class="metric-description">${escape(detail)}</p>`:''}</article>`;
};
const percent=v=>v==null?'—':fmt(v)+' %';
const change=v=>signed(v,' PP');
const changes=entries=>entries.filter(([,v])=>typeof v==='number'&&Number.isFinite(v)).map(([label,v])=>`${label} ${change(v)}`).join(' · ');
const scoreValue=v=>typeof v==='number'&&Number.isFinite(v)&&v>=0&&v<=100;
const regimeStates={'STRONG OFFENSIVE':'strong-offensive',OFFENSIVE:'offensive',SELECTIVE:'selective',DEFENSIVE:'defensive','RISK OFF':'risk-off'};
const regimeTactics={
  'STRONG OFFENSIVE':['Stark offensiv','Erhöhtes Risiko. Bestehende Positionen können aufgestockt und mehrere neue Positionen am selben Handelstag eröffnet werden.'],
  OFFENSIVE:['Offensiv','Wenn bisherige Positionen gut laufen, sind neue Positionen und zusätzliches Risiko möglich.'],
  SELECTIVE:['Selektiv','Bei gutem Verlauf das investierte Kapital schrittweise erhöhen und das Risiko normal bis reduziert halten.'],
  DEFENSIVE:['Defensiv','Risiko reduzieren und gezielt handeln. Erst bei gutem Verlauf das Risiko wieder erhöhen.'],
  'RISK OFF':['Risiko meiden','Liquidität bevorzugen. Wenn gehandelt wird, dann nur mit kleinen Einstiegspositionen.'],
};

export function regimeScore(regime){
  const components=[['breadth','Marktbreite'],['momentum','Marktdynamik'],['narrative_environment','Themenstärke']];
  const ready=scoreValue(regime?.score)&&Object.hasOwn(regimeStates,regime?.state)&&components.every(([key])=>scoreValue(regime.components?.[key]?.score));
  if(!ready)return '';
  const value=fmt(regime.score),tactic=regimeTactics[regime.state];
  const state=`<span class="regime-score-badge is-${regimeStates[regime.state]}">${escape(tactic[0])}</span>`;
  const comparisons=[
    ['Zum Vortag',regime.comparisons?.['1']??{score:regime.prev_score,delta:regime.score_delta}],
    ['Zur Vorwoche (5 Handelstage)',regime.comparisons?.['5']],
  ];
  const delta=comparisons.map(([label,prior])=>{
    if(!scoreValue(prior?.score)||!Number.isFinite(prior?.delta))return '';
    const date=/^\d{4}-\d{2}-\d{2}$/.test(prior.date??'')?prior.date.split('-').reverse().join('.'):'';
    const title=date?` title="${date} · ${fmt(prior.score)} Punkte"`:'';
    return `<span class="regime-score-delta"${title}>${label} <strong class="${tone(prior.delta)}">${signed(prior.delta)} Pkt.</strong></span>`;
  }).join('');
  const bars=components.map(([key,label])=>{
    const score=regime?.components?.[key]?.score,valid=scoreValue(score);
    return `<div class="regime-score-component"><span>${label}</span><div class="regime-score-track" ${valid?`role="meter" aria-label="${label}" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${score}"`:''}>${valid?`<i style="width:${score}%"></i>`:''}</div><b>${fmt(valid?score:null)}</b></div>`;
  }).join('');
  const breadthCount=regime?.components?.breadth?.total_etfs,marketCount=regime?.components?.momentum?.total_etfs;
  const coverage=regime?.components?.narrative_environment?.coverage_by_horizon;
  const basis=Number.isInteger(breadthCount)&&breadthCount>0&&Number.isInteger(marketCount)&&marketCount>0?
    `<p class="metric-description">${breadthCount} ETFs · ${marketCount} Markt-ETFs${coverage?`<br>Vergleich mit SPY: ${['1m','3m','6m'].map(h=>{const c=coverage[h];return c&&Number.isInteger(c.ready_themes)&&Number.isInteger(c.total_themes)&&c.ready_themes>=0&&c.ready_themes<=c.total_themes?`${h.toUpperCase()} ${c.ready_themes}/${c.total_themes}`:`${h.toUpperCase()} —`;}).join(' · ')}`:''}</p>`:'';
  const vix=regime?.vix,hasVix=typeof vix?.price==='number'&&Number.isFinite(vix.price)&&vix.price>0;
  const tactics=tactic?`<section class="regime-tactics" aria-label="Taktisches Vorgehen"><h3>Empfohlenes Vorgehen</h3><div class="regime-tactic-current"><strong>${escape(tactic[0])}</strong><span>${escape(tactic[1])}</span></div><h3>Taktisches Vorgehen</h3><dl class="regime-tactic-rows">${Object.entries(regimeTactics).map(([key,[label,description]])=>`<div${key===regime.state?' class="is-current" aria-current="true"':''}><dt>${escape(label)}</dt><dd>${escape(description)}</dd></div>`).join('')}</dl></section>`:'';
  return `<article class="card regime-score-card" aria-label="Punktestand des Momentum-Regimes"><h2>Punktestand</h2><div class="regime-score-heading"><strong>${value}</strong><span class="regime-score-scale">/ 100</span>${state}${delta}</div><div class="regime-score-components">${bars}</div>${basis}${hasVix?`<div class="regime-score-context"><span>VIX <b>${fmt(vix.price,2)}</b></span>${vix.zone?`<span class="regime-vix-zone">${escape(vix.zone)}</span>`:''}</div>`:''}${tactics}</article>`;
}

export function momentumRegimePanels(d){
  if(!d)return card('Momentum Regime','Nicht verfügbar');
  const b=d.nasdaq_participation??{},s=d.sectors??{};
  return card('QQQ · 1W',signed(d.qqq?.return_5_pct,' %'),'',d.qqq?.return_5_pct)+
    card('SPY · 1W',signed(d.spy?.return_5_pct,' %'),'',d.spy?.return_5_pct)+
    card('RSP gegenüber SPY · 1M',change(d.rsp_vs_spy_1m_pp),'',d.rsp_vs_spy_1m_pp)+
    card('Nasdaq 100 · über SMA50',percent(b.sma50_pct),changes([['5T',b.delta_5_pp],['20T',b.delta_20_pp]]))+
    card('Nasdaq 100 · über SMA200',percent(b.sma200_pct),changes([['20T',b.sma200_delta_20_pp]]))+
    card('Alle ETFs · über SMA50',percent(s.above_sma50_pct),changes([['5T',s.delta_5_pp],['20T',s.delta_20_pp]]));
}

export function breadthPanels(d,help=()=>''){
  if(!d)return card('Marktbreite','Nicht verfügbar');
  const b=d.nasdaq_participation??{};
  return card('Nasdaq 100 · über SMA50',percent(b.sma50_pct),changes([['5T',b.delta_5_pp],['20T',b.delta_20_pp]]),null,help('sma50','summary-ndx-sma50'))+
    card('Nasdaq 100 · über SMA200',percent(b.sma200_pct),changes([['20T',b.sma200_delta_20_pp]]),null,help('sma200','summary-ndx-sma200'))+
    card('Alle ETFs · über SMA50',percent(d.sectors?.above_sma50_pct),'',null,help('sma50','summary-etf-sma50'));
}
