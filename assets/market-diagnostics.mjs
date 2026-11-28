import {fmt,signed,tone,escape} from './dashboard-charts.mjs?v=20261128b';

const card=(title,value,note='',numeric=null)=>`<article class="card"><h2>${escape(title)}</h2><div class="metric-value diagnostic-state ${tone(numeric)}">${escape(value)}</div><p class="metric-description">${escape(note)}</p></article>`;
const percent=v=>v==null?'—':fmt(v)+' %';
const change=v=>signed(v,' PP');
const state=v=>v===true?'Darüber':v===false?'Darunter':'Unbekannt';
export const momentumLabel=m=>m?.status==='ready'?'Beobachtungen verfügbar':m?.status==='incomplete_prices'?'Kursdaten unvollständig':m?.status==='no_hits'?'Keine Treffer in der Auswahl':'Erfassung läuft';

export function momentumPanels(momentum){
  const m=momentum??{horizons:{}};
  const names={'1w':'1 Woche','1m':'1 Monat','3m':'3 Monate','6m':'6 Monate',union:'Alle kombiniert'};
  const tables=Object.entries(m.horizons??{}).map(([h,value])=>{
    if(!value.cohort_date)return card(`Fortsetzung nach ${h} Sitzungen`,'Noch offen','Noch keine rechtzeitig erfasste Auswahl mit vollständig vergangenem Beobachtungszeitraum.');
    return `<article class="card diagnostic-wide"><h2>Beobachtete Fortsetzung · ${escape(h)} Sitzungen</h2><p class="section-note">Auswahl ${escape(value.cohort_date)} · Einstieg zum Folge-Open ${escape(value.entry_date)} · Schluss ${escape(value.exit_date)}. Gleichgewichtet, ohne Handelskosten.</p><div class="table-scroll"><table><thead><tr><th>Screener</th><th>Titel</th><th>Im Plus</th><th>Ø Rendite</th><th>vs. SPY</th></tr></thead><tbody>${Object.entries(value.presets).map(([key,p])=>`<tr><td>${escape(names[key]??key)}</td><td>${p.priced_count}/${p.selected_count}</td><td>${p.status==='ready'?percent(p.positive_share_pct):p.status==='no_hits'?'Keine Treffer':'Kursdaten fehlen'}</td><td class="${tone(p.mean_return_pct)}">${signed(p.mean_return_pct,' %')}</td><td class="${tone(p.excess_spy_pp)}">${change(p.excess_spy_pp)}</td></tr>`).join('')}</tbody></table></div></article>`;
  }).join('');
  return card('Momentum-Umfeld',momentumLabel(m),`${m.archive_cohorts??0} datierte Auswahlen erfasst. Ergebnisse früherer Treffer, keine Prognosewahrscheinlichkeit.`)+tables+(m.late_capture_cohorts?`<p class="section-note diagnostic-wide">${m.late_capture_cohorts} nachträglich erfasste Auswahlen zählen nicht als rechtzeitig dokumentierte Beobachtungen.</p>`:'');
}

export function regimePanels(d,legacy){
  if(!d)return card('Market Regime','Nicht verfügbar','Der gemeinsame Diagnose-Export fehlt.');
  const b=d.nasdaq_participation;
  return card('Market Regime',d.regime.label,d.regime.reasons.join(' '))+
    card('US-Markttrend · SPY',d.spy.label,'Kurs gegenüber SMA50 und deren Veränderung über 20 Sitzungen.')+
    card('US-Sektoren über SMA50',percent(d.sectors.above_sma50_pct),`${d.sectors.total} Sektor-ETFs · 5T ${change(d.sectors.delta_5_pp)} · 20T ${change(d.sectors.delta_20_pp)}. Keine US-Einzeltitelbreite.`)+
    card('Nasdaq-Beteiligung',`${b.level} · ${b.direction}`,`${percent(b.sma50_pct)} über SMA50 · 5T ${change(b.delta_5_pp)} · 20T ${change(b.delta_20_pp)}.`)+
    card('RSP gegenüber SPY · 1M',change(d.rsp_vs_spy_1m_pp),'Differenz der Kursrenditen: gleichgewichteter gegenüber kapitalgewichtetem S&P 500.',d.rsp_vs_spy_1m_pp)+
    momentumPanels(d.momentum)+
    `<details class="card diagnostic-wide"><summary>Bisheriger Mischscore · Vergleichsstand</summary><p>${fmt(legacy?.score)} / 100. Die bisherige 45-Themen-Formel bleibt archiviert. Der sichtbare Zustand verwendet eine getrennte Trend-/Beteiligungsmatrix. Beide sind keine kalibrierten Gewinnwahrscheinlichkeiten.</p></details>`;
}

export function healthPanels(d,h){
  if(!d)return card('QQQ Health','Nicht verfügbar','Der gemeinsame Diagnose-Export fehlt.');
  const q=d.qqq,b=d.nasdaq_participation;
  return card('QQQ-Trend',q.label,`SMA50-Veränderung 20T: ${signed(q.ma_change_20_pct.sma50,' %')}.`)+
    card('Nasdaq-Titel über SMA50',percent(b.sma50_pct),`${b.valid_sma50}/${b.configured} gültige Vergleiche · ${b.level}.`)+
    card('Beteiligung · Veränderung',b.direction,`5T ${change(b.delta_5_pp)} · 20T ${change(b.delta_20_pp)}. Prozentpunkte, keine Rendite.`)+
    card('Nasdaq-Titel über SMA200',percent(b.sma200_pct),`${b.valid_sma200}/${b.configured} gültige Vergleiche · 20T ${change(b.sma200_delta_20_pp)}.`)+
    card('QQQ zu SMA200',state(q.above.sma200),'Langfristige Kurslage separat vom kurzfristigen Trend.')+
    card('QQQ · Abstand EMA20',signed(h?.price_structure?.dist_ema20_pct,' %'),'Einstiegsposition und Überdehnung sind unabhängig von der Marktgesundheit.',h?.price_structure?.dist_ema20_pct)+
    `<details class="card diagnostic-wide"><summary>Bisherige Health-Formel · Vergleichsstand</summary><p>${fmt(h?.score)} / 100. Trend 25 %, Nasdaq-Breite 30 %, McClellan 20 %, Summation 15 %, Hoch/Tief 10 %. Die verwandten Breite-Signale werden in der neuen Zustandsanzeige separat erklärt und nicht erneut zu einer Prognosezahl addiert.</p></details>`;
}

export function breadthPanels(d){
  if(!d)return card('Beteiligung','Nicht verfügbar');
  const b=d.nasdaq_participation;
  return card('Nasdaq über SMA50',percent(b.sma50_pct),`${b.valid_sma50}/${b.configured} gültige Vergleiche · ${b.level}.`)+
    card('Nasdaq · Veränderung',b.direction,`5T ${change(b.delta_5_pp)} · 20T ${change(b.delta_20_pp)}.`)+
    card('US-Sektoren über SMA50',percent(d.sectors.above_sma50_pct),`${d.sectors.total} Sektor-ETFs. Dies ist eine Sektorperspektive, keine vollständige US-Aktienbreite.`);
}
