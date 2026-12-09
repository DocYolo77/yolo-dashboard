import {fmt,signed,tone,escape} from './dashboard-charts.mjs?v=20261208d';

export const finite=v=>typeof v==='number'&&Number.isFinite(v);
export const optionalNumber=(value,{digits=1,suffix='',sign=false}={})=>finite(value)?(sign?signed(value,suffix):fmt(value,digits)+suffix):'';
const metric=(label,value,note='')=>`<article class="card"><h2>${escape(label)}</h2><div class="metric-value">${escape(value)}</div>${note?`<p class="metric-description">${escape(note)}</p>`:''}</article>`;

export function globalMarkets(tables={}){
  const names={futures:'US Futures',europe:'Europa',global:'Globale Indizes',crypto:'Krypto',commodities:'Rohstoffe'};
  const changes=[['d1_pct','1T'],['w1_pct','1W'],['hi52w_pct','52W-Hoch'],['ytd_pct','YTD']];
  return Object.entries(names).map(([key,title])=>{
    const rows=(tables[key]??[]).filter(row=>finite(row.price)&&row.price>0);
    if(!rows.length)return '';
    const columns=changes.filter(([key])=>rows.some(row=>finite(row[key])));
    return `<article class="card"><h2>${title}</h2><div class="table-scroll"><table><thead><tr><th>Markt</th><th>Kursstand</th><th>Kurs</th>${columns.map(([,label])=>`<th>${label}</th>`).join('')}</tr></thead><tbody>${rows.map(row=>`<tr><td>${escape(row.name??row.symbol)}</td><td>${escape(row.as_of_date??'')}${row.provisional?' · vorläufig':''}</td><td>${fmt(row.price,2)}</td>${columns.map(([key])=>`<td class="${tone(row[key])}">${optionalNumber(row[key],{sign:true,suffix:' %'})}</td>`).join('')}</tr>`).join('')}</tbody></table></div></article>`;
  }).join('');
}

export function sentimentPanels(sentiment={}){
  const fg=sentiment.fear_greed,ratio=sentiment.put_call;
  return (finite(fg?.score)?metric('Fear & Greed',fmt(fg.score,0),fg.rating??''):'')+
    (finite(ratio)?metric('Put/Call Ratio',fmt(ratio,2)):'');
}

export function priceStructure(prices={}){
  const quotes=[['close','Schlusskurs'],['ema10','EMA10'],['ema20','EMA20'],['sma50','SMA50'],['sma200','SMA200'],['atr14','ATR14']];
  const distances=[['dist_ema10_pct','Abstand EMA10'],['dist_ema20_pct','Abstand EMA20'],['atr_extension','50-SMA (D) - ATR ext.']];
  return quotes.filter(([key])=>finite(prices[key])).map(([key,label])=>`<div><p class="metric-description">${label}</p><p>${fmt(prices[key],2)} USD</p></div>`).join('')+
    distances.filter(([key])=>finite(prices[key])).map(([key,label])=>`<div><p class="metric-description">${label}</p><p class="${tone(prices[key])}">${signed(prices[key],key==='atr_extension'?'':' %')}</p></div>`).join('');
}

export function benchmarkTable(benchmarks={}){
  const rows=Object.entries(benchmarks).filter(([,row])=>finite(row.c)&&row.c>0);
  if(!rows.length)return '';
  const averages=['ema10','ema20','sma50','sma200'].filter(key=>rows.some(([,row])=>finite(row[key])&&row[key]>0));
  return `<thead><tr><th>ETF</th><th>Kurs USD</th>${averages.map(key=>`<th>Abstand ${key.toUpperCase()}</th>`).join('')}</tr></thead><tbody>${rows.map(([symbol,row])=>`<tr><td>${escape(symbol)}</td><td>${fmt(row.c,2)}</td>${averages.map(key=>{const value=finite(row[key])&&row[key]>0?(row.c/row[key]-1)*100:null;return `<td class="${tone(value)}">${optionalNumber(value,{sign:true,suffix:' %'})}</td>`;}).join('')}</tr>`).join('')}</tbody>`;
}
