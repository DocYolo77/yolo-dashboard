import {breadthPanels} from './market-diagnostics.mjs?v=202612r6';
import {historyChart,loadOverview,fmt,tone,escape} from './dashboard-charts.mjs?v=20261217c';
import {finite,optionalNumber} from './market-context.mjs?v=20261208d';
import {breadthExplanations,helpButton,installBreadthHelp} from './breadth-help.mjs?v=202612r6';
const averageColors=[
  'var(--breadth-sma5,#eee)','var(--breadth-ema10,#bbb)','var(--breadth-ema21,#888)',
  'var(--breadth-sma50,#c9ba59)','var(--breadth-sma200,#666)',
];
export const breadthSpecs=[
  {id:'mcsi',title:'McClellan Summation Index',keys:['summation_zscore_history','summation_zscore_sma10_history'],names:['MCSI (z)','10 SMA'],colors:['var(--breadth-summation,#ddd)','var(--breadth-sma50,#c9ba59)'],dates:'summation_zscore_dates',sigma:true},
  {id:'mco',title:'McClellan Oscillator',keys:['mco_zscore_history'],names:['MCO (z)'],colors:['var(--breadth-oscillator,#bbb)'],dates:'mco_zscore_dates',sigma:true},
  {id:'averages',title:'Nasdaq 100 · Aktien über wichtigen Durchschnitten',keys:['sma5','ema10','ema21','sma50','sma200'],names:['SMA5','EMA10','EMA21','SMA50','SMA200'],colors:averageColors,percent:true,dates:'kma_dates'},
  {id:'sectors',title:'ETFs über wichtigen Durchschnitten',keys:['sma5','ema10','ema21','sma50','sma200'],names:['SMA5','EMA10','EMA21','SMA50','SMA200'],colors:averageColors,percent:true,dates:'sector_dates'},
  {id:'highlow',title:'High/Low Oscillator',keys:['hl_history'],names:['Neue Hochs minus neue Tiefs'],dates:'hl_dates',histogram:true},
];
if(typeof document!=='undefined'){
  loadOverview().then(data=>{
    const n=data.nasdaq;
    const explanations=breadthExplanations(n.meta);
    const help=(key,id)=>helpButton(explanations[key],`breadth-help-${id}`);
    document.getElementById('breadthSummary').innerHTML=breadthPanels(data.diagnostics,help);
    const sector={...data.diagnostics?.sectors.averages,sector_dates:data.diagnostics?.sectors.dates};
    document.getElementById('breadthDate').textContent=`Daten: ${data.meta.as_of_date} · EOD`;
    document.getElementById('breadthUniverse').textContent='Nasdaq 100 und ETF-Korb';
    document.getElementById('breadthPanels').innerHTML=breadthSpecs.map(spec=>`<article class="card breadth-panel" id="${spec.id}">
      <div class="panel-heading"><div class="breadth-title"><h2>${spec.title}</h2>${help(spec.id,spec.id)}</div><div class="series-legend" id="${spec.id}Legend"></div></div>
      <div id="${spec.id}Chart"></div><div class="panel-footer"><span id="${spec.id}Period"></span>
      <div class="ranges" role="group" aria-label="Zeitraum ${spec.title}">${['1M','3M','all'].map(r=>`<button type="button" data-chart="${spec.id}" data-period="${r}" aria-pressed="${r==='all'}" class="${r==='all'?'selected':''}">${r==='all'?'Alle':r}</button>`).join('')}</div></div></article>`).join('');
    for(const spec of breadthSpecs){
      let range='all';const hidden=new Set();
      const source=spec.id==='sectors'?sector:n;
      const getValues=key=>spec.id==='averages'?n.kma_history?.[key]:source[key];
      const legend=document.getElementById(spec.id+'Legend');
      legend.innerHTML=spec.names.map((name,i)=>{
        const key=spec.keys[i].replace(/_history$/,'');
        return `<div class="breadth-legend-item"><button type="button" data-series-index="${i}" aria-pressed="true" style="--series-color:${spec.colors?.[i]??'#aaa'}">${escape(name)} <b></b></button>
          ${Object.hasOwn(explanations,key)?help(key,`${spec.id}-${key}`):''}</div>`;
      }).join('');
      const seriesButtons=[...legend.querySelectorAll('[data-series-index]')];
      function draw(){
        const series=spec.keys.map((key,i)=>({name:spec.names[i],values:getValues(key),color:spec.colors?.[i],dashed:spec.id==='averages'&&i%2===1}));
        document.getElementById(spec.id+'Chart').innerHTML=hidden.size===series.length?'<p class="chart-unavailable">Wähle mindestens einen Durchschnitt aus.</p>':historyChart({...spec,series:series.filter((_,i)=>!hidden.has(i)),dates:source[spec.dates],range,label:spec.title,width:document.getElementById(spec.id+'Chart').clientWidth});
        const dates=source[spec.dates]??[],length=Math.min(dates.length,range==='1M'?21:range==='3M'?63:dates.length);
        installDateCursor(document.querySelector('#'+spec.id+'Chart svg'),dates.slice(-length));
        document.getElementById(spec.id+'Period').textContent=length?`${dates[dates.length-length]} – ${dates.at(-1)} · ${length} Sitzungen${spec.id==='highlow'&&finite(n.new_highs)&&finite(n.new_lows)?` · ${fmt(n.new_highs,0)} neue Hochs / ${fmt(n.new_lows,0)} neue Tiefs`:''}`:'Historie fehlt';

        seriesButtons.forEach((button,i)=>{
          const value=series[i].values?.at(-1),label=button.querySelector('b');
          button.setAttribute('aria-pressed',String(!hidden.has(i)));
          button.classList.toggle('series-muted',hidden.has(i));
          label.className=spec.percent?'':tone(value);
          label.textContent=optionalNumber(value,{sign:!spec.percent,suffix:spec.percent?' %':''});
        });
        document.querySelectorAll(`[data-chart="${spec.id}"]`).forEach(b=>{const active=b.dataset.period===range;b.classList.toggle('selected',active);b.setAttribute('aria-pressed',String(active));});
      }
      window.addEventListener('resize',draw);
      legend.addEventListener('click',event=>{const b=event.target.closest('[data-series-index]');if(b){const i=Number(b.dataset.seriesIndex);hidden.has(i)?hidden.delete(i):hidden.add(i);draw();}});
      document.querySelectorAll(`[data-chart="${spec.id}"]`).forEach(b=>b.addEventListener('click',()=>{range=b.dataset.period;draw();}));draw();
    }
    installBreadthHelp(document.querySelector('main'));
  }).catch(()=>{document.getElementById('breadthPanels').innerHTML='<p role="alert">Die Marktbreite-Daten konnten nicht geladen werden.</p>';document.getElementById('breadthDate').textContent='Daten nicht verfügbar';});
}

function installDateCursor(svg,dates){
  if(!svg||dates.length<2)return;
  const {width,height}=svg.viewBox.baseVal;
  const left=16,span=width-58-left;
  svg.insertAdjacentHTML('beforeend',`<g visibility="hidden" pointer-events="none">
    <line y1="18" y2="${height-33}" stroke="currentColor" stroke-dasharray="3 3"/>
    <g><rect width="100" height="23" rx="4" fill="#343a44"/><text x="50" y="16" text-anchor="middle" style="fill:white;font-size:12px"></text></g></g>`);
  const cursor=svg.lastElementChild,line=cursor.firstElementChild,tag=cursor.lastElementChild;
  svg.onpointermove=event=>{
    const transform=svg.getScreenCTM();
    if(!transform)return;
    const px=new DOMPoint(event.clientX,event.clientY).matrixTransform(transform.inverse()).x;
    const i=Math.round(Math.max(0,Math.min(1,(px-left)/span))*(dates.length-1));
    const x=left+span*i/(dates.length-1);
    cursor.setAttribute('visibility','visible');
    line.setAttribute('transform',`translate(${x} 0)`);
    tag.setAttribute('transform',`translate(${Math.min(width-100,Math.max(0,x-50))} ${height-25})`);
    tag.lastElementChild.textContent=dates[i].split('-').reverse().join('.');
  };
  svg.onpointerleave=()=>cursor.setAttribute('visibility','hidden');
}
