const finite=v=>typeof v==='number'&&Number.isFinite(v);
export const escape=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
export const fmt=(v,d=1)=>finite(v)?v.toLocaleString('de-DE',{minimumFractionDigits:d,maximumFractionDigits:d}):'—';
export const tone=v=>finite(v)?v>0?'positive':v<0?'negative':'':'';
export const signed=(v,suffix='')=>finite(v)?`${v>0?'+':''}${fmt(v)}${suffix}`:'—';

export function historyChart({series,dates,range='all',percent=false,sigma=false,histogram=false,label='',width=1100}){
  if(!Array.isArray(dates)||dates.length<2)return '<p class="chart-unavailable">Keine historischen Daten verfügbar.</p>';
  const count=range==='1M'?21:range==='3M'?63:dates.length;
  const start=Math.max(0,dates.length-count),labels=dates.slice(start);
  const usable=series.filter(s=>Array.isArray(s.values)&&s.values.length===dates.length).map(s=>({...s,values:s.values.slice(start)}));
  const values=usable.flatMap(s=>s.values).filter(finite);
  if(!usable.length||values.length<2)return '<p class="chart-unavailable">Keine historischen Daten verfügbar.</p>';
  let low=percent?0:Math.min(sigma?-2.5:0,...values),high=percent?100:Math.max(sigma?2.5:0,...values);
  if(low===high){low-=1;high+=1;}else if(!percent){const pad=(high-low)*.08;low-=pad;high+=pad;}
  width=Math.max(280,width);
  const height=width<600?235:255,left=16,right=width-58,top=18,bottom=height-33;
  const x=i=>left+i*(right-left)/Math.max(1,labels.length-1),y=v=>bottom-(v-low)/(high-low)*(bottom-top);
  let svg='';
  const levels=sigma?[-2,-1,0,1,2]:percent?[0,25,50,75,100]:[low,(low+high)/2,high];
  for(const value of levels){const color=sigma?(value>0?'#b96360':value<0?'#649c73':'#555'):'#303030';svg+=`<line x1="${left}" y1="${y(value)}" x2="${right}" y2="${y(value)}" stroke="${color}" ${sigma&&Math.abs(value)===1?'stroke-dasharray="5 5"':''}/><text x="${right+10}" y="${y(value)+4}">${fmt(value,percent?0:1)}${sigma?' σ':percent?' %':''}</text>`;}
  for(const s of usable){
    if(histogram){const w=Math.max(1,(right-left)/labels.length*.7);svg+=s.values.map((v,i)=>finite(v)?`<rect x="${x(i)-w/2}" y="${Math.min(y(v),y(0))}" width="${w}" height="${Math.max(1,Math.abs(y(v)-y(0)))}" fill="${v>0?'var(--breadth-up,#71c98b)':v<0?'var(--breadth-down,#ef7773)':'#888'}"><title>${escape(labels[i])}: ${fmt(v)}</title></rect>`:'').join('');}
    else{let pen=false;const path=s.values.map((v,i)=>{if(!finite(v)){pen=false;return '';}const cmd=pen?'L':'M';pen=true;return `${cmd}${x(i)},${y(v)}`;}).join(' ');svg+=`<path data-series="${escape(s.name)}" d="${path}" fill="none" stroke="${s.color??'#ddd'}" stroke-width="1.6" ${s.dashed?'stroke-dasharray="5 4"':''}/>`;}
  }
  const ticks=width<600?3:6;
  for(let i=0;i<ticks;i++){const j=Math.round(i*(labels.length-1)/(ticks-1)),label=/^\d{4}-\d{2}-\d{2}$/.test(labels[j])?labels[j].slice(5).split('-').reverse().join('.')+'.':labels[j];svg+=`<text x="${x(j)}" y="${height-7}" text-anchor="${i===0?'start':i===ticks-1?'end':'middle'}">${escape(label)}</text>`;}
  return `<svg viewBox="0 0 ${width} ${height}" class="history-chart" role="img" aria-label="${escape(label)} · ${labels.length} Sitzungen">${svg}</svg>`;
}

export async function loadOverview(){
  const response=await fetch('data/market_overview.json',{cache:'no-cache'});
  if(!response.ok)throw new Error('Daten nicht verfügbar');
  const data=await response.json();
  if(!data.meta?.as_of_date||!data.health||!data.nasdaq)throw new Error('Ungültiger Datenstand');
  return data;
}
