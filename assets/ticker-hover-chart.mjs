const finite=v=>typeof v==='number'&&Number.isFinite(v);
const escape=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const format=(v,d=2)=>finite(v)?v.toLocaleString('de-DE',{minimumFractionDigits:d,maximumFractionDigits:d}):'—';
export const MA_COLORS={ema10:'#ffffff',ema20:'#ff9f43',sma50:'#ff5b5b'};

export function renderTickerChart(payload,{symbol,asOf,version,width=560,height=270}){
  if(payload?.symbol!==symbol||payload?.as_of_date!==asOf||payload?.eod_version!==version)throw new Error('Chart session or version differs from screener');
  const bars=payload.bars;
  if(!Array.isArray(bars)||bars.length<2||bars.at(-1).date!==asOf)throw new Error('Chart history is incomplete or stale');
  let prior='';
  for(const bar of bars){
    if(!/^\d{4}-\d{2}-\d{2}$/.test(bar.date)||bar.date<=prior||bar.date>asOf)throw new Error('Invalid chart session order');
    if(!['o','h','l','c','v'].every(k=>finite(bar[k]))||!(0<bar.l&&bar.l<=Math.min(bar.o,bar.c)&&Math.max(bar.o,bar.c)<=bar.h&&bar.v>=0))throw new Error('Invalid OHLCV');
    for(const key of Object.keys(MA_COLORS))if(bar[key]!==null&&!finite(bar[key]))throw new Error('Invalid moving average');
    prior=bar.date;
  }
  const last=bars.at(-1),previous=bars.at(-2),change=(last.c/previous.c-1)*100;
  const left=12,right=width-58,top=12,bottom=height-65,volumeBottom=height-24;
  const values=bars.flatMap(b=>[b.l,b.h,...Object.keys(MA_COLORS).map(k=>b[k])]).filter(finite);
  const minimum=Math.min(...values),maximum=Math.max(...values),padding=Math.max((maximum-minimum)*.06,maximum*.002);
  const low=minimum-padding,high=maximum+padding;
  const x=i=>left+i*(right-left)/Math.max(1,bars.length-1);
  const y=v=>bottom-(v-low)/(high-low)*(bottom-top);
  const candleWidth=Math.max(.7,Math.min(7,(right-left)/bars.length*.65));
  const maximumVolume=Math.max(1,...bars.map(b=>b.v));
  let svg='';
  for(let i=0;i<4;i++){
    const value=low+(high-low)*i/3,yy=y(value);
    svg+=`<line x1="${left}" y1="${yy}" x2="${right}" y2="${yy}" stroke="#272727"/><text x="${right+8}" y="${yy+4}">${format(value,value<10?2:0)}</text>`;
  }
  bars.forEach((b,i)=>{
    const up=b.c>=b.o;
    svg+=`<g><title>${escape(b.date)} · O ${format(b.o)} · H ${format(b.h)} · L ${format(b.l)} · C ${format(b.c)} · Vol ${format(b.v,0)}</title><line x1="${x(i)}" y1="${y(b.h)}" x2="${x(i)}" y2="${y(b.l)}" stroke="#c7c7c7"/><rect x="${x(i)-candleWidth/2}" y="${Math.min(y(b.o),y(b.c))}" width="${candleWidth}" height="${Math.max(1,Math.abs(y(b.o)-y(b.c)))}" fill="${up?'#f5f5f5':'#080808'}" stroke="#d5d5d5" stroke-width=".8"/><rect x="${x(i)-candleWidth/2}" y="${volumeBottom-b.v/maximumVolume*27}" width="${candleWidth}" height="${b.v/maximumVolume*27}" fill="${up?'#8c8c8c':'#414141'}"/></g>`;
  });
  for(const [key,color] of Object.entries(MA_COLORS)){
    let drawing=false;
    const path=bars.map((b,i)=>{if(!finite(b[key])){drawing=false;return '';}const command=drawing?'L':'M';drawing=true;return `${command}${x(i)},${y(b[key])}`;}).join(' ');
    svg+=`<path data-average="${key}" d="${path}" fill="none" stroke="${color}" stroke-width="1.5"/>`;
  }
  for(let i=0;i<4;i++){
    const index=Math.round(i*(bars.length-1)/3);
    svg+=`<text x="${x(index)}" y="${height-6}" text-anchor="${i===0?'start':i===3?'end':'middle'}">${escape(bars[index].date.slice(5).split('-').reverse().join('.'))}</text>`;
  }
  return `<div class="ticker-chart-quote"><strong>${format(last.c)} USD</strong><span class="${change<0?'negative':''}">${change>0?'+':''}${format(change)} %</span><span>${escape(asOf)} · Daily</span></div><div class="ticker-chart-legend">${Object.entries(MA_COLORS).filter(([key])=>finite(last[key])).map(([key,color])=>`<span style="--ma-color:${color}">${key.toUpperCase()} <b>${format(last[key])}</b></span>`).join('')}</div><svg class="ticker-chart-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="${escape(symbol)} Tageskerzen mit EMA10, EMA20 und SMA50 bis ${escape(asOf)}">${svg}</svg><div class="ticker-chart-range">${escape(bars[0].date)} – ${escape(asOf)} · ${bars.length} Sitzungen · Volumen</div>`;
}

export function installTickerHover({container,popover,getMeta,compact=false}){
  const cache=new Map();
  let activeTrigger=null,request=0,showTimer,hideTimer;
  function hide(){
    clearTimeout(showTimer);clearTimeout(hideTimer);request++;
    activeTrigger?.setAttribute('aria-expanded','false');activeTrigger=null;popover.hidden=true;
  }
  function place(trigger){
    const rect=trigger.getBoundingClientRect(),margin=12,width=popover.offsetWidth,height=popover.offsetHeight;
    let left=rect.right+16,top=rect.top-30;
    if(left+width>document.documentElement.clientWidth-margin)left=rect.left-width-16;
    left=Math.max(margin,Math.min(left,document.documentElement.clientWidth-width-margin));
    top=Math.max(margin,Math.min(top,window.innerHeight-height-margin));
    popover.style.left=`${left}px`;popover.style.top=`${top}px`;
  }
  async function show(trigger){
    clearTimeout(showTimer);clearTimeout(hideTimer);
    activeTrigger?.setAttribute('aria-expanded','false');activeTrigger=trigger;
    trigger.setAttribute('aria-expanded','true');
    const current=++request,symbol=trigger.dataset.ticker,meta=getMeta();
    if(!meta?.eod_version)return hide();
    popover.hidden=false;popover.setAttribute('aria-label',`${symbol} Kurschart`);
    popover.innerHTML=`<div class="ticker-chart-header"><strong>${escape(symbol)}</strong><button type="button" class="ticker-chart-close" aria-label="Chart schließen">×</button></div><div class="ticker-chart-content"><p class="ticker-chart-loading">Kursverlauf wird geladen…</p></div>`;
    place(trigger);
    try{
      const key=meta.eod_version+'/'+symbol;
      let payload=cache.get(key);
      if(!payload){
        const response=await fetch(`data/screener_charts/${encodeURIComponent(meta.eod_version)}/${encodeURIComponent(symbol)}.json`);
        if(!response.ok)throw new Error('Chart unavailable');
        payload=await response.json();
      }
      if(compact)payload={...payload,bars:payload.bars.slice(-63)};
      const markup=renderTickerChart(payload,{symbol,asOf:meta.as_of_date,version:meta.eod_version,width:Math.max(260,popover.clientWidth-28)});
      if(current!==request)return;
      cache.set(key,payload);popover.querySelector('.ticker-chart-content').innerHTML=markup;place(trigger);
    }catch{
      if(current===request){popover.querySelector('.ticker-chart-content').innerHTML='<p class="ticker-chart-loading">Für diesen Ticker ist kein passender Chart für den angezeigten Datenstand verfügbar.</p>';place(trigger);}
    }
  }
  container.addEventListener('pointerover',event=>{
    if(event.pointerType==='touch')return;
    const trigger=event.target.closest('[data-ticker]');
    if(!trigger||trigger.contains(event.relatedTarget))return;
    clearTimeout(showTimer);clearTimeout(hideTimer);showTimer=setTimeout(()=>show(trigger),140);
  });
  container.addEventListener('pointerout',event=>{
    const trigger=event.target.closest('[data-ticker]');
    if(!trigger||trigger.contains(event.relatedTarget)||popover.contains(event.relatedTarget))return;
    clearTimeout(showTimer);hideTimer=setTimeout(hide,220);
  });
  container.addEventListener('focusin',event=>{const trigger=event.target.closest('[data-ticker]');if(trigger)show(trigger);});
  container.addEventListener('focusout',event=>{if(!popover.contains(event.relatedTarget))hideTimer=setTimeout(hide,220);});
  if(compact)window.addEventListener('scroll',hide,true);
  container.addEventListener('click',event=>{if(compact&&event.target.closest('[data-map-id]'))return hide();const trigger=event.target.closest('[data-ticker]');if(trigger)show(trigger);});
  popover.addEventListener('pointerenter',()=>{clearTimeout(hideTimer);clearTimeout(showTimer);});
  popover.addEventListener('pointerleave',()=>{hideTimer=setTimeout(hide,220);});
  popover.addEventListener('focusin',()=>clearTimeout(hideTimer));
  popover.addEventListener('click',event=>{if(event.target.closest('.ticker-chart-close')){hide();}});
  document.addEventListener('keydown',event=>{if(event.key==='Escape')hide();});
  document.addEventListener('pointerdown',event=>{if(!popover.contains(event.target)&&!event.target.closest('[data-ticker]'))hide();});
  window.addEventListener('resize',hide);
  return {hide};
}
