import {calculatePosition,calculateTakeProfit} from './trade-calculator.mjs?v=20261217b';
import {fmt,signed,tone,escape} from './dashboard-charts.mjs?v=20261208d';

const storagePrefix='yolo-trade-v1:';
const activeKey='yolo-trade-active';
const fieldIds={
  ticker:'calcTicker',equity:'calcEquity',riskPct:'calcRisk',direction:'calcDirection',
  currency:'calcCurrency',entry:'calcEntry',stop:'calcStop',fx:'calcFx',mode:'calcMode',
  unit:'calcTargetUnit',target:'calcTarget',exitPct:'calcExitPct',
};

function positionInput(values){
  return {
    equity:Number(values.equity),riskPct:Number(values.riskPct),
    entry:Number(values.entry),stop:Number(values.stop),direction:values.direction,
    currency:values.currency,fx:values.currency==='EUR'?1:Number(values.fx),mode:values.mode,
  };
}

function takeProfit(values,input,position){
  return calculateTakeProfit({
    entry:input.entry,direction:input.direction,shares:position.shares,riskPerShare:position.riskPerShare,
    unit:values.unit,target:Number(values.target),exitPct:Number(values.exitPct),
  });
}

const tradeName=values=>values.ticker.trim().toUpperCase()||'Ohne Ticker';
const priceText=(value,currency)=>fmt(value,Math.max(2,Math.min(6,Math.ceil(-Math.log10(value))+2)))+' '+currency;
const resultCards=entries=>entries.map(([label,value])=>`<div><dt>${label}</dt><dd>${value}</dd></div>`).join('');

function tradeSummary(values){
  const input=positionInput(values),direction=input.direction==='short'?'Short':'Long';
  if(!(input.entry>0))return direction;
  const summary=[direction,priceText(input.entry,input.currency)];
  try{
    const position=calculatePosition(input);
    summary.push(fmt(position.shares,0)+' Stk.');
    const target=takeProfit(values,input,position);
    if(target.quantity)summary.push(`TP ${fmt(target.quantity,0)} × ${priceText(target.price,input.currency)}`);
  }catch{
    // A draft can have incomplete inputs. Its ticker and entry are still useful in the list.
  }
  return summary.join(' · ');
}

export function installTradeCalculator(){
  const byId=id=>document.getElementById(id);
  const controls=Object.fromEntries(Object.entries(fieldIds).map(([field,id])=>[field,byId(id)]));
  const saveStatus=byId('calcSaveStatus'),list=byId('calcTradeList');
  const readFields=()=>Object.fromEntries(Object.entries(controls).map(([field,control])=>[field,control.value]));
  const defaults=readFields(),trades=new Map();
  let active=null;

  function reportStorage(message=''){
    saveStatus.textContent=message;
    saveStatus.hidden=!message;
  }

  function readTrade(key){
    const id=key.slice(storagePrefix.length),raw=localStorage.getItem(key);
    if(raw===null){trades.delete(id);return;}
    let record;
    try{record=JSON.parse(raw);}catch{return;}
    if(!record?.values||!Number.isFinite(record.updatedAt))return;
    const values=Object.fromEntries(Object.entries(defaults).map(([field,fallback])=>
      [field,typeof record.values[field]==='string'?record.values[field]:fallback]));
    trades.set(id,{values,updatedAt:record.updatedAt});
  }

  function sortedTrades(){
    return [...trades].sort((a,b)=>b[1].updatedAt-a[1].updatedAt);
  }

  function drawList(){
    list.innerHTML=sortedTrades().map(([id,{values}])=>
      `<button type="button" class="trade-saved" data-trade-id="${escape(id)}" aria-pressed="${id===active}"><strong>${escape(tradeName(values))}</strong><small>${escape(tradeSummary(values))}</small></button>`
    ).join('')||'<p class="small">Noch keine Trades gespeichert.</p>';
  }

  function draw(values){
    const input=positionInput(values),{currency}=input;
    byId('calcActiveHeading').textContent=values.ticker.trim()?tradeName(values):'Trade berechnen';
    byId('calcDeleteTrade').hidden=!active;
    byId('calcTargetLabel').textContent=values.unit==='r'?'Ziel in R':'Kursbewegung in %';
    controls.fx.disabled=currency==='EUR';
    byId('calcProfitResults').innerHTML='';
    byId('calcProfitError').textContent='';
    let result;
    try{
      result=calculatePosition(input);
    }catch(error){
      byId('calcError').textContent=error.message;
      for(const id of ['calculatorResults','calculatorStops','calculatorTargets'])byId(id).innerHTML='';
      return;
    }

    byId('calcError').textContent=result.shares?'':'Das Risikobudget reicht für keine ganze Aktie.';
    byId('calculatorResults').innerHTML=resultCards([
      ['Stückzahl',fmt(result.shares,0)],['Risikobudget',fmt(result.budget,2)+' EUR'],
      ['Positionswert',fmt(result.positionValue,2)+' '+currency],['Risiko je Stück',fmt(result.riskPerShare,2)+' '+currency],
      ['Anteil am Konto',fmt(result.accountPct,1)+' %'],['Risiko am Stop-System',fmt(result.actualRisk,2)+' EUR'],
    ]);
    byId('calculatorStops').innerHTML=result.stops.map((stop,index)=>
      `<tr><td>Stop ${index+1}</td><td>${priceText(stop.price,currency)}</td><td>${fmt(stop.quantity,0)}</td><td>${fmt(stop.percent)} %</td><td class="${tone(stop.pnl)}">${signed(stop.pnl)} EUR</td></tr>`).join('');
    byId('calculatorTargets').innerHTML=result.targets.map(target=>
      `<div><p class="metric-description">${target.r}R</p><p>${target.price>0?priceText(target.price,currency):'Nicht erreichbar (Kurs ≤ 0)'}</p><p class="positive">${target.price>0?signed(target.pnl)+' EUR':'—'}</p></div>`).join('');
    if(!result.shares)return;
    try{
      const {price,quantity,remaining}=takeProfit(values,input,result);
      byId('calcProfitResults').innerHTML=resultCards([
        ['Zielkurs',priceText(price,currency)],['Teilverkauf',fmt(quantity,0)+' Stück'],
        ['Restposition',fmt(remaining,0)+' Stück'],
      ]);
      if(!quantity)byId('calcProfitError').textContent='Der gewählte Anteil ergibt weniger als eine ganze Aktie.';
    }catch(error){
      byId('calcProfitError').textContent=error.message;
    }
  }

  function openTrade(id,values){
    active=id;
    try{
      if(id)sessionStorage.setItem(activeKey,id);
      else sessionStorage.removeItem(activeKey);
    }catch{}
    for(const [field,control] of Object.entries(controls))control.value=values[field];
    draw(readFields());
    drawList();
  }

  function saveEdit(){
    const values=readFields();
    active??=crypto.randomUUID();
    const record={values,updatedAt:Date.now()};
    trades.set(active,record);
    try{
      localStorage.setItem(storagePrefix+active,JSON.stringify(record));
      reportStorage();
    }catch{
      reportStorage('Der Browser konnte den Trade nicht dauerhaft speichern.');
    }
    try{sessionStorage.setItem(activeKey,active);}catch{}
    draw(values);
    drawList();
  }

  try{
    for(let i=0;i<localStorage.length;i++){
      const key=localStorage.key(i);
      if(key?.startsWith(storagePrefix))readTrade(key);
    }
  }catch{
    reportStorage('Der Browser konnte die gespeicherten Trades nicht laden.');
  }
  let lastOpen;
  try{lastOpen=sessionStorage.getItem(activeKey);}catch{}
  const initial=trades.has(lastOpen)?lastOpen:sortedTrades()[0]?.[0];
  openTrade(initial??null,initial?trades.get(initial).values:defaults);

  byId('calcPositionInputs').addEventListener('input',saveEdit);
  byId('calcProfitInputs').addEventListener('input',saveEdit);
  list.addEventListener('click',event=>{
    const button=event.target.closest('[data-trade-id]');
    if(!button)return;
    const id=button.dataset.tradeId;
    openTrade(id,trades.get(id).values);
    list.querySelector('[aria-pressed="true"]')?.focus({preventScroll:true});
  });
  byId('calcNewTrade').addEventListener('click',()=>{
    const {equity,riskPct,currency,fx,mode}=readFields();
    openTrade(null,{...defaults,equity,riskPct,currency,fx,mode,ticker:'',entry:'',stop:''});
    controls.ticker.focus();
  });
  byId('calcDeleteTrade').addEventListener('click',()=>{
    if(!active||!window.confirm(`Trade „${tradeName(readFields())}“ löschen?`))return;
    try{
      localStorage.removeItem(storagePrefix+active);
      reportStorage();
    }catch{
      reportStorage('Der Browser konnte den gespeicherten Trade nicht löschen.');
      return;
    }
    trades.delete(active);
    const next=sortedTrades()[0];
    openTrade(next?.[0]??null,next?.[1].values??defaults);
    byId('calcNewTrade').focus();
  });
  window.addEventListener('storage',event=>{
    if(!event.key?.startsWith(storagePrefix))return;
    readTrade(event.key);
    if(event.key===storagePrefix+active){
      const next=trades.get(active);
      openTrade(next?active:null,next?.values??defaults);
    }else{
      drawList();
    }
  });
}
