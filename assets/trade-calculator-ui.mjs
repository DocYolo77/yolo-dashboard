import {calculatePosition,calculateTakeProfitPlan} from './trade-calculator.mjs?v=20261217c';
import {fmt,signed,tone,escape} from './dashboard-charts.mjs?v=20261208d';

const storagePrefix='yolo-trade-v1:';
const activeKey='yolo-trade-active';
const fieldIds={
  ticker:'calcTicker',equity:'calcEquity',riskPct:'calcRisk',direction:'calcDirection',
  currency:'calcCurrency',entry:'calcEntry',stop:'calcStop',fx:'calcFx',mode:'calcMode',
};
const defaultTarget={unit:'percent',target:'10',exitPct:'25'};
const targetUnits={percent:'Prozent',r:'R',price:'Zielkurs'};

function storedTargets(values){
  if(Array.isArray(values.targets)){
    return values.targets.map(target=>({
      unit:Object.hasOwn(targetUnits,target?.unit)?target.unit:'percent',
      target:typeof target?.target==='string'?target.target:'',
      exitPct:typeof target?.exitPct==='string'?target.exitPct:'',
    }));
  }
  // Profiles saved with the single take-profit calculator retain their target.
  return [{
    unit:values.unit==='r'?'r':'percent',
    target:typeof values.target==='string'?values.target:defaultTarget.target,
    exitPct:typeof values.exitPct==='string'?values.exitPct:defaultTarget.exitPct,
  }];
}

function positionInput(values){
  return {
    equity:Number(values.equity),riskPct:Number(values.riskPct),
    entry:Number(values.entry),stop:Number(values.stop),direction:values.direction,
    currency:values.currency,fx:values.currency==='EUR'?1:Number(values.fx),mode:values.mode,
  };
}

function takeProfitPlan(values,input,position){
  return calculateTakeProfitPlan({
    entry:input.entry,direction:input.direction,shares:position.shares,riskPerShare:position.riskPerShare,
  },values.targets);
}

const tradeName=values=>values.ticker.trim().toUpperCase()||'Ohne Ticker';
const priceText=(value,currency)=>fmt(value,Math.max(2,Math.min(6,Math.ceil(-Math.log10(value))+2)))+' '+currency;
const targetPriceText=(price,currency,target)=>target.unit==='price'
  ?price.toLocaleString('de-DE',{minimumFractionDigits:2,maximumFractionDigits:8})+' '+currency
  :priceText(price,currency);
const resultCards=entries=>entries.map(([label,value])=>`<div><dt>${label}</dt><dd>${value}</dd></div>`).join('');

function tradeSummary(values){
  const input=positionInput(values),direction=input.direction==='short'?'Short':'Long';
  if(!(input.entry>0))return direction;
  const summary=[direction,priceText(input.entry,input.currency)];
  try{
    const position=calculatePosition(input);
    summary.push(fmt(position.shares,0)+' Stk.');
    const plan=takeProfitPlan(values,input,position);
    if(plan.overAllocated)summary.push('TP-Anteile prüfen');
    else if(plan.quantity){
      if(values.targets.length===1){
        const {price,quantity}=plan.rows[0].result;
        summary.push(`TP ${fmt(quantity,0)} × ${targetPriceText(price,input.currency,values.targets[0])}`);
      }else{
        summary.push(`${values.targets.length} TP · ${fmt(plan.quantity,0)} Stk.`);
      }
    }
  }catch{
    // A draft can have incomplete inputs. Its ticker and entry are still useful in the list.
  }
  return summary.join(' · ');
}

export function installTradeCalculator(){
  const byId=id=>document.getElementById(id);
  const controls=Object.fromEntries(Object.entries(fieldIds).map(([field,id])=>[field,byId(id)]));
  const saveStatus=byId('calcSaveStatus'),list=byId('calcTradeList');
  const profitInputs=byId('calcProfitInputs'),addTarget=byId('calcAddTarget');
  const targetRows=()=>[...profitInputs.querySelectorAll('[data-tp-row]')];
  const readTargets=()=>targetRows().map(row=>Object.fromEntries(
    [...row.querySelectorAll('[data-tp-input]')].map(control=>[control.dataset.tpInput,control.value])));
  const readFields=()=>({...Object.fromEntries(Object.entries(controls).map(([field,control])=>[field,control.value])),targets:readTargets()});
  const defaults={...readFields(),targets:[defaultTarget]},trades=new Map();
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
    const values=Object.fromEntries(Object.keys(fieldIds).map(field=>
      [field,typeof record.values[field]==='string'?record.values[field]:defaults[field]]));
    values.targets=storedTargets(record.values);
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

  function renderTargetInputs(targets){
    profitInputs.innerHTML=targets.map((target,index)=>`<div class="calc-target-row" data-tp-row>
      <div class="calc-target-heading">
        <h4>Take Profit ${index+1}</h4>
        <button type="button" class="trade-action" data-remove-target="${index}" aria-label="Take Profit ${index+1} entfernen">Entfernen</button>
      </div>
      <div class="sizer-inputs">
        <label>Ziel in<select data-tp-input="unit">${Object.entries(targetUnits).map(([key,label])=>
          `<option value="${key}"${key===target.unit?' selected':''}>${label}</option>`).join('')}</select></label>
        <label><span data-tp-label></span><input data-tp-input="target" type="number" min="0" step="any" value="${escape(target.target)}"></label>
        <label>Teil der Position in %<input data-tp-input="exitPct" type="number" min="0" max="100" step="any" value="${escape(target.exitPct)}"></label>
      </div>
      <p class="form-error" data-tp-error></p>
      <dl class="calculator-results" data-tp-result></dl>
    </div>`).join('');
  }

  function drawProfit(values,input,position){
    const plan=position?.shares?takeProfitPlan(values,input,position):null;
    for(const [index,row] of targetRows().entries()){
      const target=values.targets[index],rowPlan=plan?.rows[index],result=rowPlan?.result;
      const label=target.unit==='price'?'Zielkurs in '+input.currency:target.unit==='r'?'Ziel in R':'Kursbewegung in %';
      row.querySelector('[data-tp-label]').textContent=label;
      row.querySelector('[data-tp-error]').textContent=rowPlan?.error??(result?.quantity===0?'Der Anteil ergibt weniger als eine ganze Aktie.':'');
      row.querySelector('[data-tp-result]').innerHTML=result?resultCards([
        ['Zielkurs',targetPriceText(result.price,input.currency,target)],['Teilverkauf',fmt(result.quantity,0)+' Stück'],
      ]):'';
    }
    byId('calcProfitError').textContent=plan?.overAllocated?'Die eingegebenen Teilverkäufe überschreiten zusammen 100 % der Position.':'';
    byId('calcProfitResults').innerHTML=plan&&!plan.overAllocated&&plan.rows.some(row=>row.result)?resultCards([
      ['Geplanter Teilverkauf gesamt',fmt(plan.quantity,0)+' Stück'],['Restposition',fmt(plan.remaining,0)+' Stück'],
    ]):'';
  }

  function draw(values){
    const input=positionInput(values),{currency}=input;
    byId('calcActiveHeading').textContent=values.ticker.trim()?tradeName(values):'Trade berechnen';
    byId('calcDeleteTrade').hidden=!active;
    controls.fx.disabled=currency==='EUR';
    let result;
    try{
      result=calculatePosition(input);
    }catch(error){
      byId('calcError').textContent=error.message;
      for(const id of ['calculatorResults','calculatorStops','calculatorTargets'])byId(id).innerHTML='';
      drawProfit(values,input,null);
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
    drawProfit(values,input,result);
  }

  function openTrade(id,values){
    active=id;
    try{
      if(id)sessionStorage.setItem(activeKey,id);
      else sessionStorage.removeItem(activeKey);
    }catch{}
    for(const [field,control] of Object.entries(controls))control.value=values[field];
    renderTargetInputs(values.targets);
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
  profitInputs.addEventListener('input',saveEdit);
  addTarget.addEventListener('click',()=>{
    const targets=readTargets();
    targets.push({unit:'price',target:'',exitPct:''});
    renderTargetInputs(targets);
    saveEdit();
    targetRows().at(-1).querySelector('[data-tp-input="target"]').focus();
  });
  profitInputs.addEventListener('click',event=>{
    const button=event.target.closest('[data-remove-target]');
    if(!button)return;
    const targets=readTargets(),index=Number(button.dataset.removeTarget);
    targets.splice(index,1);
    renderTargetInputs(targets);
    saveEdit();
    const next=targetRows()[Math.min(index,targets.length-1)];
    (next?.querySelector('[data-remove-target]')??addTarget).focus();
  });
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
