export function calculatePosition({equity,riskPct,entry,stop,fx=1,currency='USD',direction='long',mode='two'}){
  if(![equity,riskPct,entry,stop,fx].every(v=>typeof v==='number'&&Number.isFinite(v)&&v>0)||riskPct>100||!['USD','EUR'].includes(currency)||!['long','short'].includes(direction)||!['two','single'].includes(mode))throw new Error('Bitte gültige positive Werte eingeben.');
  if(direction==='long'?stop>=entry:stop<=entry)throw new Error(direction==='long'?'Der anfängliche Long-Stop muss unter dem Einstieg liegen.':'Der anfängliche Short-Stop muss über dem Einstieg liegen.');
  const rate=currency==='EUR'?1:fx,budget=equity*riskPct/100,riskPerShare=Math.abs(entry-stop),shares=Math.floor(budget*rate/riskPerShare),sign=direction==='long'?1:-1;
  const parts=mode==='two'?[Math.floor(shares/2),shares-Math.floor(shares/2)]:[shares];
  const stops=parts.map((quantity,i)=>{const price=mode==='two'&&i===0?entry-sign*riskPerShare*.5:stop;return {quantity,price,percent:shares?quantity/shares*100:0,pnl:quantity*(price-entry)*sign/rate};});
  return {shares,budget,positionValue:shares*entry,accountPct:shares*entry/rate/equity*100,riskPerShare,actualRisk:-stops.reduce((sum,s)=>sum+s.pnl,0),stops,targets:[1,2,3,5,10].map(r=>({r,price:entry+sign*riskPerShare*r,pnl:shares*riskPerShare*r/rate}))};
}

export function calculateTakeProfit({entry,direction,shares,riskPerShare,unit,target,exitPct}){
  if(!['percent','r'].includes(unit)||!Number.isFinite(target)||target<=0){
    throw new Error('Gib ein positives Kursziel in Prozent oder R ein.');
  }
  if(!Number.isFinite(exitPct)||exitPct<=0||exitPct>100){
    throw new Error('Der Teilverkauf muss über 0 und bei höchstens 100 % liegen.');
  }
  const priceMove=unit==='percent'?entry*(target/100):riskPerShare*target;
  const price=entry+(direction==='short'?-priceMove:priceMove);
  if(!Number.isFinite(price)||price<=0)throw new Error('Das Ziel muss über einem Kurs von 0 liegen.');
  const quantity=Math.floor(shares*exitPct/100);
  return {price,quantity,remaining:shares-quantity};
}
