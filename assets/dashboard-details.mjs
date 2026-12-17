import {momentumRegimePanels,regimeScore} from './market-diagnostics.mjs?v=20261216a';
import {installEtfMonitor} from './etf-monitor.mjs?v=20261217b';
import {loadOverview} from './dashboard-charts.mjs?v=20261208d';
import {installTradeCalculator} from './trade-calculator-ui.mjs?v=20261217b';
import {globalMarkets,sentimentPanels,priceStructure,benchmarkTable} from './market-context.mjs?v=20261208d';
const $=id=>document.getElementById(id);
if(typeof document!=='undefined'){
  installTradeCalculator();
  const activate=()=>{
    const sections=[...document.querySelectorAll('.dashboard-section')];
    const raw=location.hash.slice(1);
    const requested=['market-regime','qqq-health'].includes(raw)?'momentum-regime':raw;
    if(raw!==requested)history.replaceState(null,'','#'+requested);
    const current=sections.find(section=>section.id===requested)??sections[0];
    for(const section of sections)section.hidden=section!==current;
    document.querySelectorAll('.topbar nav a').forEach(a=>{
      const active=a.getAttribute('href')==='dashboard-details.html#'+current.id;
      a.classList.toggle('active',active);
      if(active)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current');
    });
    document.title=current.querySelector('h1,h2').textContent+' · YOLO Dashboard 2.0';
    window.scrollTo(0,0);
  };
  window.addEventListener('hashchange',activate);activate();
  installEtfMonitor();
  loadOverview().then(data=>{
    $('detailsDate').textContent=`Daten: ${data.meta.as_of_date} · EOD`;
    const h=data.health;
    $('regimeScore').innerHTML=regimeScore(data.regime);
    $('momentumRegimePanels').innerHTML=momentumRegimePanels(data.diagnostics);
    $('benchmarkStructure').innerHTML=benchmarkTable(data.benchmarks);
    $('benchmarkStructure').closest('.card').hidden=!$('benchmarkStructure').innerHTML;
    $('globalMarkets').innerHTML=globalMarkets(data.market_tables);
    $('globalMarketsHeading').hidden=!$('globalMarkets').innerHTML;
    $('sentimentPanels').innerHTML=sentimentPanels(data.sentiment);
    $('qqqStructure').innerHTML=priceStructure(h.price_structure);
    $('qqqStructure').closest('.card').hidden=!$('qqqStructure').innerHTML;
  }).catch(()=>{$('detailsDate').textContent='Daten nicht verfügbar';$('momentumRegimePanels').innerHTML='<p role="alert">Die Dashboard-Daten konnten nicht geladen werden.</p>';});
}
