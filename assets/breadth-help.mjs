import {escape} from './dashboard-charts.mjs?v=20261217c';

const averageHelp={
  sma5:['SMA5 · einfacher 5-Tage-Durchschnitt','Mittelwert der letzten fünf Schlusskurse. Jeder Handelstag zählt gleich. Zeigt die kurzfristige Beteiligung.'],
  ema10:['EMA10 · exponentieller 10-Tage-Durchschnitt','Neuere Schlusskurse zählen stärker. Die 10-Tage-Linie reagiert deshalb schneller auf Kursbewegungen als ein einfacher Durchschnitt mit demselben Zeitraum.'],
  ema21:['EMA21 · exponentieller 21-Tage-Durchschnitt','Neuere Schlusskurse zählen stärker. Die 21-Tage-Linie erfasst ungefähr einen Handelsmonat und reagiert ruhiger als die EMA10.'],
  sma50:['SMA50 · einfacher 50-Tage-Durchschnitt','Mittelwert der letzten 50 Schlusskurse. Jeder Handelstag zählt gleich. Zeigt die Beteiligung im mittelfristigen Trend.'],
  sma200:['SMA200 · einfacher 200-Tage-Durchschnitt','Mittelwert der letzten 200 Schlusskurse. Jeder Handelstag zählt gleich. Zeigt die Beteiligung im langfristigen Trend.'],
};

export function breadthExplanations(nasdaqMeta={}){
  const highLowSessions=nasdaqMeta.high_low_sessions??20;
  const coverage=(nasdaqMeta.minimum_coverage??0.95)*100;
  const zscore='Der Chart zeigt den Z-Wert gegenüber dem gleitenden Mittel über bis zu 200 Handelstage mit mindestens 80 gültigen Werten. +1 oder −1 steht für eine Standardabweichung darüber oder darunter.';
  return {
    ...averageHelp,
    mcsi:['McClellan Summation Index',
      'Der Index summiert die täglichen Rohwerte des McClellan-Oszillators. Positive Werte des Oszillators erhöhen die Summe, negative senken sie. So wird die Entwicklung der Nasdaq-100-Marktbreite über längere Zeit sichtbar.',
      zscore],
    mco:['McClellan-Oszillator',
      'Pro Handelstag werden gestiegene und gefallene Nasdaq-100-Aktien gezählt. Der normierte Tageswert ist 1.000 × (gestiegene minus gefallene Aktien) ÷ (gestiegene plus gefallene Aktien). Unveränderte Aktien bleiben bei diesem Verhältnis außen vor.',
      'Der Oszillator zieht die 39-Tage-EMA dieses Tageswerts von seiner 19-Tage-EMA ab. '+zscore],
    mco_zscore:['MCO (z) · standardisierter McClellan-Oszillator',zscore],
    summation_zscore:['MCSI (z) · standardisierter Summation Index',zscore],
    summation_zscore_sma10:['SMA10 des Summation Index',
      'Einfacher Mittelwert der letzten zehn Z-Werte des McClellan Summation Index. Die Linie glättet kurzfristige Ausschläge.'],
    averages:['Aktien über wichtigen Durchschnitten',
      `Für jede Linie wird gezählt, wie viele auswertbare Nasdaq-100-Mitglieder über ihrem eigenen Durchschnitt schließen. Anteil = Anzahl darüber ÷ auswertbare Mitglieder × 100. Mindestens ${coverage.toLocaleString('de-DE')} % der Mitglieder müssen für die jeweilige Linie auswertbar sein.`],
    sectors:['ETFs über wichtigen Durchschnitten',
      'Für jede Linie wird gezählt, wie viele ETFs über ihrem eigenen Durchschnitt schließen. Anteil = Anzahl darüber ÷ auswertbare ETFs × 100. Jeder ETF im Dashboard-Korb zählt einmal. Bei zu kurzer Historie wird er für diese Linie ausgelassen.'],
    highlow:['High/Low-Oszillator',
      `Anzahl der Nasdaq-100-Aktien mit einem neuen ${highLowSessions}-Tage-Hoch minus Anzahl mit einem neuen ${highLowSessions}-Tage-Tief. Verglichen werden die Schlusskurse der letzten ${highLowSessions} Handelstage einschließlich des aktuellen Tags. Gleichstände zählen mit.`,
      'Ein positiver Balken bedeutet mehr neue Hochs, ein negativer mehr neue Tiefs.'],
  };
}

export function helpButton(explanation,id){
  const [title,...paragraphs]=explanation;
  return `<button type="button" class="breadth-help-button" popovertarget="${id}" aria-label="Erklärung zu ${escape(title)}">?</button>
    <section class="breadth-help-popover" id="${id}" popover="auto" aria-label="${escape(title)}">
      <strong>${escape(title)}</strong>${paragraphs.map(text=>`<p>${escape(text)}</p>`).join('')}
    </section>`;
}

export function installBreadthHelp(root){
  let active;
  root.querySelectorAll('.breadth-help-popover').forEach(popover=>{
    const trigger=popover.previousElementSibling;
    popover.addEventListener('toggle',event=>{
      if(event.newState!=='open'){
        if(active===popover)active=null;
        return;
      }
      active=popover;
      const rect=trigger.getBoundingClientRect(),margin=10,gap=8;
      const {clientWidth,clientHeight}=document.documentElement;
      const x=Math.max(margin,Math.min(rect.left,clientWidth-popover.offsetWidth-margin));
      const below=rect.bottom+gap,above=rect.top-gap-popover.offsetHeight;
      const y=below+popover.offsetHeight<=clientHeight-margin?below:Math.max(margin,above);
      popover.style.left=`${x}px`;
      popover.style.top=`${y}px`;
    });
  });
  const close=()=>active?.hidePopover();
  window.addEventListener('resize',close);
  window.addEventListener('scroll',close);
}
