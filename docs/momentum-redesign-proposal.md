# Momentum-Dashboard: Prüfung und Vorschlag für den Umbau

Stand: 28.11.2026. Verwendeter Datenstand: 19.11.2026.
Dies ist ein Forschungs- und Umsetzungsvorschlag. Produktive Formeln, Gewichte,
Schwellen und Exporte wurden für diese Untersuchung nicht geändert.

## 1. Was tatsächlich geprüft wurde

Die bisherigen Definitionen stehen in `config/market_regime_etf.json`,
`config/narrative_engine.json` und `config/etf_narrative_scoring.json`.

- QQQ Health kombiniert 25 % QQQ-Trend mit 30 % Nasdaq-Beteiligung,
  20 % McClellan Oscillator, 15 % Summation und 10 % Hoch/Tief. Die letzten
  vier Blöcke messen verwandte Aspekte der Beteiligung. Das ist kein Beweis
  gegen diese Indikatoren, verlangt aber einen Test ihres zusätzlichen Nutzens.
- Market Regime kombiniert 40 % Themen-Beteiligung, 30 % positive Renditen
  der acht Markt-/Stil-ETFs und 30 % Themen-Outperformance gegen SPY.
  Themen liefern damit in zwei verschiedenen Blöcken Beiträge.
- Themen-RS verwendet wie gewünscht 40 % 1M, 30 % 3M und 30 % 6M.
  Die Gewichte sind eine bewusste Vorgabe, kein empirisch bestätigtes Optimum.
- Ein Health-Wert von 70 ist keine Wahrscheinlichkeit von 70 % für steigende
  Kurse. Auch eine aus einem Z-Score abgeleitete Skala ist keine kalibrierte
  Prognosewahrscheinlichkeit.

Der bisherige Kalibrierungstest untersuchte mindestens 5 % zwischenzeitlichen
Indexverlust in den nächsten 21 Sitzungen. Das prüft Rückschlagrisiko, nicht
direkt die Fortsetzung der vom Screener gefundenen Aktien. Alternative
Gewichte verbesserten die vorgelagerte Validierung nicht belastbar; deshalb
bleibt der bestehende Stand unverändert.

## 2. Neue deskriptive Prüfung: Fortsetzung statt nur Rückschlag

Reproduktion aus dem Repository:

```powershell
..\.venv\Scripts\python.exe scripts/evaluate_momentum_continuation.py --store 'D:\Nathan\Dashboard2.0\private-eod' --output 'D:\Nathan\Dashboard2.0\private-eod\calibration\reports\momentum-continuation-20261128.json'
```

Signal nach Schluss von Tag t; Einstieg zum Open t+1; Auswertung zum Close
t+21. Keine Ausführung zum bereits bekannten Signal-Schlusskurs.
Es wurden die bestehenden Zustandsgrenzen verwendet, keine neuen optimiert.

| QQQ Health am Signaltag | Tagesbeobachtungen QQQ | QQQ: mittlere folgende Rendite | QQQ: mittleres ungünstigstes Zwischentief ab Einstieg | Nasdaq-Leaderkorb: mittlere folgende Rendite |
| --- | ---: | ---: | ---: | ---: |
| unter 40 | 223 | +3,35 % | −4,29 % | +3,25 % |
| 40 bis unter 55 | 150 | +2,20 % | −3,34 % | +2,00 % |
| 55 bis unter 70 | 252 | +1,36 % | −3,52 % | +1,18 % |
| mindestens 70 | 329 | +1,63 % | −3,35 % | +1,91 % |

QQQ insgesamt: 954 auswertbare Tagesbeobachtungen, +2,05 % mittlere Rendite.
Signalzeitraum 03.01.2023–21.10.2026. Die letzten 21 Sitzungen haben noch kein
vollständiges Ergebnislabel. Das Zwischentief ist die schlechteste Abweichung
vom Einstieg, kein Peak-to-Trough-Drawdown.

Der Leaderkorb ist ausdrücklich **ein Nasdaq-Testkorb**, nicht der vollständige
US-Screener: damalige Nasdaq-100-Mitglieder, 21-Tage-Renditerang >85 innerhalb
der damals mit Rendite auswertbaren Mitglieder, Outperformance gegen SPY,
Kurs über SMA50 und SMA200, am Einstieg gleichgewichtet. ADR und Liquidität
wurden in diesem Vorversuch nicht gefiltert. Ausgeschiedene Mitglieder und
Umbenennungen werden berücksichtigt. 948 Korbtage sind auswertbar; die
entsprechenden Zustandszahlen lauten 223/150/248/327. Sechs ausgewählte
Einzeltitel-Ergebnisse fehlen außerhalb des unbeschrifteten Endes; diese
vollständigen Korbtage werden verworfen, nicht mit Null aufgefüllt. Auch das
kann Verzerrung verursachen und muss vor einem Strategie-Test geklärt werden.

**Befund:** Es besteht hier kein monotoner Zusammenhang „höherer Health =
höhere Folgerendite“. Schwache Zustände können Erholungen vorausgehen,
gleichzeitig aber größere zwischenzeitliche Verluste enthalten. Das bestätigt
weder eine Kaufregel für niedrige Werte noch die Nutzlosigkeit aller
Health-Komponenten. Ein Marktfilter muss zusätzlich Risiko, Handelbarkeit,
Kosten und die konkrete Einstiegsmethode verbessern.

Die täglichen 21-Tage-Fenster überlappen. Es sind keine 954 unabhängigen
Trades. Bei nur jedem 21. Signaltag verbleiben 46 QQQ-Beobachtungen; allein
die mindestens-70-Gruppe umfasst dann 13. Die mittlere Folgerendite dieser
kleinen Gruppe liegt bei −0,45 % statt +1,63 %. Dieser feste Kalenderabstand
ist ebenfalls kein belastbarer neuer Test, zeigt aber die Empfindlichkeit.
Auch die Jahresergebnisse wechseln deutlich. Es wird deshalb weder eine
Trefferwahrscheinlichkeit noch statistische Signifikanz behauptet.

Market Regime wurde ebenfalls nach seinen vorhandenen fünf Zuständen
ausgewertet. Die vollständige konfigurierte ETF-Historie erlaubt hier erst
ab 20.06.2024 einen exakten Score: 587 auswertbare 21-Tage-Labels. Der
80+-Zustand enthält nur 34 QQQ-Tagesbeobachtungen. Seine scheinbar hohe
Trefferquote ist keine ausreichende Grundlage für eine Handelsregel. Für
Vergleiche ist die eigene zeitgleiche Basis nötig, nicht die QQQ-Gesamtbasis
seit 2023. Bericht und Tageswerte liegen privat neben dem obigen Ergebnis.

Weitere Grenzen: splitbereinigte Preisrenditen, keine Wiederanlage von
Ausschüttungen, keine Transaktionskosten, wenige Marktzyklen und bereits
bekannte Jahre. Die festen heutigen Themen-ETFs bilden keine historische
ETF-Auswahlstrategie ab. Die Untersuchung ist retrospektiv und explorativ.
Geprüft wurden die Verschiebung zum Folge-Open, die nachfolgenden Tiefs,
fehlende Zustandswerte sowie die unbeschrifteten letzten 21 Sitzungen.

## 3. Wofür die einzelnen Module künftig zuständig sein sollten

| Modul | Frage | Wenige erklärbare Eingaben | Vorgeschlagene Ausgabe |
| --- | --- | --- | --- |
| QQQ Health | Wie tragfähig ist der aktuelle Nasdaq-Aufwärtstrend? | QQQ zu SMA50/SMA200 und deren Steigung; Beteiligung der damaligen Nasdaq-Mitglieder; Veränderung der Beteiligung | Trend: aufwärts/seitwärts/abwärts; Beteiligung: breit/schmal; Entwicklung: zunehmend/abnehmend |
| Marktbreite | Wie viele Titel oder Bereiche tragen mit? | Nasdaq: Anteil über SMA50/SMA200 und Veränderung 5/20 Tage; 20-Tage-Hoch/Tief; separat 11 Sektor-ETFs; RSP/SPY als zusätzlicher Vergleich | Niveau plus Richtung; Grundgesamtheit und gültiger Nenner immer sichtbar |
| Relative Stärke | Wo sind die Gewinner gegenüber dem Markt? | Bestehende 40/30/30-Ränge; absolute Rendite und Renditedifferenz zu SPY | Rang, positive/negative absolute Entwicklung und Outperformance getrennt |
| RS-Momentum | Welche Gruppen gewinnen an relativer Führung? | Rangverbesserung über 5 und 20 Sitzungen, bei identischen Vergleichsgruppen; Bewegung der relativen Kurslinie | Beschleunigt/konstant/schwächer plus konkrete Rangplätze; kein zweiter Stärke-Score |
| Momentum-Umfeld | Funktionieren starke Aktien zuletzt tatsächlich? | Bereits abgeschlossene 5-/21-Tage-Kohorten früherer Screener-Ergebnisse; positive Rendite, Outperformance und Führungsverlust | Fortsetzung funktioniert / gemischt / viele Fehlschläge, mit Stichprobengröße |
| Market Regime | Welches Muster ergibt sich aus Trend, Beteiligung und funktionierenden Leadern? | Kleine feste Zustandsmatrix aus diesen drei Achsen; Risiko separat | Breiter Aufwärtstrend, selektive Führung, frühe Erholung, Rotation/Seitwärtsmarkt oder Stress |
| Risiko und Einstiegsposition im Screener | Ist die Bewegung überdehnt oder ein Rücksetzer kontrolliert? | Abstand EMA10/20 in % und ATR; Volatilität; Gap-Häufigkeit; Trendzustand | Separate Hinweise und die gewünschten optionalen EMA-Filter, keine automatische Kaufempfehlung |

McClellan und Summation bleiben als Diagnosecharts erhalten. Ob sie über
einfache Beteiligung und Trend hinaus zusätzlichen Prognosewert liefern,
entscheidet ein separater Weglass-Test. Keine doppelte Belohnung nur dafür,
dass drei verwandte Indikatoren gleichzeitig steigen.

Ein fester Ranganstieg hat Grenzen: Ein ETF kann relativ aufsteigen und
absolut fallen. Ein seit Wochen führender ETF kann auf Rang 1 bleiben und
damit keine weitere Rangverbesserung zeigen. Beides darf die Anzeige nicht
als neues Kaufsignal beziehungsweise Schwäche fehlinterpretieren.

Ein Mittelwert aller gleichartig berechneten Perzentilränge ist weitgehend
konstant und eignet sich nicht als Marktindikator. Für Beteiligung eignen
sich Anteile mit positiver Rendite bzw. Outperformance. Die elf US-Sektoren
sollten als eigene breite Ebene vor den 45 teilweise verwandten Themen
stehen. Vergleichsfonds wie HACK/CIBR/BUG erzeugen keine Zusatzstimmen.
Steigende Anleihen, Gold oder Bitcoin dürfen den US-Aktienzustand nicht
automatisch als offensiver einstufen.

Die Nasdaq-Einzeltitelbreite bleibt als **Nasdaq-Breite** beschriftet.
Elf Sektor-ETFs liefern eine breite Sektorperspektive, aber keine vollständige
US-Einzeltitelbreite. Die alte willkürliche Auswahl von 879 Aktien kehrt nicht
zurück. Für einen breiteren historischen Aktienindex brauchen wir dessen
damalige Mitglieder und vollständige Kurs-/Delisting-Daten.

## 4. Konstellationen, die wir gezielt prüfen sollten

Die folgenden Kombinationen sind begründete Hypothesen, keine hier bereits
nachgewiesenen Kauf-/Verkaufsregeln. Zahlenwerte werden erst im Lernzeitraum
festgelegt und anschließend eingefroren.

| Konstellation | Erwarteter Nutzen bzw. Risiko für Momentum-Trading | Was die Prüfung unterscheiden muss |
| --- | --- | --- |
| Index im stabilen Aufwärtstrend; Beteiligung nimmt zu; starke Themen; frühere Leader setzen fort | Plausibler günstiger Kandidat für Fortsetzungs-Trades | Vorteil gegenüber einfachem Trendfilter und ungefiltertem Leaderkorb nach Kosten |
| Index legt eine Pause ein; Beteiligung und relative Führung bleiben stabil; Rücksetzer nicht überdehnt | Kandidat für Fortsetzung nach Rücksetzer | Kontrollierter Rücksetzer gegen bereits beginnenden Trendbruch; EMA-Nähe allein reicht nicht |
| Index steigt, Beteiligung und Leader-Fortsetzung sinken, Führung konzentriert sich | Selektive Führung / möglicher Qualitätsverlust | Index kann weiter steigen; Divergenz ist kein automatisches Verkaufssignal |
| Starker Indexsprung nach großem Rückgang; frühere Verlierer führen | Frühe Erholung bzw. Führungswechsel | Gute Indexrendite kann mit schwacher relativer Rendite der bisherigen Gewinner zusammenfallen |
| Thema steigt hauptsächlich durch einen einzelnen extremen Tag; Rang springt; großer ATR-Abstand | Mögliche Überdehnung oder einmaliger Nachrichteneffekt | Dauerhafte Neubewertung gegen vergänglichen Ausschlag; nicht jeden Gap bestrafen |
| Index fällt; Beteiligung verschlechtert sich; Leader verlieren den Trend; viele Fehlschläge | Plausibler ungünstiger Kandidat für gewöhnliche Long-Fortsetzung | Ausnahmen und spätere Rebounds getrennt behandeln, nicht „alle Aktien fallen“ behaupten |

Ein gutes Marktumfeld und ein schlechter Einstieg können gleichzeitig
vorliegen. Hohe Volatilität ist eine Risikoinformation, keine eindeutige
Prognose der Kursrichtung. Eine hohe breite Beteiligung kann einen reifen
Aufwärtstrend, eine niedrige Beteiligung sowohl Stress als auch eine spätere
Erholung beschreiben; die Richtung der Veränderung ist entscheidend zu testen.

## 5. Forschungsgrundlage und ihre Grenzen

- [Moskowitz, Ooi und Pedersen: Time Series Momentum](https://research-api.cbs.dk/ws/portalfiles/portal/58851003/time_series_momentum_lasse_heje.pdf): dokumentiert mittelfristige Persistenz in mehreren Futures-Anlageklassen. Begründet einen Trend-Baustein, nicht eine bestimmte EMA10-Regel für Aktien-Swings.
- [Moskowitz und Grinblatt: Do Industries Explain Momentum?](https://onlinelibrary.wiley.com/doi/10.1111/0022-1082.00146): Branchenmomentum erklärt einen wesentlichen Teil des untersuchten Aktienmomentums. Begründet die Prüfung von Aktien- und Themenstärke gemeinsam; bestätigt nicht jede heutige Themen-ETF-Zuordnung.
- [George und Hwang: The 52-Week High and Momentum Investing](https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.2004.00695.x): Nähe zum Jahreshoch enthält in ihrer Untersuchung Information über künftige Renditen. Ein sinnvoller zusätzlicher Testkandidat, kein Beleg für blindes Kaufen am Hoch.
- [Da, Gurun und Warachka: Frog in the Pan](https://academicweb.nd.edu/~zda/Frog.pdf): unterscheidet gleichmäßiger entstandene Stärke von diskreten großen Bewegungen. Motiviert einen Test der Pfadqualität, ohne eine willkürliche Glättungsformel als erwiesen auszugeben.
- [Daniel und Moskowitz: Momentum Crashes](https://kentdaniel.net/papers/published/jfe_16.pdf): dokumentiert besondere Risiken nach Kursverlusten, bei hoher Volatilität und starken Gegenbewegungen. Die untersuchten Gewinner-minus-Verlierer-Strategien enthalten Short-Positionen; die Verluste können stark aus dem Rebound früherer Verlierer entstehen. Das ist keine Aussage, dass Long-Positionen bei einem Index-Rebound zwangsläufig verlieren.
- [Moreira und Muir: Volatility-Managed Portfolios](https://www.nber.org/papers/w22208): untersucht risikoadjustierte Vorteile reduzierter Exponierung bei hoher Volatilität für mehrere Faktoren. Motivation für eine eigene Risikodimension, nicht für „hoher VIX = Index fällt“.
- [Kenneth French: Momentum-Portfolios](https://mba.tuck.dartmouth.edu/pages/Faculty/ken.french/Data_Library/det_10_port_form_pr_12_2.html): Standardkonstruktionen verwenden unter anderem Monate 2–12. Ergebnisse daraus lassen sich nicht ohne Prüfung auf unsere kurzfristigere 40/30/30-Mischung übertragen.

Diese Literatur unterstützt die Auswahl prüfbarer Merkmale. Sie liefert keine
fertig kalibrierten Trefferquoten für unsere vier Screener oder für einen
beliebigen 5-/21-Tage-Horizont.

## 6. Wie die neue Logik belastbar geprüft und programmiert werden sollte

1. **Zielgrößen trennen.** QQQ/SPY: Rendite, Verlustpfad und Risiko. Aktien:
   absolute Rendite, Outperformance, Führungsbestand und Ergebnis einer genau
   definierten Einstiegs-/Ausstiegsmethode. Primär 21 Sitzungen; 5 und 63 als
   vorab benannte Zusatzhorizonte. Eine ATR-Ziel/Stop-Variante wäre eine eigene
   Prüfung mit festem ATR vom Signaltag und konservativer Behandlung von Tagen,
   an denen Ziel und Stop beide erreicht werden.
2. **Echte Screener-Kohorten aufzeichnen.** Die vier Fenster und die
   deduplizierte Union getrennt testen. Exakte damalige Filter, Liquidität,
   ADR, RS-Pool und Mitgliedschaft verwenden; keine heutige Aktienliste in
   die Vergangenheit übertragen. Fehlt die nötige Historie, nur den kleineren
   Testkorb ausweisen und die echten Ergebnisse ab jetzt archivieren.
3. **Keine Zukunft als Live-Eingabe.** Das heutige Momentum-Umfeld darf nur
   bereits vergangene Ergebnisse früherer Kohorten verwenden. Beispielsweise
   ist die inzwischen vollständig beobachtete 21-Tage-Entwicklung des vor
   21 Sitzungen ausgewählten Korbs heute bekannt. Die noch ausstehende Zukunft
   des heutigen Korbs ist ausschließlich ein späteres Ergebnislabel.
4. **Einfach anfangen.** Vergleiche ohne Marktfilter, mit einfachem Preis-Trend
   und mit dem bestehenden Score. Dann Beteiligungsrichtung, Themenkontext,
   Leader-Fortsetzung und Pfadqualität einzeln hinzufügen bzw. weglassen.
   Zusätzliche Komplexität muss nach Kosten einen stabilen Zusatznutzen zeigen.
5. **Zeitlich sauber prüfen.** Kleine Zahl vorab festgelegter Kandidaten,
   rollierende Lern-/Prüfblöcke, keine überlappenden zukünftigen Labels über
   Abschnittsgrenzen. Zeitblöcke und gemeinsam bewegte Aktien berücksichtigen;
   tägliche Tausende Datenzeilen nicht als unabhängige Ereignisse zählen.
   Jahr, Sektor und Marktphase separat zeigen; Resultate gegen einzelne
   Ausreißertage und Annahmen zu Ausführung/Kosten prüfen.
6. **Retrospektiv ehrlich bleiben.** 2023–2026 wurden bereits betrachtet und
   sind für weitere Ideen keine unberührte Bestätigungsstichprobe. Neue
   Modelle vor einer prospektiven Papierprüfung festhalten. Für Aussagen über
   Krisenrobustheit fehlt eine längere Historie mit weiteren unabhängigen
   Krisen. Fünf Live-Handelssitzungen prüfen Betrieb und Datenabgleich, nicht
   die statistische Prognosequalität einer Strategie.
7. **Erst dann Produktformeln umstellen.** Gemeinsame datierte Preisbasis →
   versionierte Merkmale → nachvollziehbare Zustandsmatrix → getrennte
   Risikohinweise. Replay eines historischen Tags darf keine spätere Eingabe
   sehen. Datenlücken sind unbekannt, keine Null. Sichtbar bleiben Methodik,
   Grundgesamtheit, Datenstand und Gründe eines Zustandswechsels. Falls ein
   Prognosemodell später nützlich ist, dessen Wahrscheinlichkeit separat
   kalibrieren und mit Unsicherheit sowie Stichprobengröße anzeigen.

## Empfohlene Reihenfolge

Zuerst die vollständigen Screener-Ergebnisse und ihre späteren Ergebnisse
archivieren; daraus einen ehrlichen Fortsetzungs-Baustein entwickeln. Parallel
QQQ Health und Marktbreite in Trend, Niveau und Veränderung aufschlüsseln.
Danach eine kleine Market-Regime-Zustandsmatrix gegen die einfachen
Vergleichsmodelle testen. Die bestehenden 40/30/30-RS-Gewichte bleiben dabei
erhalten; Rang-Momentum und Einstiegsposition bleiben eigene Angaben.

Keine neuen frei erfundenen Score-Gewichte und keine Prognoseampel allein
aufgrund dieser ersten deskriptiven Tabelle. Kein Push, Merge oder Deployment.
