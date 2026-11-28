# Scores, Marktbreite und Momentum: lokale Umsetzung

Stand: 28.11.2026. Gemeinsamer Kursdatenstand: 19.11.2026.
Branch: `phase-3/fixed-screeners`. Kein Merge nach main, kein Deployment.

## Sichtbare Berechnung

Die neue Oberfläche zeigt beschreibende Zustände und messbare Einzelwerte.
Die bisherigen QQQ-Health- und ETF-Regime-Mischscores bleiben unverändert
als ausdrücklich gekennzeichnete Vergleichsstände aufklappbar. Ihre früheren
retrospektiven Tests sind kein Nachweis für eine zuverlässige Prognose. Die
öffentlichen Daten markieren die alten Gesamtscores als `comparison_only`;
die sichtbare Methodik lautet `market-diagnostics-v1`.

- QQQ Health: eigener QQQ-Trend, Nasdaq-Anteil über SMA50/SMA200, Veränderung
  der Beteiligung über 5 und 20 Sitzungen, gültige Nenner, langfristige
  Kurslage und separater EMA-Abstand. Kein Durchschnitt mehr aus mehreren
  verwandten Breite-Oszillatoren als sichtbarer Gesamtwert.
- Marktbreite: vier Nasdaq-Diagnosecharts bleiben erhalten. Ein fünfter Chart
  zeigt die elf US-Sektor-ETFs über SMA50. Er ist ausdrücklich keine komplette
  US-Einzeltitelbreite. Niveau und Veränderung werden getrennt dargestellt.
- Relative Stärke: 40/30/30 für 1M/3M/6M bleibt erhalten. Zusätzlich zum
  5T-Rangaufstieg wird nun der 20T-Rangaufstieg separat berechnet, angezeigt
  und sortiert. Beide Vergleiche rekonstruieren denselben aktuellen
  aufgenommenen Vergleichskreis. Ein fehlender früherer Preis ergibt kein
  geschätztes Rang-Momentum. LYTE bleibt mit kurzer Historie gekennzeichnet.
- Market Regime: Zustandsmatrix mit SPY als US-Trendanker, Nasdaq-Beteiligung
  und Sektorbeteiligung. QQQ bleibt als eigener Indexzustand separat. Das
  RSP/SPY-Verhältnis ist ein zusätzlicher erklärender Vergleich, keine
  weitere gleichgewichtete Stimme in einer scheinbar präzisen Prognosezahl.
- Momentum-Umfeld: tatsächliche frühere Screener-Auswahlen statt eines
  weiteren Kurs-Mischscores. Ergebnisse werden erst nach vollständig
  vergangenen 5 bzw. 21 Sitzungen angezeigt.

Die Matrix in `config/market_diagnostics.json` verwendet explizite
**beschreibende Startparameter, keine empirisch optimierten Schwellen**:
Trend aufwärts bei Kurs über SMA50 und positiver SMA50-Veränderung über 20
Sitzungen; abwärts bei Kurs darunter und negativer Veränderung. Ab 60 %
Beteiligung wird breit, unter 40 % schmal beschrieben; ±5 Prozentpunkte
dienen der Richtungseinordnung. Eine frühe Erholung erfordert einen zuvor
mindestens zehnprozentigen Abstand zum 63T-Schlusshoch, positive 5T-Rendite
und zunehmende Beteiligung ohne schon bestätigten Aufwärtstrend. Das ist
keine Aufforderung, eine bestimmte Position einzugehen.

Breiter Aufwärtstrend, selektive Führung, frühe Erholung, Abwärtstrend,
Stress und Übergang/Rotation werden durch nachvollziehbare Gründe erklärt.
Unvollständige erforderliche Eingaben ergeben unbekannt statt Risk Off.

## Tatsächliche Screener-Kohorten

Der tägliche Lauf archiviert die vier exakten Auswahlen und ihre deduplizierte
Union privat unter `momentum-cohorts/DATUM/REVISION.json`. Regeln erhalten
einen eigenen Fingerabdruck. Die ursprüngliche Erfassungszeit und die
Hash-Prüfsumme des Inhalts sind unveränderlich; ein erneut ausgeführter Lauf
darf sie nicht umdatieren. Das Archiv überlebt das Aufräumen alter großer
Snapshot-Exporte. Es werden keine historischen Auswahlen aus der heutigen
Aktienliste rückgerechnet.

Für ein beobachtetes Ergebnis gilt:

1. Signal nach Schluss von t; Einstieg zum tatsächlichen Open von t+1.
2. Schluss von t+5 bzw. t+21 als Ergebnis; nur vollständig vergangene
   Sitzungen werden verwendet.
3. Erfasst sein muss die Auswahl spätestens vor dem jeweiligen Einstiegs-Open
   um 09:30 Uhr New York. Später initialisierte historische Auswahlen zählen
   nicht als rechtzeitig dokumentierte Beobachtungen.
4. Pro Screener werden Anzahl, Anteil positiver Kursrenditen, gleichgewichtete
   mittlere Kursrendite und Renditedifferenz zu SPY gezeigt. Die Union enthält
   jeden Ticker genau einmal. Die optionalen EMA-Nähefilter sind dabei aus.
5. Ein fehlender oder ungültiger Einzelkurs blockiert das ganze betreffende
   Korbergebnis; ein fehlender Verlierer darf nicht die Rendite erhöhen.
   Keine Treffer, noch nicht vergangener Zeitraum und fehlende Kurse sind
   unterschiedliche Zustände. Fehlende Werte sind nie Nullrenditen.
6. Die Ergebnisse sind brutto, splitbereinigt, ohne Dividendenwiederanlage
   und Handelskosten. Sie beschreiben vergangene Kohorten, weder eine
   ausführbare Strategie noch eine kalibrierte Gewinnwahrscheinlichkeit.

Aktuell gibt es erst eine initialisierte Auswahl zum alten Datenstand vom
19.11.2026. Deshalb zeigt die Oberfläche **Erfassung läuft**. Daraus wird
kein Momentum-Erfolgswert erfunden. Für eine Prognoseprüfung brauchen wir
rechtzeitig dokumentierte künftige Auswahlen und mehrere Marktphasen.
Fünf echte laufende Handelssitzungen prüfen den Betrieb; sie reichen nicht
zur statistischen Bestätigung einer Handelsstrategie.

## Tageslauf und Reproduktion

`run_nightly_screeners.py` erzeugt mit den vorhandenen ETF-/Nasdaq-Optionen
jetzt auch die privaten Diagnose- und Overview-Exporte. Das gilt auch beim
erneuten Lauf derselben EOD-Version. Ein vorhandener Store wird inkrementell
fortgeschrieben; dieser Umbau benötigt keinen weiteren Vollimport.
Die Live-Ausführung braucht wie bisher den Massive-Zugang und den privaten
persistenten Store. Ein aktuellerer EOD-Tag wurde hier nicht importiert.

Offline-Reproduktion des vorhandenen lokalen Stands:

```powershell
..\.venv\Scripts\python.exe scripts/build_etf_narratives.py --store 'D:\Nathan\Dashboard2.0\private-eod'
..\.venv\Scripts\python.exe scripts/build_market_diagnostics.py --store 'D:\Nathan\Dashboard2.0\private-eod'
..\.venv\Scripts\python.exe scripts/build_market_overview.py --eod-store 'D:\Nathan\Dashboard2.0\private-eod'
```

Die Preise, Nasdaq-Breite, sektoralen ETF-Charts, Diagnosen und Overview sind
auf dieselbe unveränderliche Version gepinnt. Datums-/Versionsabweichungen
werden abgelehnt. Die Nasdaq-95-%-Abdeckung bleibt zwingend. Die gemeinsame
Preisversion ersetzt nicht die weiterhin separat datierten globalen
Markttabellen oder ETF-Bestände.

## Review und verbleibende Abnahmen

Vollständige Prüfung: 593 Python-Tests und 35 Untertests sowie 207 Frontend-Tests erfolgreich. Der Offline-Tageslauf erzeugt zusammenpassende private Diagnosen und Overview. Die mobile Statuskarte wurde auf 390 Pixeln ohne Inhaltsüberlauf geprüft; negative Veränderungen erscheinen rot.

Die automatisierten Prüfungen und der Offline-Tageslauf prüfen unter anderem
den richtigen Folge-Open, Zukunftsdaten, regelveränderte Auswahlen,
nachträgliche Erfassung, fehlende Verlierer, leere Listen, Archiveintegrität,
Trend/Beteiligungs-Unterscheidung und synchronisierte Exporte. Browser-QA
prüft Überblick, getrennte Detailseiten, alle fünf Breitecharts, 5T-/20T-Ränge
sowie Desktop und Mobilansicht. Die Validierungs-Workflows enthalten diese
neuen Module; sie veröffentlichen keine Website.

Für den Review-Push wird eine zulässige GitHub-Schreibverbindung benötigt.
Die gespeicherte GitHub-Anmeldung wurde entsprechend der Nutzervorgabe
nicht verwendet. In der aktuellen Sitzung gibt es auch keinen temporären
GitHub-Token. Ein erfolgreicher GitHub-Actions-Lauf und ein öffentlicher
Review-Link können erst nach einem tatsächlichen Push bestätigt werden.
Deployment und die Abnahme über fünf echte laufende Sitzungen bleiben
separate, noch nicht erledigte Schritte.
