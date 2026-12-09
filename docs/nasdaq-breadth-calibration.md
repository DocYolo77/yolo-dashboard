# Nasdaq-Breite und Kalibrierung · 28.11.2026

Die Nasdaq-Berechnung ist repariert. Alle Breite-Indikatoren verwenden echte,
splitbereinigte Kurse und historische Mitgliederwechsel. Die mehrjährige
retrospektive Prüfung ist abgeschlossen; die bestehenden Gewichte und
Zustandsschwellen bleiben erhalten, weil die gewählten Alternativen keine
belastbare Verbesserung außerhalb des Lernzeitraums zeigen.

## Fehler und Reparatur

Der alte Yahoo-Builder behandelte fehlende Schlusskurse beim Vergleich mit
Durchschnitten als False und teilte durch die komplette Spaltenzahl. Ein
vollständig fehlender letzter Handelstag konnte dadurch als 0 % Beteiligung
erscheinen. Beide Yahoo-Einstiegspunkte verwenden jetzt dieselbe geprüfte
Berechnung. Die aktive Übersicht verwendet den gepinnten Massive-Export.

Fehlende Kurse werden nicht aufgefüllt. Der Nenner enthält nur gültige
Vergleiche innerhalb der am jeweiligen Tag gültigen Auswahl. Mindestens 95 %
des konfigurierten Kreises müssen auswertbar sein. SMA200 braucht 200
aufeinanderfolgende Kurse. EMA-Berechnungen starten nach einer Kurslücke mit
neuem Vorlauf. Fehlende Daten werden weder zu Null noch als darunter liegende
Aktie gezählt. Unvollständige terminale Eingaben verhindern einen neuen Export.

Die Mitgliederhistorie stammt aus den datierten Datendateien von
[jmccarrell/n100tickers](https://github.com/jmccarrell/n100tickers).
Es wird kein fremder Code ausgeführt. Die Jahresanschlüsse werden geprüft;
die rekonstruierte Zusammensetzung stimmt mit der offiziellen
[Nasdaq-Liste vom 02.11.2026](https://www.nasdaq.com/docs/global-indexes/NDX)
überein. Die großen jährlichen Änderungen wurden zusätzlich gegen Nasdaq-
Mitteilungen gegengeprüft. Dies ist eine öffentliche Rekonstruktion mit
archivierten Quellen und Prüfsummen, keine lizenzierte offizielle historische
Mitgliederdatei. Umbenennungen und vorübergehende Mitglieder bleiben enthalten.

## Umfang und Ergebnis

201 Kursreihen wurden über den Massive-Connector von Anfang 2022 bis zum
19.11.2026 privat archiviert. Das umfasst 148 historische Nasdaq-Ticker und
53 primäre Themen-/Markt-ETFs. Der SPY-Kalender enthält 1.226 Sitzungen. Die
aktuelle Preisbasis von 154 Referenzen wurde gegen die unveränderliche lokale
EOD-Version geprüft. Ein nachträglicher einheitlicher Split-Maßstab darf
zurückgerechnet werden; beliebige Abweichungen werden abgelehnt.

McClellan verwendet ratio-adjustierte Advances/Declines (Faktor 1000) und
EMA19 minus EMA39. Summation kumuliert MCO mit einem dokumentierten
Startoffset. Die Z-Scores verwenden 200 Sitzungen und mindestens 80 gültige
Beobachtungen; die Signallinie ist ein SMA10. Hoch/Tief sind neue
Schlusskurshochs minus -tiefs über 20 Sitzungen. Der Health-Perzentilrang
normalisiert jede Beobachtung mit ihrem damaligen gültigen Nenner.
Die Sigma-Linien sind Orientierung, keine garantierten Wahrscheinlichkeiten.

Zum 19.11.2026: EMA10 9,9 %, EMA21 21,8 %, SMA50 39,6 %, SMA200 39,4 %.
Alle 101 aktuellen Kurse sind vorhanden; SMA200 hat 99 gültige Vergleiche.
QQQ Health beträgt nach der vollständigen historischen Neuberechnung 10,6;
Market Regime bleibt 16,1. QQQ-Chart und Health verwenden beide 645,04 USD.
Die Oberfläche zeigt 120 vollständig datierte Breite-Sitzungen. Die früheren
Zwischenwerte 10,0 und 10,2 beschreiben überholte Berechnungsstände. Deltas
zur alten Berechnungsbasis werden nicht angezeigt.

## Mehrjährige Kalibrierung

- Lernzeitraum: 2023–2024; letzte auswertbare Beobachtung 29.11.2024.
- Validierung: 2025; letzte auswertbare Beobachtung 01.12.2025.
- Anschließender retrospektiver Test: 2026 bis 21.10.2026.
- 2022 dient dem Vorlauf. 21 Sitzungen zwischen den Abschnitten verhindern,
  dass Lernlabels in den nächsten Abschnitt hineinreichen. Die letzten
  21 Sitzungen besitzen noch keine vollständigen zukünftigen Ergebnislabels.

Es werden sechs vorab definierte Gewichtungen und 13 binäre Warnschwellen
je Modell ausschließlich im Lernzeitraum verglichen. Der gewählte Kandidat
wird mit Prüfsumme archiviert, bevor Validierung und Test ausgewertet werden.
Diese Warnschwellen sind Diagnosen, keine stillschweigende Neudefinition aller
vier bzw. fünf Zustandsklassen. Die 40/30/30-Zeithorizontgewichte der Themen-RS
werden nicht verändert.

Primäres Diagnoseziel ist ein mindestens 5-prozentiger zwischenzeitlicher
Rückgang in den folgenden 21 Sitzungen, hier für QQQ und SPY anhand von
Intraday-Tiefs. Das ist ein Risikodiagnosetest, keine Handelsstrategie und
nicht die Definition aktueller Marktgesundheit. Die 2026er Auswertung ist
retrospektiv; sie wird nicht als zuvor völlig unberührter Live-Test ausgegeben.

| Balanced Accuracy | QQQ bisher / Kandidat | Regime bisher / Kandidat |
| --- | ---: | ---: |
| Validierung 2025 | 0,668 / 0,632 | 0,680 / 0,651 |
| Test 2026 | 0,449 / 0,455 | 0,483 / 0,532 |

Die Verbesserung im 2026er Abschnitt allein rechtfertigt keine nachträgliche
Auswahl. Die Kandidaten waren in der vorgelagerten Validierung schlechter.
Eine gepaarte Block-Bootstrap-Auswertung mit 21er-Blöcken und festem Seed
liefert für die Validierungsdifferenz zum bisherigen Modell die Intervalle
[-0,0955; 0,0048] (QQQ) und [-0,1380; 0,1298] (Regime); beide enthalten Null.
Überlappende Tageslabels werden nicht als unabhängige Ereignisse ausgegeben.
Im Lern- und Validierungsabschnitt stehen konservativ 22 bzw. 10 disjunkte
21er-Fenster zur Verfügung.

IDGT hat vor Ende 2023 keine passende Historie in dieser Datenquelle. Es wird
kein anderer Fonds, keine alte Strategie und kein Einzelaktienkorb eingesetzt.
Stattdessen werden fehlende Beiträge im früheren Lernzeitraum konservativ
zwischen ihrem schlechtesten und besten möglichen Beitrag begrenzt. Für die
aktuelle Formel beträgt die maximale Score-Spanne dort 1,7 Punkte. Die
Kandidatenauswahl verwendet die ungünstige Kennzahlgrenze; ungewisse
Klassifikationen werden ausdrücklich gezählt. Ab 2025 liegt die vollständige
45er-Historie vor. Die Auswahl der heutigen 45 ETFs bleibt retrospektiv fest
vorgegeben; eine historische Auswahlstrategie wird damit nicht behauptet.

**Entscheidung:** Bestehende Gewichte und Zustandsschwellen beibehalten.
Die Scores beschreiben den aktuellen Marktzustand. Eine verlässliche Prognose
weiterer Kursrückgänge ist durch diese Untersuchung nicht belegt. Die Abnahme
über fünf echte Handelssitzungen bleibt ein eigener Schritt vor Deployment.

## Reproduktion und laufende Aktualisierung

```sh
python scripts/calibrate_market_history.py --store /private/eod --output /private/eod/calibration/reports/multi-year.json --summary-output data/score_calibration.json
python scripts/build_nasdaq_breadth.py --store /private/eod --output /private/eod/nasdaq-breadth/REVISION/nasdaq_breadth.json --history-output /private/eod/nasdaq-breadth/REVISION/history.csv
python scripts/build_market_overview.py --eod-store /private/eod
```

Der Aggregatebericht liegt in `data/score_calibration.json`. Eingangsdateien,
Tageswerte, Mitgliederdateien, Prüfsummen und eingefrorener ZIP-Stand liegen
im privaten Store. Der eingefrorene Datensatz umfasst etwa 6,5 MB; SQLite und
Einzelkurse werden nicht in Git aufgenommen.

Neue EOD-Versionen behalten bereits abgerufene Split-Ereignisse in
`splits.json`. Der Nachtlauf kann das längere private Preisarchiv aus den
inkrementellen SQLite-Daten verlängern; ein neuer Vollimport ist dafür nicht
nötig. Neue Splits werden genau einmal verarbeitet, Korrekturen desselben
Handelstags bleiben möglich. Die datierten Mitgliederdateien müssen bei
Indexänderungen weiter gepflegt werden; unbekannte Mitglieder oder
unvollständige Daten führen zu einem sichtbaren Fehler statt erfundener Werte.
Der Workflow wurde lokal angepasst; er wurde nicht auf GitHub aktiviert.
Kein Push, Merge oder Deployment gehört zu diesem Lauf.
