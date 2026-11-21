# ETF-Themen statt alter Aktien-Baskets

Stand der lokalen Umstellung: 21.11.2026, EOD-Kurse vom 19.11.2026.

## Aktiver Datenweg

`config/etf_universe.json` bleibt die freigegebene Auswahl: 92 Referenzen,
45 primäre Themen. `build_etf_monitor.py` liefert die ETF-Kursrenditen,
`build_etf_narratives.py` die tatsächlichen Positionen der primären ETFs,
die Aktienkennzahlen und die neuen Scores. Die Detailseite und die Übersicht
verwenden ausschließlich diese Exporte. `index.html` führt auf die neuen
Module; alte Hash-Links zu Regime, Health und Narratives bleiben nutzbar.

Die alte semantische Taxonomie wird nicht als Datenersatz gelesen. Beauty /
Cosmetics Products und andere alte Kleinstgruppen sind kein Teil des neuen
Katalogs. Vergleichs-ETFs erzeugen keine zusätzlichen Gruppen oder Mitglieder.
Sektoren haben ebenfalls eine Titelliste, zählen aber nicht nochmals zum
Themenumfeld. Markt-/Stil-, internationale und Makroreferenzen sind separate
Vergleichsprodukte; Bitcoin/Ethereum erhalten keine erfundene Aktienliste.

Die alten Publisher- und KI-Taxonomie-Workflows sind in diesem lokalen Branch
stillgelegt. Der vorbereitete private EOD-Workflow exportiert Monitor und
Themen neu; er veröffentlicht weder Daten noch eine Website. Nichts wurde
gepusht oder aktiviert. Historische Methoden bleiben als Rechenbibliothek und
Archiv erhalten. Der historische UI-Test liest eine nicht ausführbare Fixture;
er prüft nicht die neue Oberfläche. Deren Tests stehen in etf_monitor.test.mjs.

## Struktureller Score v2

Die zentralen Parameter stehen in `config/etf_narrative_scoring.json`.

| Anteil | Eingabe |
| --- | --- |
| 40 % | Rang der primären ETF-Kursrendite unter den 45 Themen: 1M 25 %, 3M 40 %, 6M 35 % |
| 25 % | Anteil der auswertbaren Aktien über einer steigenden SMA50 |
| 20 % | Anteil der auswertbaren Aktien mit strukturellem RS mindestens 80 |
| 15 % | Anteil der auswertbaren Aktien mit positiver Monatsrendite |

Struktureller Aktien-RS verwendet Ränge im gesamten CS/ADR-EOD-Universum,
keinen Rang nur innerhalb des Themas und keinen vorgeschalteten Screener.
Seine Gewichte sind 1M 20 %, 3M 35 %, 6M 30 %, 12M 15 %. Mindestens die ersten
drei Horizonte müssen vorliegen. Die aktuellen Chart-Exporte enthalten keine
vollständige 12M-Rendite; die verfügbaren Gewichte werden normiert und der
fehlende Horizont ausdrücklich in der Titelliste genannt. Gleiche Renditen
erhalten gleiche mittlere Ränge; kein alphabetischer Vorteil.

Die drei Aktien-Anteile werden gleichgewichtet nach Titeln gerechnet, nicht
als absolute Trefferzahl oder Summe von Einzel-Scores. Zusätzlich gilt die
symmetrische Glättung `(Treffer + 5) / (auswertbare Titel + 10)`. Beispiel:
6/6 positive Titel bleiben ungeglättet 100 %, gehen aber mit 68,75 % ein;
59/59 gehen mit 92,75 % ein. Bei gleicher 50/50-Verteilung ergibt jede
Gruppengröße weiterhin 50 %. Das glättet kleine positive UND negative Extreme.
Es ist ein vorläufiger, noch nicht empirisch kalibrierter Parameter.

Ein vollständiger Themen-Score erfordert mindestens fünf auswertbare Aktien,
80 % Titelabdeckung, 80 % Abdeckung des positiven Aktiengewichts, eine
vollständige Bestandsliste und höchstens 45 Kalendertage alte Bestände.
Kasse und bekannte Geldmarktpositionen zählen nicht als Aktien. Nicht
auswertbare Titel bleiben in der Liste sichtbar. Fremde Börsenkürzel werden
nicht automatisch auf ähnlich benannte US-Ticker abgebildet.

Das neue Themenumfeld ist der gleichgewichtete Mittelwert der gültigen
Themen-Scores, verfügbar ab 80 % Themenabdeckung. Es ersetzt die frühere
30-%-Komponente im Market Regime; Breadth 40 % und Momentum 30 % bleiben.
Fehlende Themen werden weder durch alte Baskets ersetzt noch durch eine
Neu-Verteilung der 30 % versteckt. Methodikwechsel setzt Score-Delta zurück.
QQQ Health hat keine Narrative-Komponente und behält seine eigenen Formeln.

## Quellen und verbleibende Datenlücken

Die Massive-ETF-Global-Bestandsabfrage ist im verbundenen Tarif nicht enthalten.
Die separate Bestandsquelle ist deshalb ETFIQ mit Anbieter-Verweis und Datum,
nicht Massive und nicht als direkt beim Anbieter verifiziert ausgegeben.
`refresh_etf_holdings.py` speichert datierte Originalbücher privat. Bücher nach
dem EOD-Tag dürfen eine ältere Sitzung nicht rückwirkend klassifizieren.

Aktuell sind Bestandslisten für 55 von 56 Sektor-/Themenreferenzen vorhanden,
darunter 44 von 45 Themen. AMLP fehlt: ETFIQ liefert keine Datei, die öffentliche
ALPS-Schnittstelle antwortet ohne Zugriffsberechtigung mit HTTP 401. Dafür wird
keine Liste aus einer unpassenden alten Gruppe oder aus Top-10-Angaben erfunden.

Alle 92 ETF-Kurshistorien sind jetzt splitbereinigt verfügbar. Die Ergänzung
liegt versionsgebunden außerhalb der unveränderten Phase-1-Revision und wurde
offline aus den vorhandenen Rohkursen und der vollständigen Massive-Splitabfrage
für alle 92 Referenzen vom 23.01.2025 bis 19.11.2026 erstellt. Darunter sind die
SOXX-/ITA-Splits vom 05.11.2026; unbereinigte Renditen wurden nicht verwendet.

26/45 Themen erfüllen derzeit alle Score-Anforderungen. Die übrigen scheitern
an fehlenden/veralteten Beständen oder an unzureichender Kursabdeckung ihrer
internationalen Aktien. Der US-Store deckt diese ausländischen Börsen nicht ab.
Deshalb sind ETF-Renditen und Titellisten nutzbar, der gesamte Regime-Score
bleibt aber ausdrücklich offen. Diese Datenlücken sind nicht durch weitere
lokale Formeländerungen lösbar; sie benötigen passend datierte Bestände bzw.
zusätzliche internationale Kursdaten. Keine Freigabe für Deployment abgeleitet.
