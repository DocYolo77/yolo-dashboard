# Vollständiger Themenkorb im Momentum Regime · 08.12.2026

`etf-market-regime-v5` verwendet alle 52 primären Themen-ETFs aus der
freigegebenen Themenstruktur. Neu im Regime enthalten sind MSOS, DRNZ, GNOM,
DRAM, LYTE, QTUM und REMX. Vergleichs-ETFs erhalten keine zusätzliche Stimme.
Die Regime-Konfiguration muss genau zur Themenstruktur passen; ausgelassene
oder doppelte Themen werden abgelehnt.

Die Gewichte bleiben erhalten: 40 % Themenbreite, 30 % Markt-Momentum,
30 % Anteil der Themen mit Outperformance gegenüber SPY. Die Markt-Komponente
verwendet weiterhin acht Markt-/Stil-ETFs. Themenbreite verwendet EMA10,
EMA20 und SMA50 mit 40/35/25. Der SPY-Vergleich gewichtet 1M/3M/6M mit
40/30/30. VIX bleibt eine separate Kontextanzeige.

Jeder ausreichend lange beobachtete ETF zählt gleich. Der bekannte Fondsstart
bestimmt die Teilnahme je Vergleichszeitraum: 1M braucht 22, 3M 64 und 6M
127 gültige Sitzungen. LYTE hat im aktuellen Stand vom 07.12.2026 erst
86 Sitzungen. Es ist deshalb vollständig in der Themenbreite sowie im 1M-
und 3M-SPY-Vergleich enthalten. Im 6M-Vergleich nehmen 51 von 52 ETFs teil.
Diese Abdeckung erscheint unter dem Regime-Score und wird im FAQ erklärt.
Der eigenständige 1M/3M/6M-Themen-RS-Rang von LYTE bleibt bis zur nötigen
Historie weiterhin offen; der Regime-Vergleich ist keine Rangberechnung.

Fehlende Renditen ausreichend alter ETFs und fehlende SPY-Vergleichswerte
blockieren die jeweilige Komponente und damit den Gesamtwert. Es werden
weder fehlende Renditen als null behandelt noch fremde ETF-Kurse eingesetzt
oder Gewichte zwischen den Zeiträumen umverteilt. Fondsbestand und Anzahl
der enthaltenen Aktien verändern die Stimmengewichte nicht.

Die bisherige retrospektive Kalibrierung in `data/score_calibration.json`
betrifft den alten 45er-Korb (`etf-market-regime-v4`). Sie wird unverändert
als historischer Vergleich erhalten und nicht als Kalibrierung des neuen
52er-Korbs ausgegeben. Die neue Methodik ist entsprechend gekennzeichnet;
eine Prognosewirkung wird nicht behauptet. Ein Vorher/Nachher-Delta über den
Methodikwechsel wird nicht als tägliche Marktbewegung angezeigt.

Für den abschließenden Stand wurde die Massive-Kurshistorie auf den 07.12.2026
fortgeschrieben und mit dem vollständigen Korb neu ausgewertet. QQQ-Chart,
QQQ Health, Screener und ETF-Scores verwenden dieselbe EOD-Version; die
QQQ-Health-Formel bleibt unverändert. Der Regime-Score beträgt 36,4.
Das private vollständige Exportpaket und die lokale Vorschau enthalten dieselben
geprüften Daten. Bei identischem Handelstag erkennt der Tageslauf
eine geänderte Regime-Methodik und verwendet kein altes Score-Paket weiter.
Die Abnahme über fünf echte automatische Handelssitzungen bleibt offen.

## Noch offene Kontextdaten

CSI 300 ist der chinesische Aktienindex für 300 große und liquide Werte aus
Shanghai und Shenzhen. Die konfigurierte Yahoo-Kennung `000300.SS` lieferte
beim letzten Abruf keine verwertbare Historie; das ist in `snapshot.json`
als Ausfall dokumentiert.

Der aktive neue Kontext-Builder `refresh_market_context.py` lädt die
Yahoo-Marktreihen und VIX, ruft aber die alten Funktionen für CNN Fear & Greed
und Put/Call aus `build_data.py` nicht auf. Beide Felder fehlen deshalb im
neuen Snapshot und werden als `null` an die Oberfläche weitergereicht.
Die sichtbaren Karten wurden übernommen, die Datenanbindung nicht.
Diese Untersuchung ergänzt noch keine neue Sentimentquelle und ändert den
CSI-300-Datenabruf nicht.
