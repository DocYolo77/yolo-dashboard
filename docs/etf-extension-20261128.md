# Acht zusätzliche Referenzgruppen

Lokal ergänzt am 28.11.2026. Kursdaten bleiben auf dem gemeinsamen EOD-Stand
19.11.2026. Kein Push, Merge oder Deployment.

| Gewünschte Gruppe | Referenz | Bereich | Einordnung und Anbieterquelle |
| --- | --- | --- | --- |
| Cannabis | MSOS | Themen | [AdvisorShares Pure US Cannabis](https://advisorshares.com/etfs/msos/); US-Schwerpunkt ausdrücklich im Gruppennamen |
| Drones | DRNZ | Themen | [REX Drone ETF](https://www.rexshares.com/drnz/); zivile und militärische Drohnen sowie zugehörige Technologie |
| Genomics | GNOM | Themen | [Global X Genomics & Biotechnology](https://www.globalxetfs.com/funds/gnom/); Genomik und Biotechnologie |
| Memory & Storage | DRAM | Themen | [Roundhill Memory ETF](https://www.roundhillinvestments.com/etf/dram/); Speicherchips und Speichertechnologie |
| Photonics & Optics | LYTE | Themen | [Roundhill Photonics & Optics](https://www.roundhillinvestments.com/etf/lyte/); US-Listing, kein gleichnamiges UCITS-Produkt |
| Quantum Computing | QTUM | Themen | [Defiance Quantum ETF](https://www.defianceetfs.com/qtum/); Referenz enthält auch Machine Learning und verwandte Technologien |
| Rare Earth Metals | REMX | Themen | [VanEck Rare Earth and Strategic Metals](https://www.vaneck.com/us/en/investments/rare-earth-strategic-metals-etf-remx/overview/); umfasst auch weitere strategische Metalle |
| Silver | SLV | Weitere Märkte | [iShares Silver Trust](https://www.ishares.com/us/products/239855/ishares-silver-trust-fund); Silberpreis-Referenz, getrennt von Silberminen SIL |

## Daten und Oberfläche

- 100 statt 92 Referenzprodukte, 91 statt 83 Gruppen.
- 52 statt 45 Themen, weiterhin 11 Sektoren; Weitere Märkte wächst auf 10.
- Alle 100 Schlusskurse und bereinigten Kurshistorien liegen vor. Die Rohkurse
  der neuen Referenzen waren bereits im privaten Tagesarchiv enthalten.
  Die ergänzende Massive-Splitabfrage für alle acht Referenzen und den
  gesamten archivierten Zeitraum ergab den GNOM-Reverse-Split vom 02.09.2025
  (4:1). Er wurde verarbeitet. Keine Kursreihe wurde erfunden oder durch
  einen anderen Fonds verlängert; die unveränderliche Phase-1-Revision bleibt
  unberührt.
- Sechs neue Referenzen haben jeweils 252 Chart-Sitzungen; DRAM hat 161 und
  LYTE 75 Sitzungen. DRNZ hat nach Begrenzung auf das Chart-Fenster 252.
  Verbindliche Einzelzählungen stehen im Monitor-Export.
- LYTE besitzt echte 1W-/1M-/3M-Renditen und erscheint in der Bubble-Map.
  Für 6M, vollständigen RS-Score und Rang-Momentum fehlt noch Vorlauf.
  Dies wird angezeigt und nicht zu Null gemacht.
- Aktuell sind 51/52 Themen-Scores und alle 11 Sektor-Scores verfügbar.
  Die 40/30/30-Gewichte bleiben unverändert. Themen und Sektoren behalten
  getrennte Vergleichskreise.
- Bekannte neue Fonds werden anhand ihres dokumentierten Startdatums erst
  nach 126 Renditesitzungen plus dem 5T-Vergleichsfenster aufgenommen: 132
  beobachtete Handelssitzungen. An beiden Rangvergleichstagen werden dieselben
  aufgenommenen ETFs verwendet. Ein fehlender Kurs eines bereits
  aufgenommenen Fonds bleibt ein echter Fehler und verkleinert den Kreis
  nicht stillschweigend. Die Methodik ist als ETF-RS v4 gekennzeichnet.
- Englische Suchbegriffe wie Drones, Genomics, Photonics und Silver führen
  auch zu den deutsch beschrifteten Gruppen.

## Bestände und ihre Grenzen

Datierte Bestände für MSOS, DRAM und LYTE liegen zum 30.09.2026 vor, für DRNZ
zum 30.06.2026. Die aufklappbaren Listen zeigen diese älteren Stände explizit.
Für GNOM, QTUM und REMX lieferte die Quelle Bücher zum 25.11.2026. Diese
liegen nach dem aktuellen Kurs-Snapshot und werden nicht rückwirkend dem
19.11. untergeschoben. Die Gruppen zeigen bis zu einem passenden Datenstand
einen Hinweis zur fehlenden Bestandsliste. Das blockiert ihre ETF-Renditen
und Scores nicht. Es wurden keine alten semantischen Aktien-Baskets ergänzt.

## Market Regime bleibt vergleichbar

Die Anzeigeerweiterung ist keine neue Prognosekalibrierung. Deshalb ist die
bisherige 45-Themen-Basis für Regime-Breite und Themen-Outperformance jetzt
explizit in der Regime-Konfiguration festgehalten. Die acht Markt-/Stil-ETFs
bleiben ebenfalls gleich. QQQ Health bleibt bei 10,6 und Market Regime bei
16,1 zum 19.11.2026. Die getrennte RS-Liste umfasst dagegen den erweiterten
Themenkreis; ihre Rangpositionen können sich durch neue Vergleichsgruppen
ändern. Die mehrjährige Kalibrierung verwendet weiterhin dieselben 53
ETF-Eingangsreihen und ist reproduzierbar.

## Prüfung

Vollständiger Lauf: 581 Python-Tests und 35 Untertests sowie 203
JavaScript-Tests erfolgreich. Die vorhandene, zunächst fehlende
Projektabhängigkeit yfinance wurde in der lokalen virtuellen Umgebung
ergänzt; Git-Bash wurde für die Shell-Tests nur im Prozesspfad aktiviert.
Die Betriebssystemeinstellungen wurden nicht geändert.

Automatisiert geprüft werden unter anderem neue Referenzen und Kategorien,
Trennung von Silber und Silberminen, bekannte kurze Fondshistorie gegenüber
echten Datenlücken, identische Vergleichskreise, unveränderte Regime-Basis,
englische Suche und Übereinstimmung der Exporte. Der Browser-Test bestätigt
91 Gesamtpunkte, 52 Themenpunkte, LYTE ohne erfundenen Score, aufklappbare
datierte Bestände, den fehlenden historischen GNOM-Bestand sowie SLV unter
Weitere Märkte. Die Übersicht zeigt 51/52 Themen und 100/100 Historien.

Der private Store enthält die Splitantwort und die erweiterten Charts.
Öffentliche Exporte enthalten keine Schlüssel oder privaten Rohkursarchive.
