# Vier feste Screener und eine kombinierte Ergebnisliste

Lokaler Arbeitsbranch: `phase-3/fixed-screeners`. Einstieg: `stock-screener.html`.
Die bisherige Oberfläche und ihre historischen Regelsets bleiben erhalten.

## Vereinbarte Regeln

Jedes der vier Zeitfenster (1W, 1M, 3M, 6M) verlangt:

- Schlusskurs strikt über SMA50 **und** SMA200.
- Durchschnittlicher Tagesumsatz der letzten 20 Sitzungen mindestens 10 Mio. USD.
- ADR20 strikt größer als 4 %.
- RS-Rang strikt größer als 85, zusätzlich höhere Kursrendite als SPY.
- Abstand zur SMA50 strikt kleiner als 5 ATR-Extension.

1W/1M/3M/6M entsprechen 5/21/63/126 echten Handelssitzungen. RS ist das
bisherige Positions-Perzentil: Position / Anzahl gültiger Titel × 100,
auf eine Dezimalstelle gerundet. Die Rangpopulation umfasst diesmal den
vollständigen Phase-1-Stammaktien-/ADR-Bestand mit gültiger Rendite je
Zeitfenster; keine implizite Market-Cap- oder Healthcare-Ausnahme. Gleiche
Renditen werden nach Ticker sortiert. Die Rangpopulation je Horizont und
die SPY-Renditen stehen im Export. Der zusätzliche SPY-Test ist ein
separater Performancevergleich, kein neuer zusammengesetzter RS-Score.

Ø Tagesumsatz ist Mean(VWAP × Volumen), ADR20 ist Mean((Hoch/Tief − 1) × 100).
ATR14 und Extension verwenden die bestehende einfache True-Range-/ATR%-Formel.
Splits werden durch den Phase-1-Export berücksichtigt, Dividenden nicht.

Die fünfte Liste ist die Vereinigungsmenge der vier Trefferlisten. Jeder
Ticker erscheint genau einmal; `matched_presets` bewahrt alle Treffer-
Zeitfenster. In dieser Ansicht wird der höchste qualifizierende RS-Rang
mit seinem passenden SPY-Vergleich angezeigt und das Zeitfenster benannt.

## Optionaler EMA-Filter

Der Haken ist standardmäßig aus: alle Treffer bleiben sichtbar. Aktiviert
begrenzt er den signierten Abstand auf einschließlich −4 % bis +4 %.
Auswahl: EMA10 oder EMA20, nur EMA10, nur EMA20. Fehlende EMAs erfüllen
den Nähefilter nicht. Kein Ausschluss aus den ursprünglichen vier Listen.
Suche, Sortierung, Ticker-Kopie und CSV-Export berücksichtigen die Auswahl.

## Daten und lokale Vorschau

```powershell
..\.venv\Scripts\python.exe scripts/build_fixed_screeners.py --store ../private-eod
python -m http.server 8766 --bind 127.0.0.1
```

Der Builder pinnt `latest.json` einmal, überprüft Revision und Stichtag
und verwendet ausschließlich vorhandene Dateien. Keine API-Aufrufe,
keine Schlüssel und kein erneuter Erstimport für diese Vorfilterung.
Die Ergebnisdatei wird atomar ersetzt. Mit Stand 19.11.2026:
1W 58, 1M 118, 3M 125, 6M 138; Union 181. Davon 151 nahe EMA10 oder EMA20.

## Abendlicher GitHub-Workflow: vorbereitet, noch nicht aktiviert

Im Projekt existiert bereits ein älterer geplanter Refresh-Workflow. Der
neue `nightly_fixed_screeners.yml` nutzt stattdessen den Phase-1-SQLite-Store
und den neuen Offline-Screener. Zeitfenster ist 20:43 New York, mit UTC-
Terminen für beide DST-Lagen. GitHub kann Ausführungen verzögern; die zweite
Ausführung ist bei gleicher Snapshot-Version idempotent.

Für einen dauerhaft privaten Store ist ein **online verfügbarer Linux-Runner**
mit den Labels `self-hosted`, `linux`, `yolo-eod` vorgesehen. Er braucht:

- den bereits aufgebauten Phase-1-Store auf privatem dauerhaftem Speicher;
- Repository-Variable `YOLO_EOD_STORE` mit dem absoluten Pfad auf diesem Runner;
- Repository-Secret `MASSIVE_API_KEY` mit Zugriff im vorgesehenen EOD-Slot.

Der Workflow übernimmt den Code des Default-Branches und führt keine PR-
Änderungen auf dem privaten Runner aus. GitHub-hosted Runner bieten allein
keinen dauerhaften SQLite-Speicher; ein Cache wird nicht als Datensicherung
ausgegeben. Der Job bricht ohne vorhandenen Store ab statt erneut 460 Tage
abzurufen. Es erfolgen nur warme Aktualisierung, Datenprüfung und privater
Export. Ein vollständig separater Backup-Plan bleibt für den Betrieb nötig.

`--keep-versions 2` im geplanten Job hält aktuelle Version plus Rückfallversion
und löscht nur ältere, eindeutig benannte generierte Snapshot-Verzeichnisse
unter demselben privaten Store. Die rohe SQLite-Historie und Review-Eingaben
bleiben erhalten. Lokal wird diese Bereinigung nicht ohne das explizite Flag
aufgerufen. Retention ist kein Ersatz für eine Datenbanksicherung.

**Aktivierung ausstehend:** Ein Runner wurde nicht eingerichtet und der
Workflow nicht auf `main` übernommen. GitHub-Schedules werden nur vom
Default-Branch gestartet. Kein Merge, kein Deployment, kein öffentlicher
Upload der Datenbank. Community-Veröffentlichung und Datenlizenz bleiben
separate Entscheidungen.

## Vorgemerkter nächster Umbau

Narrative und Relative-Stärke-Liste sollen ETF-basiert neu aufgebaut werden:
Sektoren wie XLF/XLK plus wichtige liquide Branchen-/Themen-ETFs als
Referenz. Themenstruktur und Aktienzuordnungen gemeinsam neu prüfen.
Dieser Screener benutzt keine Narrative-Zuordnungen; die bestehende
Taxonomie wurde dafür nicht verändert.

## Validierung

Die lokalen Tests decken Schwellenwerte, fehlende Werte, RS/SPY-Trennung,
EMA an/aus, Vereinigungsmenge, gemeinsame Snapshot-Version, Fehlerfälle,
Erhalt des letzten erfolgreichen Exports und begrenzte Export-Aufbewahrung ab.
Im Browser sind die vier Listen, die Union, Suche sowie EMA an/aus und die
beiden Einzel-EMA-Modi mit den echten Ergebnissen vom 19.11. geprüft.
Die Mobilansicht vermeidet Seitenüberlauf; die breite Tabelle lässt sich
innerhalb ihrer Karte scrollen. CSV-Inhalt und Filterauswahl sind getestet;
der Datei-Download ließ sich im eingebetteten Browser nicht abschließend
bestätigen, nachdem die automatisierte Download-Beobachtung unterbrochen wurde.


## Markenfarben und Ticker-Vorschau

Die Akzentfarbe ist das Gelb `#f3e100` der YOLO-Investing-Homepage. Negative
EMA-Abstände sind rot, auch innerhalb des gelben Nähe-Badges. Der Spaltenname
lautet „50-SMA (D) - ATR ext.“ (auch im CSV).

Ticker öffnen bei Maus-Hover, Tastaturfokus oder Antippen eine mittelgroße
Chartvorschau. Schwarz-weiße Tageskerzen und Volumen, EMA10 weiß, EMA20 orange,
SMA50 rot. Escape, Schließen und Filterwechsel schließen die Vorschau.

Der Offline-Builder exportiert für jeden Screener-Treffer die letzten 126
Sitzungen nach `data/screener_charts/<eod_version>/<ticker>.json`. Die Dateien
werden im Browser einzeln bei Bedarf geladen und zwischengespeichert. Alle
Charts sind auf dieselbe unveränderliche EOD-Version wie die Ergebnisliste
festgelegt; Schlusskurs und letzte Durchschnitte werden beim Export abgeglichen.
Ein fremder oder veralteter Chart wird nicht als aktueller Verlauf angezeigt.
Es gibt hierfür keine zusätzlichen Massive-API-Abfragen.

Validierung: 149 Python-Tests, 35 Untertests und 179 Node-Tests erfolgreich.
Browserprüfung: gelbe aktive Auswahl, rote negative EMA-Werte, KOD-Kerzen und
alle drei Durchschnittslinien auf Desktop und 390-Pixel-Mobilansicht geprüft.
Die Änderungen und Kursdateien bleiben lokal; kein Push, Merge oder Deployment.


## Dashboard-Bereiche und ruhige Gestaltung

Die gemeinsame Navigation umfasst Überblick, Market Regime, QQQ Health,
Marktbreite, Narratives, Screener, Traderechner, Reviews & Training,
Track Records und Wichtige Posts. Opportunities ist aus den neuen Ansichten
und dem Market-Overview-Export entfernt. Die historische index.html bleibt
als unveränderte Altversion erhalten und wird in der neuen Navigation nicht
verlinkt.

Die Schrift Geist ist lokal unter assets/fonts eingebunden (Variable TTF,
Quelle: Google Fonts / google/fonts/ofl/geist, SIL OFL liegt daneben).
Ausgewählte Steuerelemente sind schwarz/weiß, Score- und Treffer-Badges neutral.
Grün/Rot signalisieren positive/negative Veränderungen und EMA-Abstände.
Das Brandgelb bleibt sparsam bei Logo und weiterführenden Links.

marktbreite.html zeigt vollständige Nasdaq-Historien für MCSI-Z-Score und
10-SMA, MCO-Z-Score, SMA5/EMA10/EMA21/SMA50/SMA200-Beteiligung und High/Low.
Jeder Chart hat 1M/3M/Alle (21/63/alle Sitzungen) und schaltbare Reihen.
Die zusätzlichen Zeitreihen werden vom bestehenden Build-Market-Overview-
Builder aus dem gleichen Review-Input übernommen, ohne neue API-Abfragen.
Die abschließenden fünf Durchschnittsreihen enthalten im Quellenbestand
0 Prozent; dies wird als übernommener, noch nicht separat geprüfter
Quellenwert erklärt. Nasdaq-100-Breadth und Dashboard-Universum bleiben getrennt.

Die Detailseite enthält Regime-Komponenten, ETF-Abstände zu Durchschnitten,
VIX, globale Markttabellen, Sentiment, alle QQQ-Health-Komponenten,
54 bestehende Narratives mit Suche und Sortierung sowie die vier bisherigen
Review-/Training-Angebote. Track Records und wichtige Posts verwenden die
sechs Original-Links aus der Altversion. Ihre Inhalte werden nicht kopiert
oder als neu verifiziert ausgegeben. Der ETF-basierte Narrative-Umbau bleibt offen.

Der Traderechner unterstützt Long/Short, EUR/USD, Single/2-Stop und R-Ziele.
Eine explizite manuelle USD-je-EUR-Eingabe vermeidet eine versteckte Gleichsetzung
beider Währungen; 1 ist als Platzhalter gekennzeichnet. Ungültige Eingaben
entfernen die bisherigen Ergebnisse. Bei ungerader Stückzahl werden die
realen Stop-Anteile angezeigt. Keine Orders, kein Live-FX, keine Gebühren/Slippage.


Abschlussprüfung der neuen Bereiche: 149 Python-Tests + 35 Untertests und
184 Node-Tests erfolgreich. Desktop-Navigation, alle vier Breadth-Charts,
21-Sitzungen-Auswahl, Reihenwahl, alle Track-/Post-Ziele, vier Reviews und
54 Narrative geprüft. Rechner: Long/Short und ungültiger Stop geprüft, alte
Ergebnisse werden dabei entfernt. Mobilprüfung bei 390 × 844: kein horizontaler
Seitenüberlauf, Chart-ViewBox passt sich an, Achsen bleiben lesbar.


### Korrektur: alte Browser-Module nach UI-Umbau

Die Übersicht konnte mit neuer HTML-Datei und altem, zwischengespeichertem
JavaScript geladen werden. Das alte Modul griff auf die entfernte Opportunities-
Tabelle zu und brach vor den drei Charts ab. HTML-Stylesheets, Einstiegsmodule
und deren lokale Modulimporte tragen jetzt einen konsistenten Versionsparameter.
Ein Darstellungsfehler wird außerdem nicht mehr fälschlich als fehlgeschlagener
Datenabruf ausgegeben. Ein Regressionstest rendert das aktuelle HTML-Vertragsmodell
mit dem echten Export und prüft alle drei SVG-Charts sowie 1M/1Y.
Browserprüfung: drei Charts sichtbar, 1M = 24 Sitzungen und 1Y = 252 Sitzungen,
jeweils bis 19.11.2026. Keine Daten neu importiert oder nach außen übertragen.


### Einzelne Modulansichten

Jeder Detail-Tab zeigt ausschließlich den ausgewählten Bereich. Die Hash-URLs
bleiben als Direktlinks erhalten; bei Tabwechsel werden die anderen Module
vollständig ausgeblendet, der Seitentitel aktualisiert und die Ansicht nach
oben gesetzt. Browser-Zurück/Vorwärts bleibt nutzbar. Vor dem Start sind die
Bereiche verborgen, damit kein langer Sammelinhalt kurz aufblitzt.


## Angewendete ursprüngliche ETF-Auswahl (original-92-v1)

Aktualisierung 21.11.2026: Die anschließend beschriebene erste Anzeige ist
durch die vollständige Umstellung in [etf-narrative-migration.md](etf-narrative-migration.md)
abgelöst. Alle 92 ETF-Historien sind inzwischen bereinigt verfügbar; die neue
Themenberechnung ersetzt die alten Baskets auch im aktuellen Regime-Export.

Die freigegebene Auswahl steht in config/etf_universe.json: exakt 92 unterschiedliche
Referenzprodukte, 8 Markt/Stil, 11 Sektoren, 54 Branchen/Themen, 10 international,
9 Marktmonitor. Die 54 Themen-Produkte sind in 45 Gruppen eingeordnet, mit einem
primären ETF und separat aufklappbaren Vergleichsprodukten. SOXX/SMH sind eine
Halbleiter-Gruppe, HACK/CIBR/BUG eine Cybersecurity-Gruppe. Keine DeepVue-Ergänzungen
wie Quantum, Genomics oder Bitcoin-Miner. Bitcoin/Ethereum stehen nur im Marktmonitor
mit IBIT/ETHA als Referenzprodukten; keine zugehörige Aktienliste wird erfunden.

Die Detailansicht und die Übersicht verwenden data/etf_monitor.json anstelle der
alten Narrative-Liste. Primär-ETF-Renditen sind keine Structural Scores und keine
RS-Perzentile des Aktienuniversums. SPY-Outperformance ist die Renditedifferenz in
Prozentpunkten, keine prozentuale Quotientenkennzahl. Vergleichsprodukte werden
nicht mehrfach in die Gruppenrangliste gezählt. Die historischen Regime-/Health-
Scores werden nicht nachträglich mit einer anderen Themenmethodik umgerechnet.

Offline-Export:

    python scripts/build_etf_monitor.py --store <privater-eod-store>

Exportiert alle verfügbaren Schlusskurse desselben Handelstages, berechnet Renditen
aber ausschließlich aus den geprüften splitbereinigten Chartdateien derselben
Snapshot-Version. Keine Rendite wird aus der unbereinigten Rohhistorie geschätzt;
fehlende Historien werden ausdrücklich als fehlend angezeigt. Am 19.11.2026 liegen
92/92 Schlusskurse und 4/92 bereinigte Historien vor (SPY, QQQ, RSP, IWM).

Der Phase-1-Builder exportiert ab jetzt zusätzlich die Chartdateien aller 92
Referenzen aus den bereits gemeinsam geladenen Tageskursen und denselben
Split-Ereignissen. Sie werden nicht dem Common-Stock/ADR-Screener zugeschlagen.
Dafür werden keine zusätzlichen Einzel-ETF-API-Abfragen eingeführt. Beim nächsten
vollständigen Builder-Lauf werden die vorhandenen ETF-Rohhistorien bereinigt und
exportiert; ein erneuter Erstimport ist dafür nicht erforderlich.

Der vorbereitete nächtliche Workflow übergibt zusätzlich --etf-output und erzeugt
die ETF-Datei nur im privaten Runner-Store. Er bleibt auf diesem Branch inaktiv;
kein automatischer öffentlicher Upload, kein Deployment, kein Push.
