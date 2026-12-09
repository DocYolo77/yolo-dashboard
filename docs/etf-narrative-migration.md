Aktueller Stand 28.11.2026: [Acht Gruppen ergänzt: 100 Referenzen, 52 Themen](etf-extension-20261128.md). Der ältere Migrationsstand unten dokumentiert die ursprüngliche Auswahl. Market Regime bleibt auf seiner expliziten 45-Themen-Basis.

Aktueller Stand 28.11.2026: [Nasdaq-Breite repariert und mehrjährige Kalibrierung abgeschlossen](nasdaq-breadth-calibration.md). Frühere Aussagen zur Yahoo-Breite und Health 10,0 unten sind überholt.

# ETF-Themen und Relative Stärke

Stand: 25.11.2026. Die lokalen Kursdaten enden am 19.11.2026; es wurde kein
neuer EOD-Handelstag importiert und nichts gepusht, gemergt oder veröffentlicht.

## Aktiver Datenweg

Die freigegebene Auswahl in config/etf_universe.json umfasst 92 Referenzen,
darunter 45 primäre Themen-ETFs und 11 Sektor-ETFs. Der ETF-Monitor liefert
splitbereinigte Kursrenditen ohne Dividenden. build_etf_narratives.py erstellt
mit etf_relative_strength.py den RS-Score und das Rang-Momentum sowie optional
die Titellisten. Konfiguration: config/etf_narrative_scoring.json.

Alte semantische Baskets, etwa Beauty / Cosmetics Products, werden nicht mehr
gelesen. Vergleichs-ETFs erweitern weder den Ranking-Kreis noch die Titelliste.
Die 45 Themen und die 11 Sektoren haben jeweils einen eigenen Ranking-Kreis.
Markt/Stil, internationale und Makroreferenzen behalten ihre Kursvergleiche;
Bitcoin und Ethereum erhalten keine erfundene Aktienliste.

## ETF-RS-Score v3

Für jede der drei Kursrenditen wird der Perzentilrang im festen Vergleichskreis
ermittelt. Gleiche Renditen erhalten gleiche mittlere Ränge (Midranks).

    RS-Score = 0,40 × RS-Rang 1M + 0,30 × RS-Rang 3M + 0,30 × RS-Rang 6M

1M/3M/6M entsprechen 21/63/126 Handelssitzungen. Der Score liegt auf einer
0–100-Skala; Midranks müssen deren Endpunkte nicht erreichen. Zur Anzeige der
Rangposition wird der ungerundete Gesamtwert sortiert. Gleichstände erhalten
eine gemeinsame mittlere Position, etwa Rang 3,5. Rundung im Rechenkern auf
zwölf Dezimalstellen verhindert, dass reine Gleitkomma-Artefakte Gleichstände
aufbrechen. Die Anzeige des Scores wird erst danach gerundet.

Der Score verwendet ausschließlich die Kursentwicklung des primären ETFs.
Aktienzahl, Geldmarktpositionen, fehlende ausländische Kurse und fehlende
Bestandslisten beeinflussen ihn nicht. Der alte strukturelle Mischscore und
seine Glättung für kleine Aktien-Baskets sind abgelöst. Die 40/30/30-Gewichte
sind die explizite Nutzervorgabe, keine empirisch optimierten Parameter.

## RS-Momentum und Geschwindigkeit

    Momentum 5T = Rangposition vor fünf Handelssitzungen − heutige Rangposition
    Geschwindigkeit = Momentum 5T / 5

Beispiel: Rang 20 auf Rang 8 bedeutet +12 Plätze, also +2,4 Plätze pro
Handelstag. Positiv bedeutet Aufstieg, negativ Rückgang, null keine Veränderung.
Auch halbe Rangplätze sind wegen Gleichständen möglich. Momentum bleibt vom
Score getrennt und kann separat sortiert werden. Ein schwaches Thema kann
positives Momentum haben; ein starkes Thema kann bereits zurückfallen.

Die historischen Rangpositionen werden aus den vorhandenen bereinigten Kursen
rekonstruiert. Jeder historische Tag verwendet nur seine damaligen 21/63/126
Handelssitzungen, dieselben Gewichte und dieselben 45 bzw. 11 Vergleichs-ETFs.
Es werden keine früheren Scores mit abweichenden Gewichten verglichen. Das
ist eine rekonstruierte Historie der heutigen festen Auswahl, kein archivierter
historischer ETF-Auswahlprozess. Unvollständige Peer-Historien ergeben „—“
statt eines Vergleichs mit einer verkleinerten Gruppe oder eines falschen Nulls.

## Themenumfeld im Market Regime

Der Durchschnitt interner Perzentilränge ist konstruktionsbedingt ungefähr 50.
Er wäre ein ungeeigneter Marktstärke-Indikator. Die neue 30-%-Themenkomponente
verwendet deshalb den Anteil der 45 Themen, deren Kursrendite SPY übertrifft,
über 1M/3M/6M ebenfalls 40/30/30 gewichtet. Jedes primäre Thema zählt einmal.

Seit der Umstellung auf ETF-Market-Regime v4 stammen auch die anderen 70 % aus ETFs: 40 % Themenbreite aus den 45 primären Themen-ETFs (Anteile über EMA10/EMA20/SMA50, intern 40/35/25) und 30 % Markt-Momentum aus VTI, SPY, RSP, QQQ, MDY, IWM, IWF und IWD (gleiche Anteile positiver 1W-/1M-/3M-Renditen). Die alte gefilterte Aktienauswahl und ihr Thrust gehen nicht mehr ein. Zentrale Konfiguration: config/market_regime_etf.json. VIX ist nur eine separate Einordnung.
Der Methodikwechsel setzt den Regime-Score-Delta zurück; es wird keine Änderung
gegenüber einer anders berechneten Vorversion behauptet. QQQ Health behält
seine eigenen Formeln. Hoher ETF-RS bedeutet relative Führung, keine Zusage
positiver absoluter Renditen; diese bleiben separat sichtbar.

## Bestände und aktuelle Abdeckung

Alle 92 ETF-Kurshistorien liegen splitbereinigt vor. Die versionsgebundene
Ergänzung im privaten Store wurde aus vorhandenen Rohkursen und der vollständigen
Massive-Splitabfrage für alle 92 Referenzen (23.01.2025–19.11.2026) erstellt.
SOXX/ITA-Splits vom 05.11.2026 sind enthalten. Die Phase-1-Revision bleibt
unverändert. Aktuell sind 45/45 Themen-Scores samt Momentum und 11/11 Sektor-
Scores samt Momentum verfügbar. Vergleichstag für 5T ist der 12.11.2026.

Die Titellisten bleiben aufklappbar und verwenden die getrennt gekennzeichnete
Quelle ETFIQ mit Anbieter-Verweis und Bestandsdatum. Die Massive-ETF-Global-
Bestandsabfrage ist im verbundenen Tarif nicht enthalten. 55/56 Bestandslisten
liegen vor, darunter 44/45 Themen; AMLP fehlt. Veraltete Bücher und fehlende
internationale Aktienkurse werden sichtbar gekennzeichnet. Diese offenen
Zusatzdaten blockieren die ETF-RS-Auswertung und das Regime nicht mehr.
Der separat angezeigte Aktien-RS kann weiterhin ohne 12M berechnet sein; dies
wird erklärt und fließt nicht in den ETF-Score ein.

Die alten Publisher-/KI-Taxonomie-Workflows sind im lokalen Branch stillgelegt.
Der vorbereitete private EOD-Workflow exportiert die neuen Daten ohne Push,
öffentlichen Upload oder Deployment. Historische Methoden bleiben als Archiv
erhalten. Alte UI-Regressionstests lesen eine nicht ausführbare Fixture; neue
RS-/Momentum-Tests und Browserprüfungen testen den aktiven Datenweg.

## Prüfung

Die Seite „Relative Stärke“ (Tab 05, bisher Narratives) enthält eine interaktive Momentum-Map für die 45 Themen
bzw. die separat ausgewählten elf Sektoren. X zeigt die 1M-Outperformance
gegenüber SPY, Y die 3M-Outperformance, jeweils als Renditedifferenz in
Prozentpunkten. Nullachsen bilden Führend, Aufholend, Schwächer werdend und
Zurückbleibend. Diese Achsen sind keine RS-Perzentilränge.

Grün bedeutet positives Rang-Momentum über fünf Handelssitzungen, Rot negatives,
Grau unverändert oder nicht verfügbar. Dies verwendet bewusst das vorhandene
RS-Rang-Momentum, keine neu erfundene RS-Linien-/Durchschnittskennzahl aus der
Bildvorlage. Alle Punkte haben dieselbe Größe; die unvollständigen ETF-Bestände
erzeugen keine optische Gewichtung nach Titelzahl. Filter betreffen die Map;
die Achsen bleiben innerhalb derselben Kategorie auch beim Filtern und Suchen
stabil. Überfahren bzw. Tastaturfokus zeigt die Kennzahlen; Klick, Enter oder
Leertaste öffnet die zugehörige Titelliste in der Tabelle. Gelber Rand markiert
Auswahl/Fokus. Auf Mobilgeräten scrollt nur die Diagrammfläche horizontal.

Die Map benötigt keine zusätzlichen API-Abfragen. Datenstand und Quellen sind
dieselben wie bei der Tabelle. Fehlende Koordinaten werden ausgelassen, echte
Nullwerte dargestellt. Die Map ist bei Markt-/Stil- und Makroreferenzen verborgen.

Tests decken 40/30/30, positive/negative/Null-Momentumwerte, Gleichstände,
fehlende historische Peers, getrennte Vergleichskreise und den Ausschluss
späterer Kurse aus historischen Rängen ab. Ein Export ohne jegliche Bestands-
und Einzelaktiendaten liefert weiterhin alle 45/11 Scores und Momentumwerte.
Die Abnahme über fünf echte laufende Handelssitzungen vor Deployment bleibt
ein eigener, noch offener Schritt.


## Übersicht und QQQ Health

Die aktive Übersicht liest keine dashboard_state.json, market_features.json oder
alte narratives.json mehr. Sie benötigt den datierten ETF-Export, den privaten
EOD-Store sowie den vorhandenen Nasdaq-/globalen Marktsnapshot. Ein Legacy-Modus
bleibt ausschließlich für historische Formeltests erhalten. Der neue Export
enthält keine eligible_universe_size, alte 879er-Auswahl oder deren Leadership-
Rangliste. Die Nasdaq-Breite wird separat ausgewiesen. Die drei unteren Karten
zeigen Nasdaq-100-Indikatoren, die fünf höchsten Themen-RS-Scores und die fünf
größten positiven Themen-Rangaufstiege über 5T.

QQQ Health bleibt: 25 % QQQ-Trend, 30 % Nasdaq-100-Breite, 20 % McClellan,
15 % Summation, 10 % Hoch/Tief. Der QQQ-Trend vergibt 25/25/20/15/15 Punkte
für Schlusskurs über EMA10, Schlusskurs über EMA20, EMA10 über EMA20,
Schlusskurs über SMA50, Schlusskurs über SMA200. Die Breite gewichtet die
Nasdaq-Anteile über EMA10/EMA21/SMA50/SMA200 mit 25/35/25/15. McClellan wird
über die Normalverteilungsfunktion seines Z-Scores auf 0–100 abgebildet.
Summation kombiniert Z-Score-Niveau (70 %) und Lage über dem SMA10 des
Z-Scores (30 %). Hoch/Tief ist der Rang des aktuellen normalisierten Werts
in bis zu 120 Sitzungen. Die historischen Startparameter sind nicht als neue
Kalibrierung ausgegeben. Der Nasdaq-Snapshot meldet zuletzt für alle vier
verwendeten Durchschnitte 0 %. Da diese Quelle noch nicht gegen die Einzeltitel
geprüft ist, steht direkt am Score und auf der Detailseite ein konkreter Hinweis.
Die vorhandenen Nullwerte werden weder ersetzt noch stillschweigend als geprüft
bezeichnet. Mit den vorhandenen Kursen vom 19.11.2026 ergibt ETF-Regime v4
16,1 Punkte (vorher 24,9 unter anderer Basis), QQQ Health bleibt 10,0.


Navigation Relative Stärke: Alles (Startansicht), US Märkte, Sektoren, Narrative und Themen, Global, Weitere Märkte. Die gemeinsame Momentum-Map zeigt alle 83 primären Gruppen; neun Vergleichsprodukte bleiben innerhalb ihrer Gruppe. Die Kategorieanzahlen zählen Gruppen, nicht Vergleichsprodukte. Jede Kategorie besitzt dieselbe Map mit den jeweiligen Gruppen. Für Markt-, Global- und weitere Referenzen werden keine Themen-Ränge erfunden; fehlendes RS-Momentum ist grau. Klick auf einen Punkt führt zur Tabellenzeile, bei Themen/Sektoren zusätzlich zu den verfügbaren ETF-Positionen.
