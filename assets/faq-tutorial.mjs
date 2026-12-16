export const sections = [
  {
    "id": "start",
    "title": "1 · So gehst du durch das Dashboard",
    "intro": "Ein Ablauf vom Marktumfeld bis zur einzelnen Position. Die Module beschreiben verschiedene Dinge und ersetzen keine eigene Handelsentscheidung.",
    "items": [
      [
        "Ablauf in sechs Schritten",
        "1. Überblick: Renditen und Beteiligung lesen. 2. Momentum Regime und Marktbreite: Kursabstände und Veränderungen vergleichen. 3. Relative Stärke: führende und aufholende ETFs suchen. 4. Screener: Aktien und EMA-Nähe prüfen. 5. Chart und Traderechner: Einstieg, Stop und Größe planen. 6. Reviews und Track Records: Entscheidungen dokumentieren.",
        "Diese Reihenfolge verbindet das Marktumfeld mit der Auswahl und Größe einer einzelnen Position."
      ],
      [
        "Was zeigt jeder Tab?",
        "Überblick fasst die Kennzahlen zusammen. Momentum Regime zeigt Markt- und QQQ-Kennzahlen gemeinsam. Marktbreite enthält die Beteiligungsindikatoren. Relative Stärke vergleicht ETFs und öffnet deren Bestände. Screener liefert vier Vorauswahlen und ihre Kombination. Traderechner berechnet Positionen. Reviews & Training, Track Records und Wichtige Posts öffnen die zugehörigen Unterlagen.",
        "FAQ / Tutorial erklärt die Kennzahlen und Bedienelemente. Jeder Tab zeigt sein eigenes Modul."
      ],
      [
        "Farben und leere Werte",
        "Grün steht bei Zahlen für positive Veränderung, Rot für negative. Eine negative Zahl kann fachlich trotzdem interessant sein, etwa ein Kurs knapp unter EMA20. Ausgewählte Schaltflächen sind neutral; Gelb setzt einzelne Akzente.",
        "Fehlende Kennzahlen und Karten ohne Messwerte werden ausgeblendet. Eine echte 0 ist ein gültiger Messwert und bleibt sichtbar. Farbe allein ist kein Kauf- oder Verkaufssignal."
      ]
    ]
  },
  {
    "id": "daten",
    "title": "2 · Datenstand, Handelstage und Qualität",
    "intro": "Immer zuerst das Handelsdatum lesen. Ein Abruf am Sonntag erzeugt keinen neuen US-Aktienschlusskurs.",
    "items": [
      [
        "EOD, Handelsdatum und Abrufzeit",
        "EOD bedeutet Schlussdaten eines Handelstags. Das Handelsdatum gehört zu den angezeigten Kursen; die Abrufzeit sagt, wann die Daten geladen wurden. An Wochenenden gilt für Aktien der letzte Handelsschluss.",
        "Aktien- und ETF-Kennzahlen beziehen sich auf denselben US-Handelstag. Krypto und globale Märkte zeigen ihren eigenen Kursstand."
      ],
      [
        "Zeiträume 1T, 1W, 1M, 3M, 6M und 1Y",
        "T = Handelssitzung, nicht Kalendertag. 1W nutzt 5, 1M 21, 3M 63 und 6M 126 Sitzungen. Ein Chart zeigt bis zu 252 Kerzen.",
        "Ein 21-Sitzungen-Vergleich benötigt den heutigen Schluss plus den Schluss von vor 21 Sitzungen, also 22 Preise. Feiertage werden übersprungen."
      ],
      [
        "Quellen und Preisbereinigung",
        "US-Aktien und ETF-Kurse werden um Aktiensplits bereinigt. Dividenden werden hier nicht wiederangelegt: Das sind Kursrenditen, keine Total Returns. Nasdaq-Mitglieder und ihre historischen Zuordnungen bilden die Nasdaq-Breite. ETF-Bestände stammen separat von ETFIQ bzw. den Anbietern; globale Markttabellen von Yahoo Finance.",
        "Ein Kurs vor einem 2:1-Split wird halbiert, damit der Split keinen künstlichen Kursverlust erzeugt. Ein Split darf nur einmal angewendet werden."
      ],
      [
        "Abdeckung und gültiger Nenner",
        "Ein Prozentwert verwendet nur Titel mit ausreichender, gültiger Historie. Die Nasdaq-Indikatoren benötigen mindestens 95 % Datenabdeckung ihrer jeweils erforderlichen Mitglieder. Eine Lücke wird nicht als fallende Aktie oder als Null eingesetzt.",
        "Beispiel: 60 von 100 gültigen Aktien über SMA50 ergeben 60 %. Bei unzureichender Abdeckung wird kein verlässlicher Gesamtwert ausgegeben."
      ],
      [
        "Verschiedene Universen",
        "Nasdaq-Breite zählt historische Nasdaq-100-Mitglieder; ETF-Breite zählt alle 100 ETFs mit ausreichender Historie. Themen-RS vergleicht konfigurierte Themen-ETFs. Der Aktien-Screener verwendet aktive US-gelistete Stammaktien und ADRs mit gültigen Kursen. Das sind bewusst unterschiedliche Grundgesamtheiten.",
        "Der Themenvergleich bewertet jeden primären ETF einmal. Die Anzahl seiner Fondspositionen verändert die Anzahl seiner Stimmen nicht."
      ],
      [
        "Globale Märkte und Kryptowährungen",
        "Futures, Europa, Asien, Rohstoffe und Krypto haben eigene Handelszeiten. Deshalb besitzt jede Zeile ihren eigenen Kursstand. Ein Kryptotagesbalken vom heutigen Datum kann noch laufen und wird als vorläufig gekennzeichnet.",
        "Der Zeitstempel des Abrufs ist kein Beleg für einen gemeinsamen Börsenschluss. Fehlgeschlagene Abrufe bleiben als fehlend sichtbar; alte Preise werden nicht als neu ausgegeben."
      ]
    ]
  },
  {
    "id": "chart",
    "title": "3 · Kurschart und Durchschnitte",
    "intro": "Alle Linien beziehen sich auf tägliche Schlusskurse. Die Linien messen Trend und Abstand, keine zukünftigen Kurse.",
    "items": [
      [
        "Kerzen OHLC und Volumen",
        "Open = Eröffnung, High = Tageshoch, Low = Tagestief, Close = Schlusskurs. Der Körper verbindet Open und Close; die Dochte reichen bis High und Low. Das Volumen zählt gehandelte Stücke, keinen Dollarumsatz.",
        "Die letzte Kerze muss dasselbe Handelsdatum besitzen wie die daneben angezeigten Kennzahlen."
      ],
      [
        "EMA10 und EMA20",
        "EMA = exponentiell gewichteter Mittelwert. Neuere Schlusskurse erhalten mehr Gewicht: α = 2 / (N + 1). Dabei werden die Gewichte über die vorhandene Historie normalisiert (adjusted EMA). EMA10 reagiert schneller als EMA20.",
        "Im Ticker-Hover ist EMA10 weiß, EMA20 orange. Die Nasdaq-Breite verwendet für ihre zweite EMA-Reihe EMA21; sie ist nicht identisch mit EMA20."
      ],
      [
        "SMA5, SMA50 und SMA200",
        "SMA = einfacher Durchschnitt der letzten N Schlusskurse: Summe(Close) / N. SMA50 beschreibt den mittleren, SMA200 den längeren Trend. Ohne N gültige Sitzungen bleibt die Linie offen.",
        "Kurs 105, SMA50 100: Der Kurs liegt 5 % über SMA50. Die SMA50 im Ticker-Hover ist rot."
      ],
      [
        "Chart-Zeiträume und YTD",
        "1M, 3M, 6M, YTD und 1Y ändern den angezeigten Ausschnitt. YTD zeigt den Zeitraum ab Jahresbeginn. Der Wechsel berechnet keine neuen Scores und ändert die Screener-Regeln nicht.",
        "Der Ticker-Hover zeigt einen mittleren Verlauf mit bis zu 126 Sitzungen. Bei Datenlücken wird kein erfundener Verlauf ergänzt."
      ]
    ]
  },
  {
    "id": "regime",
    "title": "4 · Momentum Regime",
    "intro": "Renditen der Markt-ETFs, Beteiligung der Nasdaq-Aktien und ETFs sowie Abstände zu gleitenden Durchschnitten.",
    "items": [
      [
        "Regime-Score: 40 % Breadth, 30 % Momentum, 30 % Narratives",
        "Der Gesamtwert liegt zwischen 0 und 100. Breadth misst bei allen 100 ETFs den Anteil über EMA10, EMA20 und SMA50 mit 40/35/25 Gewichtung. Momentum ist der Mittelwert der Anteile von acht Markt-ETFs mit positiver Rendite über 1W, 1M und 3M. Narratives misst den Anteil der 52 Themen-ETFs, die SPY über 1M, 3M und 6M schlagen, mit 40/30/30 Gewichtung. Der Gesamtwert ist 40 % Breadth + 30 % Momentum + 30 % Narratives.",
        "Beispiel: 50,9 × 0,4 + 37,5 × 0,3 + 46,4 × 0,3 = 45,5 Punkte, gerundet. Jeder ETF zählt innerhalb seiner Komponente gleich viel. Neue ETFs zählen in jedem Zeitraum, sobald genügend eigene Kurse vorliegen: LYTE bereits über 1M und 3M, über 6M erst nach 127 Sitzungen. Die Abdeckung wird je Zeitraum angezeigt; fehlende Kurse eines ausreichend alten ETFs blockieren den Score. VIX wird separat angezeigt."
      ],
      [
        "Score-Stufen: Strong Offensive bis Risk Off",
        "Ab 80 Punkten: STRONG OFFENSIVE. Ab 65: OFFENSIVE. Ab 45: SELECTIVE. Ab 30: DEFENSIVE. Unter 30: RISK OFF. Die Balken zeigen die drei Teilwerte vor ihrer Gewichtung.",
        "45,5 Punkte liegen in SELECTIVE. Eine angezeigte Veränderung zum Vortag vergleicht zwei berechenbare Scores; ohne passenden Vorwert wird keine Veränderung angezeigt."
      ],
      [
        "QQQ und SPY · 1W",
        "Kursrendite über fünf Handelssitzungen: 100 × (heutiger Schluss / Schluss vor fünf Sitzungen − 1). Beide ETFs werden über denselben Zeitraum verglichen.",
        "QQQ +2 % und SPY +1 %: QQQ hat in diesem Zeitraum einen Prozentpunkt mehr zugelegt."
      ],
      [
        "Nasdaq über SMA50 und SMA200",
        "Anteil der Nasdaq-100-Mitglieder, deren Schlusskurs über dem jeweiligen gleitenden Durchschnitt liegt. Jede Aktie zählt gleich viel.",
        "60 von 100 gültigen Titeln über SMA50 ergeben 60 %. SMA200 verwendet einen längeren Vergleichszeitraum."
      ],
      [
        "Veränderung 5T und 20T in PP",
        "Aktueller Beteiligungsanteil minus Anteil vor fünf beziehungsweise zwanzig Handelssitzungen. PP steht für Prozentpunkte.",
        "Ein Anstieg von 30 % auf 40 % sind +10 Prozentpunkte. Diese Zahl beschreibt eine Änderung der Beteiligung, keine Kursrendite."
      ],
      [
        "Alle ETFs über SMA50",
        "Alle 100 ETFs zählen gleich, einschließlich der Vergleichsprodukte. Die Veränderung über 5 und 20 Handelstage wird in Prozentpunkten angegeben.",
        "Liegen 60 von 100 ETFs über ihrem SMA50, beträgt die ETF-Marktbreite 60 %. Die Nasdaq-100-Aktien werden separat gemessen."
      ],
      [
        "RSP vs. SPY · 1M",
        "Kursrendite von RSP über 21 Sitzungen minus Kursrendite von SPY über denselben Zeitraum, in Prozentpunkten. RSP gewichtet die S&P-500-Titel gleich, SPY nach Marktkapitalisierung.",
        "RSP +3 % und SPY +1 % ergeben +2 PP. Damit lief der gleichgewichtete Korb besser als der kapitalgewichtete."
      ],
      [
        "QQQ-Kursstruktur und Markt-ETFs",
        "Schlusskurs, EMA10, EMA20, SMA50, SMA200 und ATR14 beschreiben die aktuelle Kurslage. Ein Abstand in Prozent wird als 100 × (Kurs / Durchschnitt − 1) berechnet.",
        "Kurs 102 und EMA20 100 ergeben +2 %. Negative Abstände liegen unter der Linie. Die Tabelle zeigt die gleichen Abstände auch für SPY, IWM und RSP."
      ],
      [
        "VIX, Fear & Greed und Put/Call",
        "VIX beschreibt die aus S&P-500-Optionen abgeleitete erwartete Schwankung. Fear & Greed ist ein Stimmungsmaß von 0 bis 100. Put/Call vergleicht das Handelsvolumen von Put- und Call-Optionen.",
        "Diese Werte sind separate Kontextanzeigen. Ein fehlender Wert wird als — angezeigt; VIX ist weder eine Verlustrendite noch eine Crash-Wahrscheinlichkeit."
      ],
      [
        "Globale Tabellen: 1T, 1W, 52W-Hoch und YTD",
        "1T vergleicht mit dem vorherigen Schluss, 1W mit fünf verfügbaren Sitzungen zuvor. 52W-Hoch ist der Abstand zum höchsten Schluss der letzten 52 Wochen. YTD vergleicht mit dem ersten verfügbaren Schluss des laufenden Jahres.",
        "Jede Zeile hat einen eigenen Kursstand. Ein noch laufender Kryptotag wird als vorläufig markiert. Futures sind Terminkontrakte auf den jeweiligen Markt."
      ]
    ]
  },
  {
    "id": "breadth",
    "title": "5 · Marktbreite: alle Indikatoren",
    "intro": "Diese Seite zeigt die Zusammensetzung hinter dem Index. Historische Nasdaq-Mitgliedschaften helfen, heutige Gewinner nicht rückwirkend in frühere Jahre einzusetzen.",
    "items": [
      [
        "Aktien über wichtigen Durchschnitten",
        "Für SMA5, EMA10, EMA21, SMA50 und SMA200 jeweils: 100 × Anzahl(Close > Durchschnitt) / Anzahl gültiger Titel. Jede Aktie zählt gleich viel. EMA-Linien starten nach einer Datenlücke neu; lange SMA-Linien brauchen die vollständige Historie.",
        "70 % über SMA50 heißt, dass 70 % des gültigen Nasdaq-Kreises darüber liegen, nicht dass der Nasdaq 70 % gestiegen ist."
      ],
      [
        "Advances, Declines und McClellan Oscillator",
        "Advances sind Aktien mit höherem Schluss als am Vortag; Declines solche mit niedrigerem Schluss. Unveränderte zählen in dieser Differenz nicht. Bereinigte Netto-Breite = 1000 × (Advances − Declines) / (Advances + Declines). McClellan = EMA19 dieser Reihe minus EMA39.",
        "Ein positiver Wert zeigt, dass die jüngere Beteiligung stärker ist als ihr langsamerer Vergleich. Das ist die ratio-adjusted Variante, nicht die rohe Anzahl steigender minus fallender Aktien."
      ],
      [
        "MCO z-Score und σ-Linien",
        "z = (aktueller MCO − gleitender Mittelwert) / gleitende Standardabweichung. Das Fenster umfasst 200 Sitzungen, mit mindestens 80 verfügbaren Messungen. Die Linien ±1σ und ±2σ sind Abstände zum eigenen historischen Mittel.",
        "z = −2 bedeutet ungefähr zwei historische Standardabweichungen unter dem Mittel. Daraus folgt keine feste Wahrscheinlichkeit einer Gegenbewegung."
      ],
      [
        "McClellan Summation Index und SMA10",
        "Der Summation Index summiert die McClellan-Oszillatorwerte im Zeitablauf. Das absolute Niveau hängt vom Startanker der Historie ab. Die Anzeige normalisiert auch diese Reihe als z-Score; die 10-SMA glättet die z-Reihe.",
        "Steigender Summation Index beschreibt eine anhaltende Verbesserung. Die SMA10 ist eine Signallinie, keine zusätzliche Aktie und kein eigenes Universum."
      ],
      [
        "High/Low Oscillator: 20T-Schlusshochs und -tiefs",
        "Ein neues Hoch bzw. Tief vergleicht den heutigen Schluss mit den Schlusskurs-Extrema des 20-Sitzungen-Fensters. High/Low = Anzahl neuer Hochs minus Anzahl neuer Tiefs. Die Beschriftung nennt außerdem beide Anzahlen und die gültigen Komponenten.",
        "12 Hochs und 30 Tiefs ergeben −18. Diese Anzeige verwendet weder 52-Wochen-Hochs noch Intraday-Extrema. Das H/L-Verhältnis im Überblick ist Hochs / Tiefs; bei null Tiefs ist die Division nicht definiert und erscheint als —."
      ],
      [
        "Alle ETFs über SMA50",
        "Beide Diagramme zeigen SMA5, EMA10, EMA21, SMA50 und SMA200. Pro Linie zählen nur Titel mit verfügbarem Durchschnitt.",
        "Die Quote umfasst auch internationale Märkte, Anleihen und Rohstoffe. Sie misst die Beteiligung im gesamten ETF-Angebot."
      ],
      [
        "1M / 3M / Alle und Abdeckung",
        "Die Schaltflächen ändern nur die sichtbaren historischen Sitzungen. Datum und Messreihen bleiben gemeinsam ausgerichtet. Alle zeigt die vollständige verfügbare Historie des jeweiligen Diagramms.",
        "Eine Lücke wird als Lücke gezeichnet. Wenn z. B. die SMA200 nur für 96 Mitglieder gültig ist, wird dieser Nenner gesondert genannt."
      ]
    ]
  },
  {
    "id": "rs",
    "title": "6 · Relative Stärke, ETF-Gruppen und Momentum Map",
    "intro": "Relative Stärke beschreibt einen Vergleich. Ein hoher Rang sagt nicht, dass der absolute Kurs steigen muss.",
    "items": [
      [
        "Alles / US Märkte / Sektoren / Narrative und Themen / Global / Weitere Märkte",
        "Alles fasst die konfigurierten Gruppen zusammen. US Märkte enthält Markt- und Stil-ETFs; Sektoren die 11 GICS-Sektoren; Narrative und Themen gezielte Branchen und Trends; Global internationale Aktienmärkte; Weitere Märkte etwa Anleihen und Rohstoffe.",
        "Eine Gruppe besitzt einen primären Referenz-ETF. Zusätzliche Vergleichs-ETFs wie SOXX oder CIBR erzeugen keine weitere Gruppenstimme. Bitcoin, Gold und Silber sind eigene Markt-Exposures, keine erfundenen Aktienkörbe."
      ],
      [
        "Kursrendite und vs. SPY",
        "Rendite N = 100 × (Close heute / Close vor N Sitzungen − 1). vs. SPY = ETF-Rendite minus SPY-Rendite desselben Fensters in PP.",
        "ETF −2 %, SPY −8 %: Der ETF hat +6 PP Outperformance, obwohl er absolut gefallen ist."
      ],
      [
        "RS-Rang und RS-Score 40 / 30 / 30",
        "Für 1M, 3M und 6M werden die Renditen innerhalb der vergleichbaren Gruppe in Perzentilränge umgerechnet. Gleiche Renditen erhalten denselben mittleren Rang. RS-Score = 40 % × RS1M + 30 % × RS3M + 30 % × RS6M.",
        "Beispiel RS1M 90, RS3M 80, RS6M 70 ergibt 81. Themen werden unter Themen gerankt, Sektoren unter Sektoren. Die Gewichtung bevorzugt den letzten Monat."
      ],
      [
        "Was bedeutet 90 von 100?",
        "Ein RS-Wert von 90 steht für eine hohe relative Position im verwendeten Vergleichskreis. Er ist keine 90-%-Gewinnwahrscheinlichkeit und kein zukünftiges Renditeziel. Midranks müssen nicht exakt 0 oder 100 erreichen.",
        "Ein ETF kann seinen hohen Rang halten, obwohl sein Momentum-Wert nahe null liegt. Stabil führend ist etwas anderes als fallend."
      ],
      [
        "RS-Momentum 5T, 20T und Rate pro Tag",
        "Verglichen wird die Rangposition heute mit der Rangposition vor 5 bzw. 20 Sitzungen, für einen an beiden Zeitpunkten gültigen gemeinsamen Vergleichskreis. Ranggewinn = alte Position minus heutige Position. Rate = Ranggewinn / Anzahl Sitzungen.",
        "Von Platz 20 auf Platz 10 in 5 Sitzungen ergibt +10 Plätze und +2 Plätze je Sitzung. Das ist eine Rangbewegung, keine Kursrendite und kein Prozentpunkt des RS-Scores."
      ],
      [
        "Momentum Map: Achsen und Quadranten",
        "X-Achse = 1M-Outperformance gegenüber SPY; Y-Achse = 3M-Outperformance gegenüber SPY, jeweils PP. Leading: beide ≥ 0. Weakening: 3M ≥ 0, 1M < 0. Improving: 3M < 0, 1M ≥ 0. Schwächelnd: beide < 0.",
        "Rechts oben bedeutet in beiden Fenstern besser als SPY. Rechts unten bedeutet zuletzt besser, über drei Monate noch schwächer. Die Null-Linien trennen diese Fälle."
      ],
      [
        "Bubble-Farbe, Größe und Filter",
        "Grün: positiver 5T-Ranggewinn; Rot: Rangverlust; neutral: unverändert oder nicht berechenbar. Die Punkte sind gleich groß: Eine Gruppe mit 59 Beständen bekommt keinen größeren RS-Einfluss als eine mit 6. Alle / Steigend / Fallend filtert die sichtbaren Punkte.",
        "Leader Stalk zeigt die Tagesrendite zum letzten Schlusskurs je Themenrang. Kreise stehen für Aktien mit verfügbarem Vortageskurs, Quadrate für Themen-ETFs. Rechts stehen die stärksten Themen, links die schwächsten. Die Höhe zeigt die Tagesrendite. Der Trend vergleicht den Rang mit dem vor fünf Sitzungen. Bei Momentum Bubbles öffnet ein Klick die zugehörige Gruppe. Bei Themen und Sektoren erscheinen dort auch die verfügbaren ETF-Positionen."
      ],
      [
        "Neue ETFs und fehlende Scores",
        "Für den vollständigen 6M-Vergleich und einen 5T-Rangwechsel werden genügend echte Schlusskurse benötigt. Ein neuer ETF kann schon einen 1M-Wert besitzen, während 6M und Gesamtscore noch fehlen. Für den vollständigen Score mit 5T-Rangwechsel sind mindestens 132 Sitzungen erforderlich.",
        "Das ist z. B. bei neu gestarteten Produkten möglich. Fehlende Monate werden nicht aus anderen ETFs ergänzt. Der jeweilige Datenstatus nennt die Abdeckung."
      ],
      [
        "Thema anklicken: enthaltene Titel",
        "Der Klick öffnet den Referenz-ETF, Vergleichsprodukte und die verfügbaren Bestände mit Gewichten, Bestandsdatum und Kursabdeckung. Bestände sind datierte Anbieterinformationen, keine vollständige Liste aller Firmen, die einem Begriff zugeordnet werden könnten.",
        "Ausländische Listings, Cash und Positionen ohne US-Kurse werden ausgewiesen und nicht in erfundene US-Ticker übersetzt. Ein alter Bestand kann mit neueren ETF-Kursen kombiniert sein; sein eigenes Datum bleibt sichtbar."
      ],
      [
        "RS der enthaltenen Aktien",
        "Die Aktien-RS im Bestandsdetail ist eine eigene Kennzahl: 20 % für 1M, 35 % für 3M, 30 % für 6M und 15 % für 12M. Bei fehlenden langen Fenstern werden verfügbare Gewichte normiert und die Einschränkung angezeigt.",
        "Diese Aktien-RS ist nicht der 40/30/30-ETF-Score und nicht zwingend derselbe Rang wie der zeitfensterbezogene Screener-Rang."
      ],
      [
        "Pfeile · 5T",
        "Der offene Kreis markiert die Position vor fünf Handelssitzungen. Die Pfeilspitze zeigt zur aktuellen Bubble. Die sechs größten Bewegungen sind direkt sichtbar; weitere Pfeile erscheinen beim Berühren oder Auswählen eines Punkts. Über „Pfeile · 5T“ lassen sich die Pfeile ein- und ausblenden.",
        "Start und Ende verwenden dieselben Achsen: 1M- und 3M-Outperformance gegenüber SPY. Die Farbe folgt der jeweiligen Bubble."
      ]
    ]
  },
  {
    "id": "screener",
    "title": "7 · Screener: jede Spalte und jeder Filter",
    "intro": "Vier feste Vorauswahlen für 1W, 1M, 3M und 6M sowie eine kombinierte, nach Ticker bereinigte Liste. Die Ergebnisse sind Schlusskurs-Screenings.",
    "items": [
      [
        "Martin Luk Screener: Leader und Potent",
        "Der separate Bereich berechnet Leader und Potent aus der Kurshistorie des letzten abgeschlossenen US-Handelstags. Suche, EMA-Nähefilter, Charts, Ticker-Kopie und CSV funktionieren wie beim YOLO-Screener. Die Filter werden unabhängig von den YOLO-Regeln angewendet.",
        "Leader wird nach Monatsperformance sortiert, Potent nach Tagesveränderung. Die genaue ursprüngliche Branchenauswahl für Potent ist nicht veröffentlicht; hier gelten alle Branchen. Fehlende Marktkapitalisierungen werden ausgeschlossen und ausgewiesen."
      ],
      [
        "Gemeinsame Pflichtfilter",
        "Close > SMA50 UND Close > SMA200. Durchschnittlicher Tagesumsatz 20T ≥ 10 Mio. USD. ADR20 > 4 %. 50-SMA (D) - ATR ext. < 5. Alle Bedingungen müssen erfüllt sein.",
        "Genau 4 % ADR reicht nicht; genau 10 Mio. USD Umsatz reicht. Fehlende Pflichtwerte schließen einen Titel aus."
      ],
      [
        "RS-Rang > 85 plus Outperformance gegenüber SPY",
        "Je Zeitraum werden alle Stammaktien und ADRs mit gültiger Rendite gerankt. Der Screener verlangt Rang > 85 und Rendite minus SPY > 0. Der Aktienrang verwendet die vorhandene Sortierkonvention mit Ticker als Gleichstandsauflösung.",
        "Ein hoher Rang allein genügt nicht, wenn die Aktie SPY im selben Fenster nicht schlägt. 85 ist ein Perzentilwert, kein Kursgewinn von 85 %."
      ],
      [
        "1W, 1M, 3M, 6M und Alle kombiniert",
        "Die Zeiträume entsprechen 5, 21, 63 und 126 Sitzungen. Alle kombiniert vereinigt die vier Trefferlisten und führt jeden Ticker einmal. Die Spalte Treffer nennt die erfüllten Fenster. Für Sortierung und SPY-Vergleich der Kombination dient der beste passende Zeitrahmen.",
        "Eine Aktie, die 1M und 3M erfüllt, erscheint einmal mit zwei Markierungen. Die Kombination verlangt nicht, dass alle vier Fenster erfüllt sind."
      ],
      [
        "Ticker / Unternehmen und Kurs USD",
        "Ticker ist das Börsenkürzel, Unternehmen der Referenzname; Kurs USD ist der letzte gültige Tagesschluss. Der Hover über einen Ticker zeigt echte tägliche Kerzen sowie EMA10 weiß, EMA20 orange und SMA50 rot.",
        "Der Hover dient der visuellen Prüfung. Der Chart zeigt den Kursverlauf bis zum Handelsdatum der Ergebnisliste."
      ],
      [
        "Ø Umsatz 20T / ADTV20",
        "Durchschnitt der letzten 20 gültigen Tageswerte: gehandelte Stückzahl × Tages-VWAP. VWAP ist der volumengewichtete mittlere Tagespreis. Ergebnis in USD pro Tag.",
        "10 Mio. USD Umsatz sind nicht 10 Mio. gehandelte Aktien. Fehlt in einem benötigten Tag der VWAP, wird der Filterwert nicht aus einem Schlusskurs geschätzt."
      ],
      [
        "ADR20: tägliche Schwankungsbreite",
        "ADR20 = Durchschnitt über 20 Sitzungen von 100 × (Tageshoch / Tagestief − 1). Das misst die durchschnittliche Intraday-Spanne relativ zum Tagestief.",
        "Tageshoch 104 und Tagestief 100 ergeben für diesen Tag 4 %. ADR ist nicht identisch mit ATR, Rendite oder maximalem Verlust."
      ],
      [
        "Abstand EMA10 und Abstand EMA20",
        "Abstand = 100 × (Close / EMA − 1). Positiv bedeutet über dem EMA, negativ darunter. Die beiden Spalten verwenden den jeweiligen 10er bzw. 20er EMA.",
        "Close 98, EMA20 100 ergibt −2 %. Die rote Zahl beschreibt die Lage unter der Linie."
      ],
      [
        "Kästchen für EMA-Nähe: ±4 %",
        "Optionaler Zusatzfilter auf die vorhandenen Treffer: EMA10, EMA20 oder einer von beiden. Nähe gilt einschließlich −4 % und +4 %. Ohne Häkchen ist der Filter aus.",
        "Das Häkchen verändert weder die ursprüngliche RS-Berechnung noch die Regeln des nächtlichen Screeners. Es verkleinert nur die angezeigte Ergebnisliste."
      ],
      [
        "50-SMA (D) - ATR ext.",
        "True Range = Maximum aus High−Low, |High−Vortagsschluss| und |Low−Vortagsschluss|. ATR14 ist hier der einfache Mittelwert der letzten 14 True Ranges. ATR% = 100 × ATR14 / Close, auf 3 Stellen gerundet. Angezeigte Extension = [100 × (Close−SMA50) / SMA50] / ATR%, auf 2 Stellen gerundet.",
        "Beispiel Close 110, SMA50 100 und ATR14 2: Abstand zur SMA = 10 %, ATR% = 1,818 %, Extension ≈ 5,50. Die bestehende Formel normiert Prozentabstände; sie ist nicht exakt (Close−SMA50) / ATR14 und verwendet keine Wilder-Glättung."
      ],
      [
        "RVOL50, falls im Detail angezeigt",
        "Heutiges Stückvolumen / durchschnittliches Stückvolumen der vorherigen 50 Sitzungen; der heutige Tag gehört nicht zum Vergleichsdurchschnitt.",
        "RVOL 2 entspricht dem Doppelten des Vergleichsvolumens. RVOL ist aktuell kein zusätzlicher Pflichtfilter der vier festen Screenings."
      ],
      [
        "Suche, Sortierung, Treffer und CSV",
        "Suche und Filter wirken auf die berechneten Listen. Tabellenköpfe sortieren die Darstellung; Treffer zählt die momentan sichtbaren Aktien. Der CSV-Export übernimmt die aktuelle Auswahl und Sortierung.",
        "Eine geänderte Ansicht löst keinen neuen Datenabruf und kein neues historisches Screening aus."
      ]
    ]
  },
  {
    "id": "calculator",
    "title": "8 · Traderechner, Reviews und Track Records",
    "intro": "Der Rechner übersetzt deinen Plan in Stückzahlen. Er kennt weder deine Kontodeckung noch zukünftige Ausführungskurse.",
    "items": [
      [
        "Kontogröße EUR und Risiko %",
        "Risikobudget in EUR = Kontogröße × Risiko% / 100. Beispiel: 100.000 EUR und 0,5 % ergeben 500 EUR Budget. Die Richtung kann Long oder Short sein.",
        "Das Budget ist eine Rechengröße. Gaps und Slippage können den tatsächlichen Verlust über einen geplanten Stop hinaus erhöhen."
      ],
      [
        "Einstieg, anfänglicher Stop und Währung",
        "Risiko pro Aktie = |Einstieg−Stop| in Kurswährung. Long: Stop unter Einstieg; Short: Stop darüber. Bei USD-Notierung bedeutet der Wechselkurs USD je 1 EUR. EUR-Kurse benötigen keinen Umrechnungsfaktor.",
        "Einstieg 150 USD, Stop 142,50 USD: 7,50 USD Basisrisiko je Aktie. Bei EUR/USD 1,10 entsprechen 500 EUR Budget 550 USD."
      ],
      [
        "Stückzahl, Positionswert und Kontoanteil",
        "Stückzahl = abrunden(Budget EUR × Währungsfaktor / Basisrisiko je Aktie). Positionswert = Stückzahl × Einstieg in Kurswährung. Kontoanteil = umgerechneter Positionswert / Kontogröße.",
        "Mit 550 USD Budget und 7,50 USD Basisrisiko ergeben sich 73 Aktien. Die Risikoformel prüft keine verfügbare Liquidität und setzt keinen maximalen Kontoanteil durch."
      ],
      [
        "Ein Stop oder zwei Stops",
        "Ein Stop: alle Stücke am anfänglichen Stop. Zwei Stops: die abgerundete Hälfte am halben Stop-Abstand; der Rest am vollen Stop-Abstand. Das angezeigte Risiko am Stop-System summiert die Verluste dieser Teilpositionen.",
        "Die Stückzahl wird weiterhin mit dem vollen Basisrisiko berechnet. Bei zwei Stops fällt deshalb das geplante Gesamtrisiko niedriger aus als das ursprüngliche Budget."
      ],
      [
        "1R, 2R, 3R, 5R und 10R",
        "R ist der volle Abstand zwischen Einstieg und anfänglichem Stop. Long-Ziel = Einstieg + R-Multiplikator × Basisrisiko; Short-Ziel entsprechend minus. Der angezeigte Gewinn unterstellt, dass sämtliche Stücke das Ziel erreichen.",
        "1R ist beim Zwei-Stop-System nicht automatisch gleich dem dort angezeigten gesamten Stop-System-Risiko. Ein Short-Ziel unter oder bei null ist nicht erreichbar. Es wird kein Trailing-Stop simuliert."
      ],
      [
        "Reviews & Training, Track Records und Wichtige Posts",
        "Reviews & Training führt zu Lern- und Auswertungshilfen. Track Records öffnet die getrennten Aufzeichnungen für Stocks, Cryptos und TradFi. Wichtige Posts verlinkt deine Tradingregeln und Indikatorbeiträge.",
        "Diese externen Dokumente sind eigenständige Quellen. Die Verlinkung berechnet keine Rendite und macht aus einem Screening keinen dokumentierten Echtgeld-Trade."
      ]
    ]
  }
];

export function normalize(value){return value.normalize('NFD').replace(/[\u0300-\u036f]/g,'').toLowerCase().replace(/ß/g,'ss');}
export function matches(item,query,section){
  const text=normalize([section.title,...item].join(' ')),needle=normalize(query.trim());
  // Acronyms such as ATR must not match incidental fragments such as Matrix.
  if(needle.length>=2&&needle.length<=3&&/^[a-z]+$/.test(needle))return text.split(/[^a-z0-9]+/).some(word=>word===needle||word.startsWith(needle)&&/^\d/.test(word.slice(needle.length)));
  return text.includes(needle);
}
const escape=value=>String(value).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
export function renderSections(query=''){
  return sections.map(section=>{
    const items=section.items.map((item,index)=>({item,index})).filter(({item})=>matches(item,query,section));
    if(!items.length)return '';
    return `<section class="faq-section" id="${section.id}"><h2>${escape(section.title)}</h2><p class="faq-intro">${escape(section.intro)}</p>${items.map(({item,index})=>`<details id="${section.id}-${index}" ${query?'open':''}><summary>${escape(item[0])}</summary><div class="faq-answer"><p>${escape(item[1])}</p><p class="faq-example">${escape(item[2])}</p></div></details>`).join('')}</section>`;
  }).join('');
}
if(typeof document!=='undefined'){
  const content=document.getElementById('faqContent'),search=document.getElementById('faqSearch'),status=document.getElementById('faqCount');
  const render=()=>{
    content.innerHTML=renderSections(search.value);
    const count=content.querySelectorAll('details').length;
    status.textContent=`${count} von ${sections.reduce((n,s)=>n+s.items.length,0)} Erklärungen`;
    document.getElementById('faqEmpty').hidden=count>0;
    document.querySelectorAll('.faq-toc a').forEach(a=>{a.hidden=!document.getElementById(a.hash.slice(1));});
  };
  document.getElementById('faqToc').innerHTML=sections.map(s=>`<a href="#${s.id}">${escape(s.title)}</a>`).join('');
  search.addEventListener('input',render);
  document.getElementById('faqExpand').addEventListener('click',()=>content.querySelectorAll('details').forEach(d=>d.open=true));
  document.getElementById('faqCollapse').addEventListener('click',()=>content.querySelectorAll('details').forEach(d=>d.open=false));
  render();
  Promise.all(['market_overview','etf_narratives','fixed_screeners'].map(name=>fetch(`data/${name}.json`,{cache:'no-store'}).then(r=>{if(!r.ok)throw Error('Datenabruf');return r.json();}))).then(([overview,etfs,screen])=>{
    const day=overview.meta.as_of_date,version=overview.meta.eod_version;
    if([etfs,screen].some(d=>d.meta.as_of_date!==day||d.meta.eod_version!==version))throw Error('Abweichender Datenstand');
    const d=overview.diagnostics,fmt=(v,places=1)=>Number.isFinite(v)?v.toLocaleString('de-DE',{maximumFractionDigits:places}):'—';
    document.getElementById('faqDataDate').textContent=`Daten: ${day}`;
    document.getElementById('faqLive').innerHTML=[['Regime-Score',`${fmt(overview.regime?.score)} / 100`],['QQQ-Schluss',`${fmt(d?.qqq.close,2)} USD`],['Nasdaq über SMA50',`${fmt(d?.nasdaq_participation.sma50_pct)} %`],['Veränderung 5T',`${fmt(d?.nasdaq_participation.delta_5_pp)} PP`],['Themen mit Score',`${etfs.scoring_coverage?.ready_themes??'—'} / ${etfs.scoring_coverage?.total_themes??'—'}`],['Screener kombiniert',`${screen.union.count} Titel`]].map(([label,value])=>`<div><dt>${escape(label)}</dt><dd>${escape(value??'—')}</dd></div>`).join('');
  }).catch(()=>{document.getElementById('faqDataDate').textContent='Aktuelle Beispiele nicht verfügbar. Die Methodik-Erklärungen bleiben nutzbar.';});
}
