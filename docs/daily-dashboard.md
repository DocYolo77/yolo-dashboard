# Tägliche Datenaktualisierung und Release-Abnahme

Für die feste öffentliche GitHub-Adresse gilt der
[vorbereitete GitHub-Pages-Betrieb](github-pages-operation.md). Die derzeitige
ChatGPT-Sites-Vorschau ist ein separater Snapshot und wird durch diesen
GitHub-Workflow nicht aktualisiert.

Stand: 09.12.2026. Das bestehende Repository kann V1.0 durch V2.0 ersetzen;
GitHub Actions führt die vorbereitete V2-Pipeline auf `ubuntu-latest` aus.
Der private Arbeitsbestand wird vor jedem Lauf aus einem unveröffentlichten
Release-Entwurf geladen und danach mit einer Rückfallversion gesichert. Ein
eigener Cloud-Server und ein eingeschalteter lokaler PC sind dafür nicht nötig.
Der Review-Branch und Draft-PR #7 sind online, der Startbestand ist privat
hochgeladen. Produktiver Zeitplan und Veröffentlichung bleiben ausgeschaltet.
Es wurden keine kostenpflichtigen Ressourcen angelegt. Die vorhandene
GitHub-Anmeldung wurde nach ausdrücklicher Freigabe verwendet.

Das Repository-Secret `MASSIVE_API_KEY` ist laut Projektinhaber bereits vorhanden.
Der vorbereitete V2-Workflow referenziert genau dieses Secret; es muss nicht neu
angelegt oder erneut übermittelt werden. Der Secret-Wert wurde nicht ausgelesen.

## Bestehendes V1.0-Repository weiterverwenden

Ein neues Repository oder ein dauerhaft laufender eigener Server ist nicht
zwingend nötig. Der V1.0-Job in `refresh_data.yml` war auf `ubuntu-latest`
ausgelegt, mit Wiederherstellung und Sicherung eines alten Preis-Caches. Er ist
auf dem Entwicklungsbranch deaktiviert, damit er keine alten Klassifikationen
oder Datenexporte mehr erzeugt.

Der neue GitHub-gehostete Ablauf ist implementiert:

1. Einen vollständigen, privaten V2-Datenbestand vor dem Job laden, einschließlich
   SQLite, Kalibrierungshistorie, Beständen, Stammdaten und gültigen Zeigern.
2. Den neuen vollständigen Tages-Builder starten und das Ergebnis prüfen.
3. Den aktualisierten Datenbestand dauerhaft sichern; erst danach den letzten
   gültigen Stand auf die neue Revision umstellen.
4. Ausschließlich das geprüfte öffentliche Paket an das Website-Hosting übergeben.

`scripts/eod_checkpoint.py` erstellt und prüft das portable Archiv.
`scripts/github_eod_state.py` lädt und sichert es mit dem automatisch vom Job
bereitgestellten `GITHUB_TOKEN`. Es wird kein zusätzlicher persönlicher Token
benötigt. `scripts/prepare_dashboard_site.py` übernimmt ausschließlich die acht
freigegebenen JSON-Exporte und die tatsächlich referenzierten Hover-Charts in
ein statisches Website-Paket. Private Historie, Quelldaten, Python-Skripte und
Git-Metadaten kommen nicht in dieses Paket.

Als Speicher dient ausschließlich der Entwurf mit dem reservierten Tag
`yolo-private-eod-state`. Der Zugriff wird abgebrochen, wenn dieser Entwurf
veröffentlicht wurde. Entwürfe sind für Personen mit Schreibzugriff sichtbar,
auch wenn das Repository selbst öffentlich ist. Dies ist eine Zugriffssperre,
keine Verschlüsselung: Den Speicher-Entwurf niemals veröffentlichen. Die lokale
Originalhistorie bleibt als getrennte Sicherung erhalten. Ein Actions-Cache
wird für die Rohdaten nicht verwendet.

Quellen: [GitHub: Runner auswählen](https://docs.github.com/en/actions/how-tos/write-workflows/choose-where-workflows-run/choose-the-runner-for-a-job),
[GitHub: Cache-Lebensdauer](https://docs.github.com/en/actions/reference/workflows-and-actions/dependency-caching).
[GitHub: Sichtbarkeit von Release-Entwürfen](https://docs.github.com/en/rest/releases/releases#list-releases).

## Ablauf

```text
GitHub Actions (Zeitplan)
  → normaler GitHub-Linux-Runner
  → privaten Datenstand aus unveröffentlichtem Speicher-Entwurf wiederherstellen
  → fehlende US-Handelstage und Korrekturfenster von Massive laden
  → Nasdaq-Marktbreite, ETF-Stärke, Regime, QQQ Health und Screener berechnen
  → globale Markttabellen und VIX aktualisieren
  → gemeinsames Datenpaket einschließlich Hover-Charts prüfen
  → daily-latest.json atomar auf das geprüfte Paket umstellen
  → Arbeitsbestand samt gültigem Tagespaket privat sichern, Rückfallversion behalten
  → statisches Website-Paket für Review erzeugen
  → nach separater Freigabe: vollständiges Paket an GitHub Pages übergeben
```

Die letzte Zeile ist vorbereitet, bleibt aber standardmäßig gesperrt.
`YOLO_V2_EOD_ENABLED=true` aktiviert den täglichen Datenjob.
`YOLO_V2_PUBLISH_ENABLED=true` erlaubt separat die Pages-Veröffentlichung vom
Standardbranch; manuelle Läufe benötigen zusätzlich `publish=true`.
Review-Branches können die Historie testen, verändern aber den produktiven
Speicher nicht und dürfen nicht veröffentlichen. Der Workflow schreibt keine
Daten-Commits nach `main`. Die mehrjährige private Historie und der API-Key
gehören nicht in die Website.

## Zeitplan und Wiederholung

Die Workflow-Datei ist `.github/workflows/nightly_fixed_screeners.yml`, der
angezeigte Name lautet **Daily Dashboard EOD**.

| Lauf | Zeit in New York | Zweck |
| --- | --- | --- |
| Hauptlauf | Montag–Freitag, 20:43 | Vollständigen EOD-Lauf nach dem konfigurierten 20:30-Bereitschaftsfenster starten |
| Zweiter Versuch | Dienstag–Samstag, 00:43 | Einen fehlgeschlagenen Lauf erneut versuchen |

Die IANA-Zeitzone `America/New_York` behandelt die US-Zeitumstellung. Im größten
Teil des Jahres entspricht der Hauptlauf 02:43 Uhr am deutschen Folgetag;
während unterschiedlicher Umstellungstermine kann die deutsche Uhrzeit abweichen.
GitHub-Zeitpläne sind kein minutengenauer Zeitdienst und können verzögert werden.
Der XNYS-Handelskalender bestimmt den letzten bereiten Handelstag, einschließlich
Feiertagen und verkürzten Sitzungen. Ein bereits geprüftes Paket derselben
Revision wird nach einer erneuten Prüfung wiederverwendet; dann entstehen keine
neuen Datenabrufe. Ein fehlgeschlagener globaler Abruf kann erneut versucht
werden, ohne bereits erfolgreich eingelesene Massive-Daten nochmals zu laden.

GitHub führt geplante Workflows vom Standardbranch aus. `workflow_dispatch`
braucht ebenfalls eine Workflow-Definition auf dem Standardbranch, kann dann
einen ausgewählten Branch testen. Solange die Änderung nur auf dem
Entwicklungsbranch liegt, ist damit kein neuer produktiver Zeitplan aktiviert.
Ein Merge und eine Veröffentlichung bedürfen der späteren Release-Freigabe.

Quelle: [GitHub: Workflow-Syntax und Zeitpläne](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax).
Eine Netlify Scheduled Function hat ein Ausführungslimit von 30 Sekunden und
passt deshalb nicht zum vollständigen Datenlauf:
[Netlify: Scheduled Functions](https://docs.netlify.com/build/functions/scheduled-functions/).

## Einmalige Einrichtung auf GitHub

Die kurze Klickanleitung einschließlich des vorbereiteten Startarchivs steht in
[github-actions-setup.md](github-actions-setup.md).

1. Review-Branch und Startbestand sind auf GitHub vorhanden, ein vollständiger
   Online-Lauf ist grün; Details und Zahlen siehe Klickanleitung.
   Vor einer später freigegebenen Übernahme auf `main` die alte branchbasierte
   Pages-Veröffentlichung auf die Actions-Quelle umstellen. Den V2-Publish-Schalter
   dabei ausgeschaltet lassen. Sonst könnte der Merge selbst V2 veröffentlichen.
   Weder diese Hosting-Umstellung noch ein Merge wurde durchgeführt.
2. Unter Releases einen **Entwurf** mit dem Tag `yolo-private-eod-state`
   anlegen. Das vorbereitete Archiv und seine gleichnamige JSON-Prüfdatei
   anhängen, danach **Save draft**. Niemals **Publish release** auswählen.
3. Das vorhandene Secret `MASSIVE_API_KEY` weiterverwenden. Der Job bekommt
   zusätzlich seinen kurzlebigen `GITHUB_TOKEN` automatisch; kein weiterer
   persönlicher Zugangsschlüssel und keine Variable `YOLO_EOD_STORE` sind nötig.
4. Einen manuellen Lauf ohne Veröffentlichung prüfen. Das öffentliche
   Review-Paket liegt danach bei den Actions-Artefakten. Fallback nach einem
   abgebrochenen bzw. fehlerhaften Lauf und Wiederherstellung vom GitHub-Speicher
   müssen auch online geprüft werden; die lokalen Tests ersetzen das nicht.
5. Erst danach `YOLO_V2_EOD_ENABLED=true` setzen. Den Veröffentlichungs-Schalter
   ausgeschaltet lassen, während die fünf echten Handelssitzungen abgenommen werden.
6. Nach Release-Freigabe bei bereits umgestellter Actions-Quelle
   `YOLO_V2_PUBLISH_ENABLED=true` setzen. Ein manueller Lauf veröffentlicht nur mit
   zusätzlich ausgewähltem `publish`.

Der Job installiert Python 3.11 und `requirements-daily.txt`. Ein manueller
Aufruf vom Repository-Verzeichnis des Workers ist:

```bash
python -m scripts.run_daily_dashboard --store /tmp/private-eod
```

Der Key muss dafür bereits sicher in der Prozessumgebung verfügbar sein.
`--force` erstellt ein neues Tagespaket trotz vorhandener Freigabe und lädt den
globalen Kontext neu. Es erzwingt keinen erneuten Massive-Import derselben Sitzung.

## Freigabeprüfung und Fehlerverhalten

Jedes Paket hat sieben US-EOD-Exporte derselben Revision und desselben Handelstags:
`market_overview`, `market_diagnostics`, `etf_monitor`, `etf_narratives`,
`fixed_screeners`, `nasdaq_breadth`, `martin_screeners`. Der letzte Export
enthält ausschließlich Leader und Potent. Zusätzlich enthält es `snapshot.json` und
die tatsächlich benötigten Screener-Hover-Charts.

Die Prüfung verlangt übereinstimmende QQQ-Schlusskurse in Chart, Benchmark,
Health und Diagnose; passende Nasdaq-Abdeckung; vollständige aktuelle ETF-Kurse;
korrekte, eindeutige Screener-Trefferlisten sowie passende Kurse und gleitende
Durchschnitte in den Hover-Charts. VIX muss zum US-Handelstag vorliegen.
Sein Schlusswert kommt bevorzugt aus der offiziellen Cboe-Tageshistorie;
der Yahoo-Ersatz wird ebenfalls auf diesen US-Tag begrenzt. Kontext und VIX
werden vor den längeren Aktienabrufen geprüft. Internationale Kurse behalten
ihre eigenen Zeitstempel.
Quelle: [Cboe: tägliche VIX-Schlusswerte](https://www.cboe.com/tradable-products/vix/vix-historical-data/).
Nach einem später freigegebenen Pages-Deployment prüft
`verify_published_dashboard.py` die feste öffentliche Adresse anonym auf
denselben Handelstag, dieselbe Datenrevision und den QQQ-Abgleich. Ein alter
Website-Stand wird nicht als erfolgreicher neuer Datenlauf bestätigt.
Globale Märkte und Krypto behalten ihre eigenen Marktzeitstempel. Ein komplett
fehlender globaler Kontext blockiert die Freigabe. Einzelne fehlende globale
Produkte werden als Warnung festgehalten und bleiben als nicht verfügbar markiert.

Erst nach erfolgreicher Prüfung wird der Zeiger `daily-latest.json` atomar
umgestellt. Ein Fehler erhält den Zeiger auf das letzte geprüfte Tagespaket.
`latest.json` des privaten Rohdaten-Stores kann bereits weiter sein: Das ist
beabsichtigt, damit der nächste Versuch nicht erneut den erfolgreichen Import
bezahlen muss. Die Website darf später nur `daily-latest.json` folgen.

Das Paket liegt unter `daily-releases/<Handelstag>-<ID>/`. `receipt.json`
enthält Handelstag, Revision, Start-/Endzeit, Trefferzahlen, Warnungen und
SHA-256-Prüfsummen der JSON-Dateien. Der Job schreibt einen kompakten Status in
die Actions-Zusammenfassung. Eine Prüfung der Wiederverwendung erkennt auch
nachträgliche Veränderungen eines bereits freigegebenen Pakets.

Der portable Arbeitsbestand enthält SQLite, aktuelle und vorherige Snapshots
und Tagespakete, Kalibrierungspreise und historische Mitgliederlisten,
ETF-Bestände, Screener-Kohorten und den Stammdaten-Cache. Alte Test-Captures,
Zwischenstände und Berichte bleiben lokal. SQLite wird über die Backup-API
unter den beiden bestehenden Job-Sperren kopiert. Restore prüft Archiv- und
Dateiprüfsummen, Datenbank, Zeiger und Exporte, bevor das Zielverzeichnis sichtbar
wird. Symlinks und Pfade außerhalb des Bestands sind verboten.

Der GitHub-Speicher behält den aktuellen sowie den zuletzt erfolgreich
wiederhergestellten Stand. Ein neues Archiv wird zuerst vollständig hochgeladen
und geprüft; erst die zuletzt hochgeladene Prüfdatei macht es gültig. Ein
abgebrochener Upload verdrängt keinen alten Stand. Beschädigte Generationen
werden beim Laden übersprungen. Der Job kann einen bereits vollständigen
Rohdatenimport auch nach einem späteren Exportfehler sichern. Bei Verlust aller
Stände bricht er ab; er startet keinen unbeaufsichtigten Erstimport.

Einzelne Release-Dateien müssen kleiner als 2 GiB sein; das Packen prüft dieses
Limit. Der jetzt vorbereitete komprimierte Bestand ist etwa 367 MB groß.
GitHub-API-Zugriff, Upload/Download-Laufzeiten und tatsächliche Actions-Nutzung
sind noch online zu messen. Die Job-Grenze von 45 Minuten ist keine gemessene
Laufzeitprognose. Lokale Rohhistorie und Seed-Datei weiterhin getrennt aufbewahren.
Quelle: [GitHub: Release-Dateien](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases).

## Release-Abnahme

Das Dashboard ist aktuell ein lokaler Release-Kandidat. Für die Community-Freigabe
müssen folgende Punkte nachweislich erledigt sein:

- Startbestand als unveröffentlichten Entwurf übertragen, gehosteten Datenjob
  einschließlich Sicherung und Restore online geprüft, Secret und Zeitplan aktiv.
- Fünf aufeinanderfolgende echte Handelssitzungen durch den täglichen Job
  verarbeitet. Für jede Sitzung ein Protokoll und geprüfte Charts, Scores,
  Abdeckung und Datenstände; nachträglich eingelesene Testdaten zählen nicht als
  fünf erfolgreiche Betriebstage.
- Wiederholung nach einem Fehler erprobt; eine fehlgeschlagene Prüfung darf die
  sichtbaren Daten nicht teilweise ersetzen. Ein ausgefallener Worker muss
  auffallen; ein geplanter Watchdog bzw. Betriebsalarm fehlt derzeit noch.
- Website-Übergabe gesondert implementiert und geprüft: nur das vollständige
  freigegebene Paket übertragen, Datenstand sichtbar, Rückkehr zur vorherigen
  Version möglich. Frontend und Datenschema müssen zusammenpassen.
- Aktueller bereiter US-Handelstag vorhanden; letzte Prüfung von Navigation,
  Desktop, Mobilansicht, Hover-Charts und Ladefehlern bestanden.
- Leere Kontextkarten und Marktzeilen werden automatisch ausgeblendet; aktuelle
  Messwerte einschließlich echter Nullwerte bleiben sichtbar. CSI 300, Fear &
  Greed und Put/Call erscheinen erst wieder, wenn verwertbare Zahlen vorliegen.
- Nutzungs- und Weitergaberechte der Datenquellen für die Community-Veröffentlichung
  bestätigt. API-Zugriff allein belegt diese Rechte nicht.

Massive erläutert ausdrücklich, dass persönliche Abonnements die Anzeige von
Kursen und Charts für andere Nutzer nicht abdecken. Für die geplante
Community-Seite ist der passende Business-/Weitergabevertrag zu bestätigen;
der vorhandene Tarif wurde nicht über eine gespeicherte Anmeldung geprüft.
Quelle: [Massive: Weitergabe von Marktdaten](https://massive.com/knowledge-base/article/how-can-i-redistribute-massives-market-data).

Am 08.12.2026 liegt lokal der geprüfte US-Stand vom **07.12.2026** vor.
Leader und Potent laufen ausschließlich auf Schlusskursdaten. Der aktuelle
Export verwendet `martin-massive-v2` und `etf-market-regime-v5`; alte Pakete
werden wegen der Methodenprüfung nicht für neue Tagesläufe wiederverwendet.
Die Offline-Prüfung lässt sich ohne API-Aufruf ausführen:

```bash
python -m scripts.run_daily_dashboard --validate-only data --expected-session 2026-12-07
```

Erwarteter aktueller Befund: QQQ 644,16 USD, 100/100 ETF-Kurse, 233 eindeutige
YOLO-Treffer, 386 Leader und 163 Potent. CSI 300 (`000300.SS`) fehlt im globalen Kontext und wird
explizit als nicht verfügbar geführt. LYTE hat noch nicht genügend Historie für
den vollständigen Themen-RS-Score. Diese Einschränkungen werden nicht mit
ersatzweise alten Kursen oder erfundenen Scores verdeckt.
