# Tägliche Datenaktualisierung und Release-Abnahme

Stand: 09.12.2026. Das bestehende Repository kann V1.0 durch V2.0 ersetzen;
GitHub Actions kann die täglichen Berechnungen weiterhin ausführen. Die bisher
vorbereitete Variante nutzt einen separaten Runner mit privatem Datenträger.
Alternativ ist ein normaler GitHub-gehosteter Runner mit separat angebundenem
privatem Speicher möglich. Beide Wege benötigen keinen eingeschalteten lokalen
PC. Es wurden weder kostenpflichtige Ressourcen angelegt noch gespeicherte
GitHub-Anmeldedaten verwendet.

Das Repository-Secret `MASSIVE_API_KEY` ist laut Projektinhaber bereits vorhanden.
Der vorbereitete V2-Workflow referenziert genau dieses Secret; es muss nicht neu
angelegt oder erneut übermittelt werden. Der Secret-Wert wurde nicht ausgelesen.

## Bestehendes V1.0-Repository weiterverwenden

Ein neues Repository oder ein dauerhaft laufender eigener Server ist nicht
zwingend nötig. Der V1.0-Job in `refresh_data.yml` war auf `ubuntu-latest`
ausgelegt, mit Wiederherstellung und Sicherung eines alten Preis-Caches. Er ist
auf dem Entwicklungsbranch deaktiviert, damit er keine alten Klassifikationen
oder Datenexporte mehr erzeugt.

Für den neuen GitHub-gehosteten Ablauf braucht es folgende Umstellung:

1. Einen vollständigen, privaten V2-Datenbestand vor dem Job laden, einschließlich
   SQLite, Kalibrierungshistorie, Beständen, Stammdaten und gültigen Zeigern.
2. Den neuen vollständigen Tages-Builder starten und das Ergebnis prüfen.
3. Den aktualisierten Datenbestand dauerhaft sichern; erst danach den letzten
   gültigen Stand auf die neue Revision umstellen.
4. Ausschließlich das geprüfte öffentliche Paket an das Website-Hosting übergeben.

GitHub-gehostete Jobs starten auf einer frischen Maschine. Deshalb genügt es
nicht, nur `runs-on` zu ändern. Die bisherige V2-Workflow-Datei erwartet noch
einen vorhandenen Store auf einem Self-hosted Runner; Laden/Sichern des externen
Stores und die Website-Übergabe sind noch nicht angebunden. Ein Actions-Cache
kann beschleunigen, ersetzt aber keine dauerhafte Datenhaltung: Cache-Einträge
können auslaufen oder verdrängt werden. Speicherziel, Zugangsdaten, Seed-Upload
und Rückfallversion müssen für den gehosteten Betrieb noch eingerichtet werden.

Quellen: [GitHub: Runner auswählen](https://docs.github.com/en/actions/how-tos/write-workflows/choose-where-workflows-run/choose-the-runner-for-a-job),
[GitHub: Cache-Lebensdauer](https://docs.github.com/en/actions/reference/workflows-and-actions/dependency-caching).

## Ablauf

```text
GitHub Actions (Zeitplan)
  → separater Linux-Worker mit dauerhaftem privatem EOD-Store
  → fehlende US-Handelstage und Korrekturfenster von Massive laden
  → Nasdaq-Marktbreite, ETF-Stärke, Regime, QQQ Health und Screener berechnen
  → globale Markttabellen und VIX aktualisieren
  → gemeinsames Datenpaket einschließlich Hover-Charts prüfen
  → daily-latest.json atomar auf das geprüfte Paket umstellen
  → anschließend: gesonderte Übergabe an das Website-Hosting
```

Die letzte Zeile ist noch nicht angeschlossen. Der aktuelle Workflow bereitet
private, geprüfte Datenpakete vor. Er veröffentlicht keine Website und schreibt
keine Daten ins Repository. Netlify oder GitHub Pages können später die fertige
statische Seite mit den kompakten JSON-Dateien bereitstellen. Die mehrjährige
private Kurshistorie und der Massive-Key gehören nicht in die Website.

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

## Einmalige Einrichtung des Cloud-Workers

1. Einen separaten Linux-Worker mit dauerhaftem privatem Datenträger bereitstellen.
   Anbieter, Tarif und Kosten sind noch festzulegen. Speicherbedarf anhand des
   vorhandenen Stores, Sicherungen und zusätzlicher Tagespakete bemessen; die
   Zeitbegrenzung des Jobs von 45 Minuten ist keine gemessene Laufzeitprognose.
2. Einen eigenen Betriebssystembenutzer ohne Administratorrechte für den
   GitHub-Actions-Dienst verwenden. Den Worker ausschließlich für den Datenjob
   einsetzen; keine fremden Pull-Request-Jobs darauf ausführen lassen.
3. Den vorhandenen Store bei gestoppten Schreibern vollständig und verschlüsselt
   auf den privaten Datenträger übertragen. Dazu gehören die SQLite-Historie,
   `latest.json`, referenzierte Snapshots, Nasdaq-Historie und Mitgliedslisten,
   ETF-Bestände, den Stammdaten-Cache `martin-reference.json` für die beiden
   Martin-Luk-Screener sowie weitere vorhandene Quelldateien. Nicht nur die öffentlichen
   JSON-Dateien kopieren. Der Worker macht absichtlich keinen neuen Erstimport.
   Dateiprüfsummen des übertragenen Stores vergleichen und eine getrennte
   Sicherung behalten. Sicherung und Restore müssen vor dem Release erprobt sein.
4. Den Worker in den GitHub-Repository-Einstellungen als Self-hosted Runner
   registrieren, Labels `self-hosted`, `linux`, `yolo-eod`. Registrierungscode nur
   für die einmalige Registrierung verwenden. Dienststart und Wiederanlauf nach
   einem Neustart prüfen. Details:
   [GitHub: Self-hosted Runner hinzufügen](https://docs.github.com/en/actions/how-tos/manage-runners/self-hosted-runners/add-runners).
5. Repository-Variable `YOLO_EOD_STORE` auf den absoluten Store-Pfad setzen,
   beispielsweise `/srv/yolo/private-eod`. Er muss außerhalb des Git-Checkouts
   liegen. Zugriff auf den Datenträger nur für den Dienstbenutzer gewähren.
6. Das bereits vorhandene Repository-Secret `MASSIVE_API_KEY` weiterverwenden.
   Den Zugriff mit einem vollständigen V2-Lauf prüfen. Den Wert weder in eine
   Workflow-Datei noch in Chat, öffentliche Artefakte oder Konsolenausgaben kopieren.
7. Mit der freigegebenen Workflow-Definition zuerst einen manuellen Lauf des
   Review-Branches prüfen. Anschließend den Zeitplan und Actions-Fehlerbenachrichtigungen
   im GitHub-Konto prüfen. Dieses Dokument richtet den Worker nicht selbst ein.

Der Job installiert Python 3.11 und `requirements-daily.txt`. Ein manueller
Aufruf vom Repository-Verzeichnis des Workers ist:

```bash
python -m scripts.run_daily_dashboard --store /srv/yolo/private-eod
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

Tagespakete werden momentan nicht automatisch gelöscht. Vor dem Dauerbetrieb
sind Speicherüberwachung und Aufbewahrung festzulegen. Ein Archivieren älterer
Pakete muss den aktuellen Zeiger, eine Rückfallversion und die Abnahmeprotokolle
erhalten. Die Rohhistorie gehört in eine gesonderte Datensicherung; mehrere
Tagesexporte auf derselben Festplatte ersetzen keine Sicherung.

## Release-Abnahme

Das Dashboard ist aktuell ein lokaler Release-Kandidat. Für die Community-Freigabe
müssen folgende Punkte nachweislich erledigt sein:

- Cloud-Worker eingerichtet, vorhandener Store übertragen, Sicherung und Restore
  geprüft, Secret und Zeitplan aktiv.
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
