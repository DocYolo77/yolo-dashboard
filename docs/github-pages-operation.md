# Feste GitHub-Adresse und täglicher V2-Betrieb

Stand: 09.12.2026. Zieladresse:
**https://docyolo77.github.io/yolo-dashboard/**.

Die öffentliche V2-Vorschau liegt derzeit bei ChatGPT Sites/OpenAI. Dort ist
der geprüfte Stand vom 08.12.2026 veröffentlicht; diese Vorschau hat keine
tägliche Aktualisierung. Auf der GitHub-Adresse läuft weiterhin V1. Mit der
späteren Umstellung übernimmt GitHub sowohl Berechnung als auch Hosting.

## Vorbereitet

```text
GitHub Actions, nach dem US-Handelsschluss
  → privaten historischen Bestand wiederherstellen
  → VIX und globalen Kontext vorab prüfen
  → fehlende US-Sitzungen und Korrekturen einlesen
  → Marktbreite, Scores, ETF-Stärke und Screener berechnen
  → alle Exporte und Hover-Charts auf denselben US-Handelstag prüfen
  → privaten Bestand mit Rückfallversion sichern
  → ausschließlich das geprüfte Website-Paket an GitHub Pages übergeben
  → feste öffentliche Adresse ohne Anmeldung erneut abrufen
  → Datenstand, Revision und QQQ-Abgleich bestätigen
```

Der Workflow ist `.github/workflows/nightly_fixed_screeners.yml` mit dem Namen
**Daily Dashboard EOD**. Er verwendet das vorhandene `MASSIVE_API_KEY`-Secret.
Der kurzlebige `GITHUB_TOKEN` sichert den privaten Bestand und berechtigt den
Pages-Upload; für den Dauerbetrieb ist kein persönlicher Token vorgesehen.
Die private Datenbank und API-Schlüssel kommen nicht in die Website.

Hauptlauf: Montag–Freitag um **20:43 New Yorker Zeit**. Im Dezember entspricht
das **02:43 Uhr deutscher Zeit am Folgetag**. Der zweite Versuch läuft vier
Stunden später. Der erfolgreiche Online-Probelauf benötigte rund 25 Minuten
für die Berechnung; die produktive Gesamtdauer einschließlich Sicherung und
Pages-Veröffentlichung ist noch zu messen. Der Handelskalender behandelt
Feiertage und kurze Sitzungen; Zeitpläne können sich auf GitHub verzögern.

## Kontrolle der veröffentlichten Adresse

`prepare_dashboard_site.py` übergibt den bereits validierten Handelstag und
die Datenrevision als Job-Ausgaben an den Pages-Job. Dieser liest nach der
Veröffentlichung `release.json` und `data/market_overview.json` anonym zurück.

`verify_published_dashboard.py` akzeptiert ausschließlich die GitHub-Pages-
Adresse dieses Repositorys. Er verlangt dieselbe Revision und denselben
Handelstag in Freigabedatei, Chart, Health und Benchmark sowie übereinstimmende
QQQ-Schlusskurse. Veraltete CDN-Antworten werden begrenzt erneut geprüft;
Anmeldeseiten, fehlende Dateien und gemischte Versionen erzeugen einen Fehler.

Eine fehlgeschlagene Datenprüfung oder Sicherung verhindert die Veröffentlichung.
Der anschließende Readback meldet eine nicht bestätigte Veröffentlichung als
fehlgeschlagenen Job; er führt keinen automatischen Rollback aus.

## Noch ausstehende Aktivierung

Die Vorbereitung liegt im [Draft-PR #7](https://github.com/DocYolo77/yolo-dashboard/pull/7).
`main`, Hosting-Einstellungen und V2-Startschalter wurden nicht geändert.

Die bestehende Pages-Konfiguration wurde geprüft:

- Quelle: derzeit `legacy`, Branch `main`, Ordner `/`.
- Eigene Domain: keine; HTTPS aktiv.
- Veröffentlichungsregel des Environments `github-pages`: nur `main`.

Für die spätere freigegebene Umstellung ist die Reihenfolge:

1. Pages-Quelle von **Deploy from a branch** auf **GitHub Actions** umstellen,
   während `YOLO_V2_PUBLISH_ENABLED` ausgeschaltet bleibt. Erst danach den
   geprüften V2-Code nach `main` übernehmen. So veröffentlicht nicht schon
   der Merge versehentlich das neue Frontend.
2. Einen manuellen Datenlauf ohne Veröffentlichung prüfen, einschließlich
   privatem Speichern und Wiederherstellung/Rückfall mit dem Job-Token.
3. `YOLO_V2_EOD_ENABLED=true` für den Zeitplan setzen. Die fünf echten
   Handelssitzungen und die abschließende Browserprüfung abnehmen.
4. Nach Veröffentlichungsfreigabe `YOLO_V2_PUBLISH_ENABLED=true` setzen.
   Geplante erfolgreiche Läufe aktualisieren dann dieselbe GitHub-Adresse.
   Ein manueller Lauf veröffentlicht zusätzlich nur mit `publish=true`.
5. Erst nach bestätigter GitHub-Veröffentlichung die bisher verteilte
   ChatGPT-Sites-Adresse auf die feste GitHub-Adresse weiterleiten, damit
   Beteiligte über alte Links keinen veralteten Snapshot sehen.

Diese Aktivierung ist noch nicht durchgeführt. Auf dem Review-Branch erfolgt
kein Pages-Deployment und keine Fortschreibung des produktiven privaten Stores.

Quellen: [GitHub Pages](https://docs.github.com/en/pages/getting-started-with-github-pages/what-is-github-pages),
[Veröffentlichungsquelle](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site),
[GitHub-Zeitpläne](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule).
