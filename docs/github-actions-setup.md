# V2 auf GitHub starten

Ziel für den Dauerbetrieb ist die feste Adresse
**https://docyolo77.github.io/yolo-dashboard/**. Sie zeigt aktuell noch V1.
Die separate öffentliche V2-Vorschau liegt bei ChatGPT Sites und ist bislang
ein Snapshot. [Ablauf und Umstellung auf GitHub Pages](github-pages-operation.md).

Stand: 09.12.2026. Der [Review-Branch und Draft-PR #7](https://github.com/DocYolo77/yolo-dashboard/pull/7)
sind online; der geprüfte Startbestand ist als unveröffentlichter Speicher-Entwurf
hochgeladen. Die vorhandene GitHub-Anmeldung wurde nach ausdrücklicher Freigabe
verwendet. Kein Merge nach `main`, kein Deployment und kein produktiver Zeitplan.

## Vorbereitet

- Normaler GitHub-Rechner (`ubuntu-latest`) statt eigenem Cloud-Server.
- Vorhandenes Repository-Secret `MASSIVE_API_KEY` bleibt erhalten.
- Automatisches Laden und Sichern der privaten Historie mit Rückfallversion.
- Tagesprüfung und vollständiges öffentliches Website-Paket.
- Getrennte Schalter für Datenjob und spätere Veröffentlichung.

## Einmaliger Startbestand

Im lokalen Ordner `D:\Nathan\Dashboard2.0\release-preparation` liegen:

```text
eod-state-2026-12-07-50cee54309b04c39acac72fceb9a8fff.tar.gz
eod-state-2026-12-07-50cee54309b04c39acac72fceb9a8fff.json
```

Das Archiv ist 367.126.295 Bytes groß (etwa 367 MB). Es enthält den vorhandenen
Stand vom 07.12.2026; es ist kein neuer Datenabruf vom 09.12.2026.

Am 09.12.2026 lokal geprüft:

- Vollständiges Archiv in ein neues, getrenntes Verzeichnis wiederhergestellt.
- Datenbank, Archiv-/Dateiprüfsummen und Tagespaket erfolgreich geprüft.
- YOLO und Martin Luk aus dem wiederhergestellten Bestand neu berechnet:
  identische vollständige Zeilen und Trefferlisten; 233 YOLO, 386 Leader,
  163 Potent. Alle 100 ETF-Produkte stimmen ebenfalls vollständig überein.
- Historische Nasdaq-Mitgliedschaften und 1.237 Sitzungen der erweiterten
  Kalibrierungshistorie erfolgreich geladen. Die Phase-1-Datenbank enthält
  weiterhin die davon getrennten 460 Sitzungen des gesamten Aktienmarktes.
- Website-Paket mit 667 freigegebenen JSON-Dateien erzeugt; private Dateien
  und unbekannte zusätzliche Exporte werden nicht übernommen.
- Vollständige aktuelle Python-Suite: 650 Tests und 74 Untertests bestanden,
  einschließlich der Kontrolle des späteren GitHub-Pages-Datenstands.
- Diese lokale Abnahme enthält keine Netzabrufe oder Remote-Änderungen.
  Das anschließende Online-Ergebnis ist unten gesondert dokumentiert.

Der Online-Test bestätigte bereits Restore und Zugriff mit dem Repository-Secret.
Die VIX-Tagesbindung wurde dabei nachgeschärft: Der offizielle Cboe-Schlusswert
wird auf den US-Handelstag begrenzt, auch wenn internationale Märkte schon Daten
vom Folgetag liefern. VIX und globaler Kontext werden vor den längeren
Aktienabrufen geprüft.

## Erfolgreicher Online-Probelauf am 09.12.2026

[Daily Dashboard EOD, Lauf 48283878799](https://github.com/DocYolo77/yolo-dashboard/actions/runs/48283878799)
ist erfolgreich. Getesteter Code: `ede0f3d53d7dddc491dacd1c37b00f11db6b7ffb`.
Die Berechnung dauerte rund 25 Minuten. Das fertige Website-Archiv ist
6.032.237 Bytes groß und wurde heruntergeladen, anhand des GitHub-Digests
geprüft und lokal nochmals vollständig validiert.

| Prüfung | Ergebnis |
| --- | --- |
| Gemeinsamer US-Handelstag | 08.12.2026 |
| QQQ: Chart, Health, Benchmark, Diagnose | 649,73 USD, übereinstimmend |
| VIX | 21,83, Cboe-Schlusswert vom 08.12.2026 |
| ETF-Kurse | 100/100 |
| YOLO: 1W / 1M / 3M / 6M | 97 / 127 / 146 / 167 |
| YOLO ohne Dopplungen | 227 |
| Martin Luk: Leader / Potent | 582 / 139 |
| Öffentliche JSON-Dateien einschließlich Charts | 803 |
| Repository-Secret für Datenabrufe | Erfolgreich verwendet; Wert nicht ausgelesen |
| Veröffentlichung | Übersprungen |

Die separaten GitHub-Prüfungen für Market Overview, Screener und Tagespipeline
sind ebenfalls grün. CSI 300 bleibt nicht verfügbar und wird ausgeblendet.
`main` blieb auf `06d319d87ab116d9cdad57b6b7739b76a870e388`. Alle drei
V2-Start-/Veröffentlichungsschalter sind aus bzw. entfernt. Der private
Startbestand wurde anonym mit HTTP 404 bestätigt.

Der Review-Lauf sichert absichtlich keine neue private Generation. Der
Startbestand bleibt auf dem 07.12.; das geprüfte Tagespaket vom 08.12. liegt
zusätzlich lokal unter `release-preparation/online-review-2026-12-08`.
Produktives Speichern mit Job-Token, Online-Rückfall/Restore, fünf echte
Betriebssitzungen und die abschließende Browserprüfung bleiben offen.

Der Startbestand ist bereits eingerichtet. Für eine spätere Wiederherstellung:

1. Im Repository **Releases → Draft a new release** öffnen.
2. Tag **`yolo-private-eod-state`** wählen/neu anlegen. Titel:
   **Privater EOD-Speicher – Entwurf behalten**.
3. Beide oben genannten Dateien anhängen und **Save draft** wählen.
   **Den Entwurf niemals veröffentlichen.** Seine Dateien enthalten private
   Arbeitsdaten. Die Job-Skripte verweigern den Zugriff auf veröffentlichte Releases.
4. Der Workflow verwendet seinen automatisch bereitgestellten `GITHUB_TOKEN`
   mit Schreibrecht für diesen Entwurf. Es braucht keinen weiteren persönlichen
   Token, keinen Cloud-Anbieter und kein neues API-Secret.

Der Entwurf ist keine verschlüsselte Dateiablage. Nur Personen mit Schreibzugriff
sollen ihn sehen können; die Originalhistorie und das Startarchiv bleiben lokal
als getrennte Sicherung. [GitHub erklärt die Sichtbarkeit hier.](https://docs.github.com/en/rest/releases/releases#list-releases)

## Probelauf und täglicher Betrieb

Vor der Installation auf dem Standardbranch kann der Review-Probelauf auch
durch den Push der geänderten `nightly_fixed_screeners.yml` auf
`phase-3/fixed-screeners` starten. Dafür muss vorübergehend
`YOLO_V2_REVIEW_EOD_ENABLED=true` gesetzt sein. Diesen Schalter nach dem Start
wieder entfernen. Der Review-Lauf verändert keinen produktiven Datenstand und
veröffentlicht keine Website. Ein dauerhafter Zeitplan ist dadurch nicht aktiv.

1. Sobald die geprüfte Workflow-Definition auf GitHub verfügbar ist:
   **Actions → Daily Dashboard EOD → Run workflow**.
2. Für den ersten Test **Publish ausgeschaltet lassen**. Ein Review-Branch darf
   lesen und rechnen, verändert aber den produktiven Datenstand nicht.
3. Im Ergebnis Handelstag, QQQ-Abgleich, ETF-Abdeckung und Screener prüfen.
   Das fertige öffentliche Paket heißt `dashboard-site-<Lauf>-<Versuch>`.
4. Vor einer später freigegebenen Übernahme nach `main` zuerst die Pages-Quelle
   prüfen: Bei **Deploy from a branch → main** würde der Merge die Website
   automatisch veröffentlichen. Deshalb nach gesonderter Freigabe auf
   **GitHub Actions** umstellen, während `YOLO_V2_PUBLISH_ENABLED` ausgeschaltet
   bleibt. Erst danach den geprüften Code auf den Standardbranch übernehmen.
   Diese Hosting-Umstellung und der Merge wurden nicht durchgeführt.
   [GitHub: automatische Veröffentlichung aus einem Branch](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site).
5. Für den täglichen Betrieb auf dem Standardbranch unter
   **Settings → Secrets and variables → Actions → Variables** die Variable
   **`YOLO_V2_EOD_ENABLED` = `true`** setzen.
6. Datenlauf Montag–Freitag um 20:43 New Yorker Zeit; Wiederholung vier Stunden
   später. Scheitert eine Prüfung, bleibt die sichtbare Website unverändert.
7. Fünf echte Handelssitzungen einschließlich Wiederholung und Restore abnehmen.
   Online-Abnahme und letzter Browsercheck sind weiterhin offen.

## Veröffentlichung nach Freigabe

Nach der Release-Abnahme bei bereits umgestellter Pages-Quelle
**`YOLO_V2_PUBLISH_ENABLED` = `true`** setzen. Danach veröffentlicht
der erfolgreiche geplante Datenjob das vollständige geprüfte Website-Paket.
Manuelle Läufe verlangen zusätzlich **Publish**. Ohne diesen separaten Schalter
gibt es durch den V2-Workflow kein Deployment. Der alte branchbasierte
Pages-Ablauf muss wie oben beschrieben bereits vor dem Merge abgeschaltet sein.
Der Workflow pusht keine Daten-Commits nach `main`.

## Erneutes Archiv und lokale Wiederherstellung

```powershell
..\.venv\Scripts\python.exe -m scripts.eod_checkpoint pack `
  --store '..\private-eod' --output '..\release-preparation'

..\.venv\Scripts\python.exe -m scripts.eod_checkpoint restore `
  --archive '<Archivpfad>' --receipt '<zugehörige JSON-Datei>' `
  --store '<neues privates Zielverzeichnis>'
```

Das Ziel muss neu sein und außerhalb des Git-Checkouts liegen. Die Prüfsummen
werden beim Restore geprüft. Bei ungültigem Archiv wird kein Zielbestand ersetzt.
