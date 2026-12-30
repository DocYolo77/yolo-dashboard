# Dashboard auf Netlify

Der Workflow **Daily Dashboard EOD** veröffentlicht das geprüfte Website-Paket
zusätzlich zu GitHub Pages auf Netlify (`scripts/publish_netlify.py`).

- **Voraussetzung:** GitHub-Secret `NETLIFY_AUTH_TOKEN` (persönlicher
  Netlify-Token). Fehlt es, wird Netlify übersprungen. Läuft der Token ab,
  schlägt der Job `publish-netlify` fehl.
- **Projekt:** Es muss genau ein Netlify-Projekt geben, dessen Name mit
  `yolo-dashboard-` beginnt. Es muss öffentlich sichtbar sein.
- **Neuer Link je Monat:** Projekt in Netlify umbenennen, Anfang
  `yolo-dashboard-` beibehalten, Rest nicht erratbar wählen. Workflow und
  Secret bleiben gleich.
- **Adresse geheim halten:** Sie gehört weder in dieses Repository noch in
  Pull Requests. Im Actions-Protokoll wird sie maskiert.
- **Verbrauch:** Jede Veröffentlichung kostet Netlify-Credits. Ein bereits
  veröffentlichter Datenstand wird deshalb nicht erneut hochgeladen.
- **Gespeicherte Trades:** Der Trade-Rechner speichert im Browser je Adresse.
  Nach einem Adresswechsel sind alte Einträge unter der neuen Adresse nicht da.
