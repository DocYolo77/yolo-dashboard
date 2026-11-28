Nach diesem Abgleich wurden die acht ausgewählten Lücken ergänzt: [Umsetzung und Datenabdeckung](etf-extension-20261128.md). Die folgenden Zählungen beschreiben den Stand vor dieser Ergänzung.

# Abgleich der Themenliste mit dem eingebauten ETF-Universum

Stand des Abgleichs: 28.11.2026. Aktuelle lokale Datenexporte: 19.11.2026.

Geprüft wurden die Konfiguration in `config/etf_universe.json`, die Exporte
`data/etf_monitor.json` und `data/etf_narratives.json` sowie deren Einbindung.
Konfiguration und beide Exporte enthalten dieselben 83 Gruppen mit 92
Referenzprodukten. Darunter sind 45 primäre Branchen-/Themen-Gruppen;
die übrigen Gruppen sind Märkte, Sektoren, internationale Märkte und weitere
Märkte. Die 92 Referenzen bestehen aus 83 primären und 9 Vergleichsprodukten.

Die Nutzerliste enthält 65 Einträge und vermischt Themen, Branchen, Sektoren,
Faktoren, Marktsegmente und einzelne Anlageklassen. Deshalb wurden alle
Dashboard-Kategorien abgeglichen, nicht nur die 45 Themen.

## Ergebnis

- 43 Einträge haben eine passende bestehende Gruppe bzw. breite Referenz.
- 2 Einträge sind durch einen Vergleichs-ETF vorhanden, aber kein eigener Gruppenpunkt.
- 7 Einträge haben nur verwandte oder breitere Gruppen, keine eigene passende Gruppe.
- 13 Einträge fehlen als eigene passende Gruppe bzw. ausdrücklich zugeordnete Referenz.

„Vorhanden“ ist eine Zuordnung anhand der eingebauten Gruppen und Referenzen,
keine Behauptung einer identischen externen Methodik oder eines reinen
Themenexposures. Die Bemerkungen präzisieren breitere Gruppen. „Fehlt“
bedeutet nicht, dass keine entsprechende Einzelaktie in irgendeinem Fonds
enthalten sein kann. Aktuelle Fondsbestände wurden für diesen Abgleich nicht
neu geprüft. Der Abgleich misst keine prozentuale Marktabdeckung.

## Vollständiger Abgleich in der Reihenfolge der Nutzerliste

| Gewünschter Eintrag | Status | Bereits eingebaut | Einordnung |
| --- | --- | --- | --- |
| Agribusiness | Vorhanden | MOO | Agrarwirtschaft |
| AI – Datacenters | Teilweise | IDGT | Digitale Infrastruktur vorhanden; keine eigene AI-Datacenter-Gruppe |
| AI Power & Infrastructure | Teilweise | GRID, PAVE | Stromnetze und US-Infrastruktur vorhanden; keine eigene AI-Energie-Infrastruktur-Gruppe |
| Banks | Vorhanden | KBE | Banken |
| Biotech | Vorhanden | IBB; XBI als Vergleich | Biotechnologie |
| Bitcoin | Vorhanden | IBIT | Eigenständige Bitcoin-Referenz, kein Aktienkorb |
| Broad AI Theme | Vorhanden | AIQ | Künstliche Intelligenz |
| Cannabis | Fehlt | — | Keine eigene Gruppe |
| Chemicals & Materials | Vorhanden | XLB | Breiter Materialiensektor; Chemie nicht separat |
| China Tech | Teilweise | MCHI | China allgemein vorhanden; keine eigene China-Tech-Gruppe |
| Clean Energy | Teilweise | TAN, GRID, NLR | Solar, Stromnetze und Kernenergie vorhanden; keine eigene übergreifende Clean-Energy-Gruppe |
| Cloud Software | Nur als Vergleich | WCLD; SKYY als primäre Referenz | WCLD ist Vergleich in Cloud Computing, kein eigener Gruppenpunkt |
| Consumer Retail | Vorhanden | XRT | Einzelhandel |
| Consumer Staples | Vorhanden | XLP; zusätzlich PBJ | Basiskonsum; zusätzlich Lebensmittel & Getränke |
| Copper Miners | Vorhanden | COPX | Kupferminen |
| Crypto Equities | Vorhanden | BLOK | Blockchain- & Kryptoökosystem |
| Cybersecurity | Vorhanden | HACK; CIBR, BUG als Vergleich | Cybersecurity |
| Defense | Vorhanden | ITA; XAR als Vergleich | Gemeinsame Gruppe Luftfahrt & Verteidigung |
| Diversified Tech | Vorhanden | XLK | Breiter US-Technologiesektor |
| Drones | Fehlt | — | Keine eigene Gruppe |
| Energy | Vorhanden | XLE | Energie |
| Equal-Weighted S&P 500 | Vorhanden | RSP | S&P 500 gleichgewichtet |
| Financials | Vorhanden | XLF | Finanzwerte |
| Fintech | Vorhanden | FINX; IPAY als Vergleich | Fintech & digitale Zahlungen |
| Genomics | Fehlt | — | Keine eigene Gruppe; Biotech ist kein separater Genomics-Tracker |
| Gold | Vorhanden | GLD | Eigenständige Gold-Referenz |
| Gold Miners | Vorhanden | GDX | Goldminen |
| Growth Factor | Vorhanden | IWF | US Growth |
| Healthcare | Vorhanden | XLV; zusätzlich IHF | Gesundheit; zusätzlich Gesundheitsanbieter |
| High Beta Factor | Fehlt | — | Kein eigener High-Beta-Tracker |
| Homebuilders | Vorhanden | ITB; XHB als Vergleich | Hausbau & Bauzulieferer |
| IBD 50 | Fehlt | — | Kein entsprechender Gruppenpunkt oder Referenz-ETF |
| Industrials | Vorhanden | XLI | Industrie |
| Insurance | Vorhanden | KIE | Versicherungen |
| IPOs | Fehlt | — | Keine eigene Gruppe |
| Lithium & Battery Tech | Vorhanden | LIT | Lithium & Batteriewertschöpfung |
| Medical Devices | Vorhanden | IHI | Medizintechnik |
| Memory & Storage | Fehlt | — | Keine eigene Gruppe; allgemeine Halbleiter sind kein separater Memory-/Storage-Tracker |
| Metals & Mining | Vorhanden | XME | Metalle & Bergbau |
| Microcaps | Fehlt | — | Keine eigene Gruppe; Small Caps werden separat durch IWM vertreten |
| Oil & Gas | Vorhanden | XOP; zusätzlich OIH, AMLP | Öl- & Gasförderung; zusätzlich Öldienstleister und Energieinfrastruktur |
| Photonics & Optics | Fehlt | — | Keine eigene Gruppe |
| Physical AI & Humanoid Robotics | Teilweise | BOTZ | Robotik & Automatisierung vorhanden; keine eigene Physical-AI-/Humanoid-Gruppe |
| Quantum Computing | Fehlt | — | Keine eigene Gruppe |
| Rare Earth Metals | Fehlt | — | Keine eigene Gruppe |
| Real Estate | Vorhanden | XLRE, VNQ | Immobiliensektor sowie Immobilien & REITs |
| Regional Banks | Vorhanden | KRE | Regionalbanken |
| Robotics & Automation | Vorhanden | BOTZ | Robotik & Automatisierung |
| Semiconductors Broad | Vorhanden | SOXX | Gemeinsame Halbleiter-Gruppe |
| Semiconductors Large Caps | Nur als Vergleich | SMH; SOXX als primäre Referenz | SMH ist Vergleich der Halbleiter-Gruppe, kein eigener Large-Cap-Gruppenpunkt |
| Silver | Fehlt | — | Keine eigene Silber-Referenz; SIL ist als Silberminen eingeordnet |
| Silver Miners | Vorhanden | SIL | Silberminen |
| Small Caps | Vorhanden | IWM | US Small Caps |
| Software | Vorhanden | IGV | Software |
| Solar | Vorhanden | TAN | Solar |
| Space | Vorhanden | UFO | Raumfahrt |
| Speculative Tech | Fehlt | — | Keine eigene Gruppe oder ausdrücklich zugeordnete Referenz |
| Steel | Vorhanden | SLX | Stahl |
| Tech Mega Caps | Teilweise | XLK, QQQ | Technologiesektor bzw. Nasdaq 100 vorhanden; keine eigene Tech-Mega-Cap-Gruppe |
| Telecom & Connectivity | Teilweise | XLC | Kommunikationsdienste vorhanden; keine eigene Telekom-/Connectivity-Gruppe |
| Transportation & Logistics | Vorhanden | IYT | Transport & Logistik |
| Travel & Leisure | Vorhanden | PEJ | Reisen & Freizeit |
| Uranium & Nuclear Energy | Vorhanden | NLR; URA als Vergleich | Uran & Kernenergie |
| Utilities | Vorhanden | XLU | Versorger |
| Value Factor | Vorhanden | IWD | US Value |

## Was unser Dashboard zusätzlich enthält

Explizite bestehende Gruppen ohne eigenen Eintrag in dieser Nutzerliste:
US-Gesamtmarkt (VTI), S&P 500 (SPY), Nasdaq 100 (QQQ), US Mid Caps (MDY),
zyklischer Konsum (XLY), Internetplattformen (FDN), Gaming (ESPO), Pharma
(PPH), Gesundheitsanbieter (IHF), Broker & Kapitalmärkte (IAI), Lebensmittel
& Getränke (PBJ), Airlines (JETS), Schifffahrt (BOAT), US-Infrastruktur (PAVE),
Stromnetze & Elektrifizierung (GRID), Wasserwirtschaft (PHO), Öldienstleister
(OIH), Energieinfrastruktur & MLPs (AMLP) und Holzwirtschaft (WOOD).
Einige davon sind in der Tabelle als verwandte oder zusätzliche Referenzen
zu breiteren Nutzerbegriffen aufgeführt.

Hinzu kommen die zehn internationalen Gruppen VXUS, EFA, IEMG, EWJ, EWG,
EWY, EWT, INDA, MCHI, EWZ sowie SHY, IEF, TLT, HYG, USO, UNG und ETHA.
China Tech darf dabei nicht mit der vorhandenen allgemeinen China-Gruppe
MCHI gleichgesetzt werden. Gold und Bitcoin sind bereits in der Tabelle
zugeordnet; Silber fehlt als eigene Anlageklassen-Referenz.

## Konsequenz für einen späteren Umbau

Es wurde nichts umbenannt, ergänzt oder entfernt. Zuerst entscheiden wir,
welche fehlenden Gruppen ergänzt und welche bestehenden breiten Gruppen
wirklich aufgeteilt werden sollen. Ein vorhandener Vergleichs-ETF kann
technisch zu einer eigenen Gruppe werden; das wäre eine gesonderte
Taxonomieentscheidung. Überlappende Gruppen wie allgemeine Halbleiter und
Halbleiter-Large-Caps bzw. Robotik und Physical AI sollten anschließend in
einem Marktindikator keine unbeabsichtigten zusätzlichen Stimmen erzeugen.

Kein Push, Merge oder Deployment.
