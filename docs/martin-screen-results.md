# Martin Luk screeners

The Screener page has independent YOLO and Martin Luk result panels. Martin Luk
uses the pinned Massive CS/ADR population, not the YOLO qualified union. It has
Leader and Potent EOD result lists, both using the same completed US session.

Source: https://martinluk.com/screeners/ (independent fan documentation of the
28 October 2026 stream). It does not publish the exact 99+ industry selection in
Potent. Our explicitly disclosed variant uses all industries.

| Screen | Conditions | Default descending sort |
|---|---|---|
| Leader | Cap > $100m, average 10-session share volume > 500k, weekly close × weekly volume > $300m | 1-month performance |
| Potent | Cap > $100m, close > EMA50, close >= EMA21, daily close × volume > $50m, weekly volatility > 3.5%, absolute change from open > 0.5% | Daily price change |

Leader's weekly field is the **current calendar-week bar**, not a five-session
moving average. Performance 1M uses the open of the bar on or before the date
30 calendar days earlier. Weekly volatility averages (high-low)/low across bars
in the trailing seven calendar days. EMA21/50 use the full retained adjusted
history with a first-close seed; no SMA50 substitution. Existing EMA10/20 hover
and proximity fields retain the canonical dashboard conventions.

TradingView definitions:
- https://www.tradingview.com/support/solutions/43000775793-how-are-the-most-popular-filters-connected-with-volume-calculated/
- https://www.tradingview.com/support/solutions/43000636536-how-is-performance-calculated-in-the-screener/
- https://www.tradingview.com/support/solutions/43000635876-how-is-volatility-calculated-in-the-screener/

## Data pipeline

`scripts.build_martin_screeners` reads the immutable EOD revision. Cheap
price/volume/EMA gates precede Ticker Overview requests. The private
`martin-reference.json` cache stores dated Massive cap records. Daily cap is
scaled by the split-adjusted price change from that date. References expire
after 45 calendar days, rotate from day 20, and refresh daily near $100m.
Refreshes are bounded to 100 requests per nightly run; missing or expired caps
are excluded and counted, never treated as zero or as a passed condition.
Vendor-unreported caps have a separate count. This approximation does not
capture changes in share count between reference refreshes. Historical Ticker
Overview data is not asserted to be filing-availability-clean backtest data.

The full daily builder exports and validates `martin_screeners.json` alongside
all core dashboard files and exports matching hover charts for its hits. The
receipt carries `martin_methodology_id`; an older daily package without this
component cannot pass the same-session cache check.

`.github/workflows/nightly_fixed_screeners.yml` builds both EOD lists on
a standard GitHub-hosted Linux runner. The private working set, including the
reference cache, is restored from an unpublished state draft. The job token has
contents-write permission for its assets; the job never pushes data commits.
State save keeps the verified fallback. Scheduling and Pages publication have
separate activation switches, both inactive until approved. Local preparation
does not upload the initial state, activate the job, or deploy the website.
See [setup](github-actions-setup.md).

Search, the optional EMA10/20 ±4% checkbox, sorting, ticker copy, CSV, and hover
charts work independently in both screener panels. Exported CSV includes the
EOD date.

## Verified local data, 8 December 2026

The 7 December Massive EOD revision covers 5,536 CS/ADR rows. The final cap
and technical rules yield 386 Leader hits and 163 Potent hits. Their reference
candidates have dated Ticker Overview cap records with no missing reference or
unreported-cap exclusions. Both lists and matching charts were checked in the
local browser. `martin-massive-v2` permits exactly these two EOD presets; the
daily release cache invalidates packages from the previous methodology.
