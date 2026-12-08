# Martin Luk screeners

The Screener page has independent YOLO and Martin Luk result panels. Martin Luk
uses the pinned Massive CS/ADR population, not the YOLO qualified union. It has
Leader and Potent EOD results, and a separately dated Premarket result list.

Source: https://martinluk.com/screeners/ (independent fan documentation of the
28 October 2026 stream). It does not publish the exact 99+ industry selection in
Potent. Our explicitly disclosed variant uses all industries.

| Screen | Conditions | Default descending sort |
|---|---|---|
| Leader | Cap > $100m, average 10-session share volume > 500k, weekly close × weekly volume > $300m | 1-month performance |
| Potent | Cap > $100m, close > EMA50, close >= EMA21, daily close × volume > $50m, weekly volatility > 3.5%, absolute change from open > 0.5% | Daily price change |
| Premarket | Cap > $100m, average 10-session share volume > 500k, daily close × volume > $50m, weekly volatility > 3.5% | Early-session change % |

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

`scripts.refresh_martin_premarket --store <private-store>` reads the last
validated daily package and fetches `/v3/snapshot` early-trading fields in
batches. These are retained after the regular-session open. It writes the
separate private `martin-premarket.json`, never changes an immutable release.
The browser additionally requires matching EOD version, preceding session and
today's New York date. Missing changes, stale snapshots, and mismatched previous
closes (including split cases) are excluded. Zero early change remains valid.
Regular-session changes are never used as a fallback. Data is labeled delayed.

`.github/workflows/martin_premarket.yml` prepares a private 09:18 New York export
on the separately provisioned `yolo-eod` cloud runner. The existing nightly job
builds the EOD lists. Both have read-only repository permissions and perform no
push, merge, or deployment. Local workflow files do not activate that runner or
the publication step. The initial reference cache must be seeded before normal
bounded daily operation, like the existing private price store.

Search, the optional EMA10/20 ±4% checkbox, sorting, ticker copy, CSV, and hover
charts work independently in both screener panels. Exported CSV includes the
EOD date and a separate premarket timestamp where applicable.

## Verified local data, 8 December 2026

The 7 December Massive EOD revision covers 5,536 CS/ADR rows. Its cheap Martin
filters select 745 reference candidates; all 745 have dated Ticker Overview cap
records, with no missing reference or unreported-cap exclusions. The final cap
and technical rules yield 386 Leader hits, 163 Potent hits and 485 Premarket
candidates. A separately captured 8 December early-session snapshot supplies
482 of the 485 candidates; three have no usable early-session observation.
The retained early-session values are explicitly labeled delayed and completed.
All three lists and matching charts were checked in the local browser. The
complete Python suite passes 624 tests plus 56 subtests; 219 Node tests pass.
