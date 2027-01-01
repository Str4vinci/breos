# Collective self-consumption

`breos.Community` simulates separately metered households sharing PV and
optionally battery export at one location. A household's own PV and battery
serve it first, exactly as in an `App` run. Sharing is settled afterwards
on each meter's 15-minute import and export. It changes supplier bills,
not equipment dispatch.

A community can include households without PV and shared PV-only assets.
Assets have zero household load and no battery. Their actual imports, such
as inverter night draw, and supply-contract fixed charges are still billed.
Each household keeps its own supplier prices or tariff calendar.

## Run a community

Like `App`, the constructor takes a configuration mapping. Load a TOML file
in Python first; the single-site `breos run` command does not run communities.

```python
import tomllib
from breos import Community

with open("configs/examples/community-portugal.toml", "rb") as stream:
    community = Community(tomllib.load(stream))
community.simulate()
result = community.result()
ledger = community.settlement()

home = result.participants["apt-1"]
print(home.npv_savings, home.npv_alone, home.community_benefit)
print(result.shared_coverage_of_import)
print(result.shared_coverage_of_load)
print(result.provenance["settlement_schema_version"])
```

Weather is loaded as for App. For an offline study set `weather_file` in
`[community]`; see [Offline weather](../how-to/offline-weather.md). This example
does not bundle weather. Its prices and equipment costs are illustrative
inputs, not a supplier offer or regulated tariff.

`result()` returns a typed `CommunityResult` with unrounded account tables.
`settlement()` returns a new DataFrame for the first project year, in Wh per
quarter-hour. Both raise `RuntimeError` before `simulate()`. Simulating again
replaces the previous result. First-year interval frames and every year's
totals are kept; full-horizon physical arrays are released after pricing.
The [ledger and results reference](../api/community-settlement.md) defines
the columns, accounts, closure and retention.

## Configuration tables

This complete Porto example has three households, one shared roof and a
battery behind `apt-1`'s meter. `apt-2` has no PV. It uses current PV defaults,
including `solar_position = "auto"`, without restating them.

```{literalinclude} ../../configs/examples/community-portugal.toml
:language: toml
```

Download {download}`community-portugal.toml <../../configs/examples/community-portugal.toml>`.

### The community table

`location`, `resolution = "15min"`, `allocation` and all three shared prices
are required. The shared prices are in the community currency per kWh; an
explicit zero is valid. Other clock and economic keys use App's defaults.

| Key | Meaning |
|---|---|
| `allocation` | `"fixed"` or `"proportional"`; see the allocation rules below. |
| `pool_participant_export` | Pool households' metered PV export, default `true`. Set `false` to keep all households' export with their suppliers. PV-only assets always pool their export. |
| `pool_battery_export` | Also pool households' metered battery export, default `false`. Requires `pool_participant_export = true`. |
| `shared_energy_price` | Paid by receivers for shared energy actually used, and received by injectors. |
| `shared_network_charge` | One community-wide charge on shared use, paid outside the community. |
| `surplus_price` | Sale price for community surplus, attributed to injectors. |
| `schedule` or `custom_schedule` | Calendar for shared price lists, using the [tariff schedule](configuration.md#time-of-use-tariffs) format. |
| `boundary_policy`, `study_date` | Shared price schedule interpretation, as for tariffs. |

Each shared price takes a scalar or a price list by tariff period (and month
season where configured). For example, with
`schedule = "pt_mainland_2026_daily_bi"`, use
`shared_energy_price = { peak = 0.12, off_peak = 0.08 }`.

Set these App keys once in `[community]`; repeating one inside a site is
refused even if its value agrees:

`location`, `weather_file`, `weather_source`, `weather_provider`,
`weather_year`, `start_date`, `resolution`,
`projection_years`, `currency`, `execution_backend`, `discount_rate`,
`inflation_rate`, `import_price_escalation`, `om_escalation`,
`replacement_cost_learning`, `sell_price_inflation`.

The community uses one location, timezone and weather/calendar. Every
project year replays the commissioning calendar, including tariff periods,
as App does; the battery's age and replacement clock continue across years.
Hourly settlement and partial-year `[period]` runs are refused.

### Participants and assets

Each `[[participants]]` entry has a stable `id`, load and supplier prices:
flat `[participants.costs]` prices or `[participants.tariff]`. It may also
have `[participants.reference_tariff]`, own PV, a home battery, inverter
details, costs and supported smart charging using App's site keys. A household
without PV omits PV keys and supplies `annual_consumption_kwh` plus supported
load-profile and billing keys. Its metered import is the prepared load up to
any site import limit. Its export is zero. A household with a battery but
no PV is not supported yet. A household whose PV is unknown can give its
[meter readings](#households-known-only-by-their-meter) instead.
App's [key reference](config-reference.md) describes the reused site keys;
it does not describe community tables.

Each `[[assets]]` entry has an `id`, PV/inverter keys and `ownership`:
participant shares summing to 1, or `"external"`. It must explicitly state
both import prices and fixed supply charges: `costs.electricity_cost` and
`costs.daily_power_cost`, or `tariff.import_prices` and
`tariff.fixed_charge_per_day`. State zero when a charge is absent. Ownership
splits investment, O&M, actual import bills, fixed charges and injection
income once. External owners' expenses stay outside participant accounts;
their receipts leave the community.

Ids are unique across assets and participants and match
`^[a-z0-9][a-z0-9_-]{0,63}$`. Results, ownership and provenance preserve
hyphens and underscores. Sites and community sums use sorted id order, so
reordering the configuration does not change the results.

### Households known only by their meter

A household may already have PV of unknown size, direction or losses. Give
its measured import and export in place of a load and PV:

```toml
[[participants]]
id = "house-with-pv"
costs = { electricity_cost = 0.20, electricity_sold_cost = 0.027, daily_power_cost = 0.30 }

[participants.metered]
file = "house.csv"
import_column = "import_kw"
export_column = "export_kw"
unit = "kW"
```

| Rule | Details |
| --- | --- |
| Rows | One full year of 15-minute rows, starting on any date: 365 days of 24 hours, or 366 with a 29 February. Missing rows, hourly rows and negative values are refused. |
| Time | A first column with the start of each interval and its UTC offset, such as `2026-07-01T00:15+01:00`. |
| Balance | Import and export are net at the meter, so one of them is zero in every row. A row with both is refused. |
| `unit` | `W`, `kW`, `Wh` or `kWh`, for both columns. |
| Other keys | Only `costs`, `cost_preset` and `tariff`. The readings already hold the effect of the load, the equipment and the connection. |

BREOS does not scale or average the readings, and every project year repeats
them. Each reading moves to the same date and time of the study year, on a clock
without summer time. If the clocks change on other dates in the two years, the
readings of the few days in between are one hour off on the legal clock.

The household's reference is the household itself: it buys its import and sells
its export at its own supplier prices. `npv_alone` is therefore zero, and
`npv_savings` is the gain from sharing. The meter does not show the
consumption or the PV production behind it, so `Load_Wh`,
`Own_PV_Production_Wh` and the community's `shared_coverage_of_load` are not a
number (NaN).

The readings carry the weather of their own year, while the PV of the other
sites uses the weather file. Sunny days match only if both are from the same
year, and this changes how much energy is shared.

#### Convert a grid operator's file

Every grid operator writes its files differently. `breos convert-meter` turns
a downloaded file into the CSV above, with the columns `timestamp`,
`import_kw` and `export_kw`:

```bash
pip install "breos[excel]"
breos convert-meter --source eredes Consumos.xlsx house.csv
```

It prints the period, the totals, the readings that the source marks as
estimated and every quarter-hour that it filled, then the
`[participants.metered]` table for the new file. The CSV file does not hold the
supply point or meter number.

| `--source` | File | What it does |
| --- | --- | --- |
| `eredes` | The quarter-hour Excel workbook of an E-REDES supply that injects (mainland Portugal) | Reads the two "medido na IC" columns, which are net in each quarter-hour, not the two "registado" columns. Turns the interval ends on the local clock into interval starts with UTC offsets. Keeps the latest full year, so download at least 366 days. Gives both occurrences of the repeated autumn hour the same readings where the file lists that hour once. Refuses any other missing reading, and a row with both import and export. |

For another source, write a CSV file with the same three columns.

### Site connection limits

Set `site_import_limit_kva` or `site_export_limit_kva` in
`[participants.export]` or `[assets.export]`. The optional
`site_power_factor` defaults to 1. An export limit of zero stops export.
A load-only household can set `site_import_limit_kva` and optionally
`site_power_factor`, and no other `[export]` key.

Sharing offsets delivered metered import. Load left unserved by the site
limit stays unserved. A site limit can also curtail PV before settlement.
Bills price only delivered energy.

When any site has a limit, every site's annual `energy` table and the
community's `yearly` table report `Site_Load_Unserved_Wh` and
`Site_PV_DC_Curtailed_Wh`; sites without a limit show zero. The community
figures sum every site, assets included. The `totals` mapping sums these
quantities over the project in `site_load_unserved_wh` and
`site_pv_dc_curtailed_wh`. Each limited site's provenance records its
configured ratings and resolved limits in watts under `site_connection`.

### Participant battery export

A household with PV and a stationary battery can set `export_periods` and
optionally `export_min_soc` in `[participants.smart_charging]`, with
`prices` in `[participants.export]`. The same dispatch rules as App apply
in `fixed_target` and `discharge_only` modes.

Settlement uses each quarter-hour's net-billed PV and battery export. By
default, the participant sells its battery export at its own
`[export].prices` while its PV export enters the pool. Set
`pool_battery_export = true` to pool its full net export. Pooled energy
earns `shared_energy_price` where receivers use it and `surplus_price`
where it becomes surplus. Because pooled battery export does not earn
`[export].prices`, BREOS skips App's charge-to-export margin check and
warning, and the participant's provenance records
`smart_charging.export_margin_table` as null. Any PV export kept outside
the pool uses the participant's supplier export price. The settlement
ledger separates direct PV export from battery export. It splits battery
export by origin: charged from PV, charged from the grid or unattributed.
Unattributed energy is a fresh battery's opening charge or a replacement
pack's initial charge. App never credits it as PV. All battery origins
follow the same pooling and pricing rules.

### Allocation

- **Fixed:** every participant supplies a nonnegative `coefficient` and the
  coefficients sum to 1 (absolute tolerance `1e-12`). Each interval they are
  renormalised over households that are not exporting, including households
  with zero import. An allocated share above a household's import becomes
  surplus; it is not passed to another household.
- **Proportional:** omit all `coefficient` keys. Coefficients are proportional
  to the receivers' metered imports that interval. If their total import is
  zero, allocation is zero and all pooled injection becomes surplus.

An exporting household receives no share that interval, even when its
export is not pooled. Used and surplus energy are attributed to injectors
in proportion to each one's pooled injection. Assets never receive shares.

## References and money

Each participant has two comparisons:

- **Alone** uses the same equipment, site limits, supplier tariff and
  export prices. It excludes sharing and shared asset ownership.
- **No system** buys the requested load up to the site import limit each
  interval. It uses the reference tariff if set, and the participant's own
  prices otherwise.

`npv_savings` is against the no-system baseline. `community_benefit` is
`npv_savings - npv_alone`, with separate supplier savings, export changes,
shared payments/receipts, network fees, network-credit changes and ownership
parts. Whole assets have net present cost, not an invented no-system NPV.

Shared payments, shared receipts and shared-network fees escalate at
`import_price_escalation`; attributed surplus and unpooled export use
`sell_price_inflation`. Equipment costs, O&M, replacements and discounting
follow App. An optional pack-only terminal health credit stays a separate
sensitivity and does not change the reported community benefit.

An annual network credit is capped against each participant's remaining
supplier network charges, including their fixed part. Shared-network charges
do not increase that cap. The sharing-induced credit change is a separate
annual line; alone and no-system credits remain unchanged. An explicit
asset-tariff credit follows the same supplier cap and ownership split.
Configuration emits one `UserWarning` per such asset, naming its id:
producer-only connections rarely qualify for a network credit, and BREOS
does not judge eligibility. Participants do not receive this warning.

`peak_power` compares the peaks of the sites with the peak of `"all sites"` as
one. The more the sites' peaks fall at different times, the further the joint peak
is below their sum. Homes that share one standard load profile all peak at the same
time, so this needs measured loads.

`shared_coverage_of_import` is presented first: shared use / metered
participant import, the coverage of a household's grid purchases, bounded
by 100%. `shared_coverage_of_load` divides shared use by gross household
load and can exceed 100% when metered import includes battery grid charging.
Shared use offsets metered import, which includes grid charging and inverter
draw; it is capped at that import, not at gross household load. Both ratios
remain available and are zero for a zero denominator. `shared_coverage_of_load`
is NaN when a participant is known only by its meter. There is no unqualified
coverage field.

## Boundaries and regulatory context

This release supports sharing PV and export from household batteries.
Community storage, hierarchical or dynamic allocation, time-varying fixed
coefficients, peer-to-peer trading, community `revalue`, Monte Carlo and the
optimizer are outside its scope, as are vehicles. Households with a
battery but no PV are not supported yet, and a participant cannot use
`battery_replacement_decision = "economic"`. Assets refuse battery, load,
smart-charging and reference-tariff keys. Shared keys inside sites are
refused rather than silently overridden.

Regulatory context is dated **2026-10-06**, following ADR 0006; it has not
been refreshed for this implementation. Portugal's Decreto-Lei n.º 15/2022,
as amended by Decreto-Lei n.º 99/2024 and n.º 130/2026, and ERSE Regulamento
n.º 815/2023 provide the recorded ACC context. The ERSE rules settle
15-minute metered balances, exclude injectors from receiving a share, and
leave fixed-allocation surplus with the receiving installation.
`pool_battery_export = true` reflects how Article 28(3) includes the net
injection of households with integrated storage in the energy for sharing
([ERSE Regulamento n.º 815/2023, Article 28(3)](https://diariodarepublica.pt/dr/detalhe/regulamento/815-2023-216251911)).

The ADR checked the two amending decree-laws in secondary sources only; exact
2026 network-charge/CIEG eligibility was not verified. BREOS does not
calculate legal eligibility, proximity, voltage-level charges or exemptions.
Supply the agreements and charges for the dated study; the example's
`0.02` shared-network charge is an assumption, not a Portuguese tariff.
