# 0010 — Export to the grid from the vehicle and the home battery in tariff periods

- **Status:** Accepted 2026-11-27. Implemented for 0.9.0 in #465. Site
  connection limits are covered by [ADR 0011](0011-site-grid-connection-limit.md).
- **Decided:** 2026-11-27, maintainer grilling; answers in
  [Decisions](#decisions).
- **Review:** 2026-11-14. The reviewer agreed with the recommendation on
  all ten open questions and asked for three changes before acceptance:
  a narrowed departure guarantee (G2), the PV-storage rule stated as a
  policy (G2), and the EEG options tied to the market premium (Regulatory
  setting, G3, G5). This revision makes them. V2G adds no gate to 0.8.0.
- **Date:** 2026-11-14; revised 2026-11-27.

## Context

0.8.0 adds a vehicle as a second, part-time AC-coupled store (ADR 0005,
#420). Its `"v2h"` mode discharges the vehicle to the house load and never
exports, "as the stationary battery never does (ADR 0004 C1)"; ADR 0005 V1
puts vehicle-to-grid (V2G) out of scope, and its alternatives say why: V2G
"needs export from storage, market or tariff rules for it, and a different
reference".

#465 asks for V2G as an extension of the vehicle modes, and for a record of
the decisions first. Its questions:

- **dispatch:** when discharging to the grid pays, and against which price;
- **ledger:** flows and origins for exported vehicle energy (PV-charged,
  grid-charged, away-charged);
- **rules by jurisdiction:** in Germany, network charges on grid energy fed
  back from storage and EEG payment for exported stored PV; in Portugal, the
  rules on exporting stored energy;
- **wear:** export cycles add pack wear and move the replacement date;
- **the stationary battery:** whether ADR 0004 C1 should change for it too.

This record answers each point in eight sections, G1–G8. The maintainer
decided on 2026-11-27 that both stores may export: the vehicle and the
stationary (home) battery. This record therefore lifts ADR 0004 C1 for the
export periods the user names. The vehicle design is built first and the
home battery reuses it. A site grid connection limit follows in #520 with
its own record. [Decisions](#decisions) lists the 20 decisions, and
[Questions resolved](#questions-resolved) maps each earlier open question to
its answer. [Regulatory setting](#regulatory-setting) says which legal
points were read, and which were not verified. This record changes no code.

## Current behaviour this record relies on

Line numbers are at `aa6c6ac` (`rc/0.8.0`, 2026-11-14).

**The vehicle step.** `_dispatch_vehicle_step` (`breos/_dispatch.py:1266`)
dispatches one plugged-in step after the stationary step, on the AC flows
it left (ADR 0005 V4, V5): PV surplus charges the vehicle, the grid supplies
the mandatory charge and, in a charge period, the charge toward the
departure target `T`, and in `"v2h"` a step that did not charge discharges
toward the house deficit. The discharge stops at
`max(F, T − (k − 1) × s_max)`, or at `max(F, T)` when no charge-period step
is left before the departure (`_vehicle_charge_ahead`, `:1361`; ADR 0005
A17). The modes are the integers 0, 1 and 2 in the kernel. The step returns
one AC output, `ac_out`, and the day loop books it as `Vehicle_AC_To_Load`
and lowers `Import_From_Grid` by it (`:1900`, `:1909`). Nothing in the step
can raise an export.

**The stationary step.** The stationary battery is dispatched first, and
reads nothing the vehicle writes (ADR 0005 V4, invariant Q2). With
`battery_coupling = "dc"` it shares the hybrid inverter's AC rating and
operating point with PV (ADR 0002 A6); with `"ac"` it has its own inverter,
rated by `battery_inverter_ac_rating_kw` or `battery_inverter_kw_per_kwh`
(ADR 0004). `[smart_charging]` selects its tariff behaviour: `mode =
"fixed_target"` charges from the grid in `charge_periods` toward
`target_usable_fraction` and discharges in `discharge_periods`;
`"discharge_only"` discharges in `discharge_periods` and never charges from
the grid; `"daily_persistence"` (experimental, App only) plans each day's
target; `"disabled"` is greedy self-consumption. The battery never exports
(ADR 0004 C1); its discharge stops at `battery_min_soc`.

**Origins.** The vehicle's stored energy has a PV origin, a grid origin and
an unattributed remainder (ADR 0002 A8, ADR 0005 V6). Away charging adds to
the grid origin, so the grid origin today is home grid charging plus away
purchases. A discharge removes the origins in proportion to their shares at
the start of the step (`:1848-1849`, `:1890-1895`). The stationary battery
keeps a PV origin and a grid origin in the same way
(`Battery_PV_Origin_Energy_End`, `Battery_Grid_Origin_Energy_End`).

**Ledger.** `LEDGER_SCHEMA_VERSION` is `"3.1"` (`breos/_dispatch.py:311`),
released with 0.8.0. It holds the vehicle columns of ADR 0005 V11, among
them `Vehicle_AC_To_Load` and its PV- and grid-origin shares
(`:395-434`), and the battery's `Battery_AC_To_Load` with its shares.
`PV_AC_Export` is the site's only export column.

**Money.** A tariff prices four flows per step (`_PRICED_FLOWS`,
`breos/projection.py:393-398`): `Import_From_Grid` and `Grid_AC_To_Battery`
at the import price, `PV_AC_Export` at the export price, and the no-system
household's load at the import price. `Export_kWh` is the year's
`PV_AC_Export` (`breos/projection.py:330`), and the emissions stage reads
PV self-consumption as `PV_Production_kWh − Export_kWh`
(`breos/economics.py:916`). Tariff prices are lists by period label of a
schedule (ADR 0002); BREOS has no per-step price series input, so an hourly
day-ahead price is not expressible today.

**Households.** `breos/vehicle/households.py:45` builds R0 (no system,
uncontrolled charging), R1 (the configured system with `reference_mode`)
and R2 (the study). The default reference is one step down, V2H → V1G →
uncontrolled → none (`breos/vehicle/config.py:283`; ADR 0005 decision 19).
`charger_cost` is the installed premium of the configured charger over the
reference charger, which R0 and R1 own (ADR 0005 V10).

**Refusals.** The optimizer refuses `[vehicle]`
(`breos/optimization_config.py:512`), `daily_persistence` is refused with a
vehicle (`breos/app_config.py:2040`), Monte Carlo refuses a BLAST vehicle
(`breos/montecarlo.py:617`) and `daily_persistence`, and a community site
refuses `[vehicle]` (`breos/community/config.py:285`).

**No export limit.** BREOS has a site import limit
(`[smart_charging].grid_import_limit_w`) and no site export limit.

## Regulatory setting

The model needs no regulatory input to run. The rules below decide which
prices a study may assume for energy exported from storage. Each item says
how and when it was checked. The German pages were read on 2026-11-14
through an automated page reader that returns excerpts; the docs quote
their wording from the official text. The Portuguese texts were read on
2026-11-27 from the official publications, with the key quotes checked
against the downloaded text. An item marked "not verified" is an assumption
or an open point, never a finding.

**Germany.**

- **EEG payment for stored energy, §19(3)–(3c) EEG.** Read on
  gesetze-im-internet.de. A storage operator can claim the EEG payment for
  energy stored before it is fed in under one of three options: the
  exclusivity option (3a), for a store that within a calendar year takes
  only renewable energy; the demarcation option (*Abgrenzungsoption*, 3b),
  for a store that also takes other energy, for the share of its fed-in
  energy that a Bundesnetzagentur determination under §85d defines as
  eligible; and the flat-rate option (*Pauschaloption*, 3c), for solar
  installations of at most 30 kW in total operated with storage by the same
  operator, with nothing but solar installations and storage generating
  behind the feed-in point, for at most 500 kWh per calendar year per kW of
  installed solar power. The payment per kWh is what would have been due
  without storage. The options carry different claims: (3a) is granted
  with the market premium and with the fixed feed-in tariff ("in
  Verbindung mit Absatz 1 Nummer 1 und 2"); (3b) and (3c) name only
  §19(1) Nr. 1, the market premium under §20. Paragraph 3 applies options
  (3b) and (3c), not (3a), "entsprechend" to charging points for electric
  vehicles, which for this purpose are treated as storage: energy drawn
  through the charging point and used in the vehicle counts as consumed in
  the charging point, and energy the vehicle feeds into a grid through it
  counts as generated there. That sentence names no claim of paragraph 1.
  Read literally, a vehicle's feed-in can earn EEG support only as a
  market premium, that is, in direct marketing; it is not the ordinary
  fixed feed-in tariff of a household installation. Whether the
  "corresponding" application reaches the feed-in tariff is a legal
  question this record does not answer. A stationary household battery
  that also charges from the grid falls under (3b) or (3c) directly. Not
  read: the transitional rules the page's footnotes cite for (3)–(3c)
  (§100(34), §101(1)).
- **The determination under §85d.** The Bundesnetzagentur adopted the
  determination on the market integration of storage and charging points
  (MiSpeL, file reference 618-25-02) on 1 October 2026. Read: its press
  release of that date and the determination's page. Not read: the operative
  part with its reasons, and annexes 1 and 2, which hold the formulas. The
  press release says that the demarcation option is open to all users and
  usually needs two meters; that the flat-rate option serves households
  with a solar installation of up to 30 kWp and usually needs one meter;
  that the flat-rate option cannot be applied until the state-aid approval
  of its legal basis; that until the end of September 2027 the options need
  the consent of the network operator and the metering operator; that
  bidirectional charging points, excluded from EEG support before, are
  treated as storage as far as possible; and that for grid energy that is
  stored and fed back "correspondingly less levies and network charges" are
  paid on the withdrawal. The determination's page describes the EEG
  support as direct marketing with a market premium, which agrees with
  (3b) and (3c). §19 itself contains no state-aid condition; the press
  release's statement on the flat-rate option is recorded as the
  release's.
- **Network charges on energy fed back, §118(6) EnWG.** Read on
  gesetze-im-internet.de. Storage built after 31 December 2008 and
  commissioned within 18 years from 4 August 2011 is exempt for 20 years
  from network access charges on the energy it withdraws to store, and only
  to the extent that the energy is withdrawn from a transmission or
  distribution network for storage and the recovered energy is fed back
  into the same network later; "§21 EnFG applies correspondingly". The
  paragraph does not name charging points, but it applies §21 EnFG
  correspondingly, and §21(3) EnFG applies the levy rule of its paragraph
  1 to charging points. That supports investigating ADR 0005's statement
  that the exemption covers charging points since 23 December 2025 (BGBl.
  2025 I Nr. 347). It is not enough to correct that statement, nor to
  promise relief to a household charging point or battery. BREOS does not
  model the relief (decision 5); it is a roadmap item. Not verified: the
  gazette entry; whether a household's charging point or battery
  qualifies; whether a vehicle that uses most of what it withdraws for
  driving is exempt in proportion to what it feeds back; and whether the
  exemption needs an approval (one sentence of the paragraph requires
  approval, and the reader could not say to which exemption it refers).
- **Levies, §21 EnFG.** Read on gesetze-im-internet.de, in excerpts. The
  claim to levies on energy a store withdraws falls to zero to the extent
  the store feeds energy back (1); paragraph 1 applies to charging points
  (3); the reduction needs the user's notifications, quantities measured or
  demarcated in conformity with metering and calibration law, and takes for
  each 15-minute interval the lower of the grid quantity and the storage
  quantity (4); in a year with a payment under the flat-rate option it is
  limited to the energy withdrawn from the grid in that year (4a).
- **Electricity tax.** ADR 0005 records §5a(3) StromStG for energy a
  vehicle feeds back and that is used at the charging point's site. Not
  verified: the tax treatment of energy a store feeds into the public
  grid, and of the grid energy withdrawn for it.
- **§14a EnWG.** As in ADR 0005. Not verified: whether a charging point
  or battery that feeds in changes its treatment as a controllable
  consumption device.
- **Connection rules.** Not verified: the registration and the technical
  connection rules for a charging point or battery that feeds in, and any
  limit on its feed-in power.

**Portugal.** Read on 2026-11-27 in the official texts. An earlier file
of this draft, `dl93-r77f/dl93.pdf`, was a "page not found" page, not the
decree; the decree was read on diariodarepublica.pt.

- **Electric mobility, Decreto-Lei n.º 93/2025, de 14 de agosto.** Art.
  2(a) defines bidirectional charging (*carregamento bidirecional*): a
  charging operation in which the direction of the flow may be reversed,
  vehicle to grid. Art. 6(2) sets the communication standards for it by
  reference to Regulation (EU) 2023/1804 (AFIR). Art. 15(1)(i) lets a
  charging-point operator provide system and flexibility services,
  including on behalf of vehicle users, "em termos a regulamentar pela
  ERSE". The decree says nothing on the sale, price or network charges of
  energy injected. Decreto-Lei n.º 155/2026 amends only its Art. 44
  (transition to 31 December 2027).
- **Self-consumption, Decreto-Lei n.º 15/2022** (consolidated). Art.
  3(aa): stored energy includes vehicles that can inject through the
  installation's bidirectional charging points. Art. 3(dd): the surplus
  is "energia produzida por UPAC e não consumida nem armazenada". Art.
  3(f): a self-consumer may store or sell "eletricidade com origem
  renovável de produção própria". Art. 88(1)(e): the surplus is sold on
  markets or by bilateral contract, directly or through third parties;
  Art. 88(1)(g): no double charges, network access included, for stored
  energy confined to the installation. Art. 288: the last-resort
  supplier buys the surplus transitionally at a formula on the monthly
  OMIE price for Portugal, less a cost term.
- **ERSE Orientação n.º 1/2026** (27 January 2026), storage inside a home
  consumption installation: its charging is billed "em igualdade de
  circunstâncias com o consumo"; its injection is exempt from regulation
  charges only within self-consumption or its surplus; and injection is
  today restricted to licensed production or storage in self-consumption.
- **Regulamento do Autoconsumo n.º 815/2023**, as amended by Regulamento
  n.º 8/2026. Art. 3(2)(f): storage includes vehicle batteries. Art.
  13(1): injected surplus "é equiparada a produção". Art. 7: the net
  quarter-hour export of internal delivery points for vehicles is treated
  as injection into the public grid. Not read: the amendment of its
  Art. 28.
- **Conclusion for the docs.** A home battery or a vehicle injects only
  within self-consumption. Export of PV-origin energy from storage can be
  priced at the self-consumption surplus price: a market agent's agreed
  price, or the last-resort formula on the OMIE price. Grid-origin export
  has no defined price in Portugal, and grid charging pays network charges
  like any consumption. A study that prices grid-origin export states its
  own assumption. No text found authorises or forbids a household to
  re-inject grid-charged energy.

**Consequence for the model.** In Germany the legal frame for export from
household storage exists since 2025–2026, and its quantities come from
metering formulas this record has not read. In Portugal the frame is
self-consumption: a price exists for stored PV surplus, and none for
grid-origin energy. BREOS therefore takes every export price from the user
(G3) and bundles none (G5).

**Hardware.** V2G needs a vehicle and a charger that support bidirectional
power transfer to the grid, for example under ISO 15118-20:2022. BREOS
takes that support as given by the configuration and models no protocol.
A home battery's inverter already feeds the AC bus; export needs no new
hardware in the model.

## Decision

### G1. Scope

**Which store exports.** The options were:

- (a) The vehicle only. The stationary battery keeps ADR 0004 C1.
- (b) The vehicle and the stationary battery, under one export rule.
- (c) The stationary battery first, the vehicle later.

Decided: (b) (decision 1). Both stores may export, each in the tariff
periods the user names for it, under one export rule: house first, then
export down to a floor, no PV stored on an export step except PV a
hybrid inverter would clip (decision 19). This record lifts ADR 0004 C1 for those
periods only; outside them the stationary battery never exports, as
today. The German rules read for this record treat a stationary store and
a charging point alike, and the Portuguese rules treat both as storage in
self-consumption, so the regulatory case is the same for both. The pricing
and ledger design (an export flow with origin shares, one shared price
list) serves both stores.

The cost of (b) is in the stationary step: C1 underlies every stationary
result, the planner's cost objective assumes a battery that serves the load
only, and a DC-coupled battery shares the hybrid inverter's rating and
operating point with PV (ADR 0002 A6). G2 handles each: the planner is
refused with battery export (decision 14), DC export takes only the
inverter rating that PV leaves (decision 13), and the stationary step
still reads nothing the vehicle writes (decision 16).

**Order of work** (decision 2). One record; built vehicle first, then the
home battery, then the site connection limit (#520). All three are in
0.9.0.

**Energy arbitrage only.** Export here means that a store sells energy to
the grid at a price per kWh the user states, in tariff periods the user
names. Out of scope:

- **market services:** frequency response, balancing, capacity or
  redispatch payments, and operation by an aggregator. They are paid for
  power held available, are dispatched within a step, and depend on
  contracts and market data BREOS does not have;
- **dynamic prices:** an hourly day-ahead price is not a BREOS input (see
  above). Export on such prices needs a price series input and a rule or a
  planner that reads it; they go into 0.10 (decision 11);
- **collective self-consumption:** this ADR covers export from single-site
  runs. ADR 0006 K5 records the later community battery export decision;
- **the network operator's control** of the charging point or battery
  (§14a EnWG) and any feed-in limit of a connection rule.

Everything else in ADR 0005 V1 stays: one vehicle per site, its own
bidirectional charger on the AC bus, away driving and charging off the
site's meter.

### G2. Dispatch rule

`"v2g"` is `"v2h"` plus export. On a plugged-in step in an export period,
the vehicle serves the house deficit first and then discharges to the grid
with the charger rating that is left, down to an export bound that keeps
the departure target reachable through charge periods. The home battery
gets the same shape in its own step (see [The home battery](#the-home-battery)
below).

**When to export.** The options:

- (a) **Named periods.** A new key, `export_periods`, selects the tariff
  periods in which a store exports, as `charge_periods` and
  `discharge_periods` select theirs.
- (b) **A price threshold.** Export on every step whose export price
  exceeds the cheapest import price still reachable before the departure,
  divided by the round-trip efficiency, plus a margin for wear.
- (c) **The planner.** A daily target for the vehicle chosen from
  forecasts, as `daily_persistence` chooses the stationary battery's.

Decided: (a), for both stores. A BREOS tariff is a schedule of periods
with one price each, so a threshold on period prices selects a set of
periods and nothing else; (a) lets the user state that set, and it is
causal, cheap and the same in both backends, as the deadline guard is. (b)
becomes the right rule once a per-step price series exists (0.10). (c) is
refused with a vehicle today (ADR 0005 V7) and stays refused: the planner
does not carry the vehicle. With battery export the planner is refused too
(decision 14).

BREOS does compute (b)'s comparison once, at validation, as a check on the
periods the user chose. For each export period `p` and each charge period
`q`, with the store's full-load round trip `η_rt`:

```text
margin(p, q) = export_price[p] × η_rt − import_price[q]
```

There is no feed-back credit term (decision 5). For the vehicle,
`η_rt = charger_efficiency² × charge_efficiency × discharge_efficiency`.
For the home battery, `η_rt = battery_inverter_efficiency² × battery_rte`
with AC coupling, and `grid_charge_efficiency × battery_rte ×
inverter_efficiency` with DC coupling; nominal efficiencies, so the check
is a screen, not the dispatch's realised round trip. The table goes to
`provenance.vehicle` and `provenance.smart_charging`. A configuration in
which no pair has a positive margin gets a warning, not a refusal: the
result then reports the loss, as ADR 0005 V7 reports greedy V2H under flat
prices. A store without `charge_periods` has no table. With the
configuration example of ADR 0005 V2 (charger 0.94, battery 0.95 each
way), the vehicle's `η_rt` is 0.797449, so grid energy must be sold at
1.254 times its purchase price before wear.

**Flat prices.** `export_periods` needs a `[tariff]` and the shared
`[export]` price list (G3, G7), and `"v2g"` needs `export_periods`. A run
without a tariff cannot export from storage. Under a tariff with one import
price, and one export price for PV and storage alike, export from storage
has no benefit: grid energy bought and sold at any export price below
`import / η_rt` loses, and stored PV sold later at the price it would have
earned directly loses the round trip. The docs say so, reference case VG1
shows the loss for the vehicle, and case VB4 (G8) for the home battery.

**The vehicle step.** Additions to ADR 0005 V5, with `F_g = v2g_min_soc ×
cap_v` (G7), `c` the number of charge-period steps after this one and
before the next departure, and `s_ret` the most one charge-period step can
store: `s_max`, or with a site import limit
(`[smart_charging].grid_import_limit_w`) the energy the charger stores from
that limit in one step, whichever is smaller:

```text
export_step = "v2g", in an export period, no stationary grid charge this step

# 1. PV surplus
#    export_step: only toward the mandatory charge; the rest of the surplus
#    stays PV_AC_Export, sold at this step's PV export price
#    otherwise: as V5
# 2. grid charge: as V5
# 3. discharge (no charge this step)
bound_h = V5's bound with A17                       # house discharge
bound_g = max(F_g, bound_h, T - c * s_ret)          # export; F_g with no departure
ac_load = min(deficit, P_wh)                        # discharge period, or none set
ac_exp  = P_wh - ac_load                            # export_step only
#    (a) deliver ac_load + ac_exp if the pack then stays at or above bound_g
#    (b) else deliver all energy above bound_g, if that is more AC than
#        ac_load: the excess is exported and E lands exactly on bound_g
#    (c) else no export: V5's discharge to the load, down to bound_h
```

`deficit` is the house remainder after the stationary step, which may
itself have discharged or exported (decision 16).

- **House first.** The house deficit is served before any export. That is
  the wiring, not a choice: the charger feeds the house AC bus, and only
  what the house does not take crosses the meter. Load and export share
  one charger operating point, as PV and grid AC share one when charging
  (ADR 0004 C7): the total AC is converted once.
- **The export bound.** Export does not discharge energy that the remaining
  charge-period steps could not return at `s_ret` each before the
  departure: `T − c × s_ret` counts only charge-period steps, where V5's
  guard counts every step at `s_max`. Without it, a
  deep export before a short night would be bought back by the mandatory
  charge in whatever period precedes the departure, the round trip A17
  removed for V2H.
- **No `charge_periods`** (decision 3). `c` is 0 and export takes only
  energy above `T`, which is PV the vehicle stored beyond its trip need.
  This differs from A17's convention, under which no `charge_periods`
  means every step may recharge; a sale needs a buy-back price the user
  has named, and greedy export would otherwise be the default. Validation
  warns, and `provenance.vehicle` records that export is capped at `T`
  because `charge_periods` is unset.
- **The departure guarantee, and its limits.** `bound_g ≥ bound_h` on
  every step, so one export step never leaves the pack below where V2H
  would stop. Over a whole absence the guarantee is narrower. `bound_g`
  counts each remaining charge-period step at `s_ret`; it does not know
  the future house load, nor a stationary battery's grid charge, which
  share the site import limit with the vehicle in those steps. Without a
  site import limit, `s_ret = s_max` is reached on every charge-period
  step, and every target reachable at an export step is still reached at
  the departure (GQ5). With a limit, a charge-period step can store less
  than `s_ret`, and a departure after an export can be short where the
  `"v2h"` run's is not. V5's guard has the same gap for V2H (ADR 0005 A17)
  and is not changed here (GQ1); V2G drains deeper and makes the gap
  larger. The shortfall is reported, not hidden: it is the existing short
  departure count and unserved driving energy, and GQ9 and reference case
  VG5 show it. The options were to refuse `"v2g"` with a site import limit,
  which refuses a common household case; to reserve a margin for the house
  load, which needs a forecast the rule avoids; or to derate `s_ret` by a
  user factor, a key with no sourced value. Decided: the cap in `s_ret`,
  this narrowed guarantee in the docs, and a validation warning when
  `"v2g"` runs with a site import limit.
- **PV in an export period.** On an export step the vehicle does not store
  PV surplus beyond its mandatory charge; the surplus goes to the grid as
  `PV_AC_Export`, and the vehicle exports beside it. This is a dispatch
  policy, chosen for one direction per step and a rule without forecasts.
  It is not always the better choice: a later export period can pay more,
  and stored PV can serve the house later at the import price, often the
  largest of the prices. A study that names a period with PV surplus in
  the vehicle's `export_periods` can therefore earn less in `"v2g"` than
  in `"v2h"`; the docs say so, and reference case VG6 shows it. The
  alternative, store PV first and export only from what is left, needs a
  rule for when stored PV is sold rather than kept, which is the planner's
  question (refused, ADR 0005 V7). One direction per step is kept: a step
  with a mandatory charge charges and does not export.
- **No export beside stationary grid charging.** A step in which the
  stationary battery charges from the grid has no vehicle export: at the
  meter the two would net, and the vehicle would in effect charge the
  stationary battery, which ADR 0005 V4 excludes. Validation refuses a
  tariff period named both in `[smart_charging].charge_periods` and in
  `vehicle.export_periods`; the step condition covers the rest. The PV
  inverter's night draw stays with the grid (ADR 0005 decision 16), so an
  export step can book that small import beside the export; the bill nets
  the two at the meter (decision 20).
- **Away-charged energy** (decision 7). Energy charged away and exported
  at home is allowed and reported by origin (G4). Validation warns when
  `away_charging.price` is below the lowest `[export].prices` value.
- **Limits.** `Vehicle_AC_To_Load + Vehicle_AC_Export ≤ P_wh`. There is
  no per-store export power key (decision 9). A site connection limit in
  kVA for import and export, shared by PV, battery and vehicle, with PV
  curtailed last, is #520, built after this record with its own design.
- **Exact landings.** An export that the bound binds lands on `bound_g`
  exactly, as V5's discharge lands on its guard.

#### The home battery

The stationary step gains export on the same pattern, with the stationary
battery's own keys in `[smart_charging]` (G7). The battery has no
departure, so it needs no departure bound; its floor is a fixed state of
charge.

With `F_b = export_min_soc × cap_b`, on the same SOH-derated basis as
`battery_min_soc` (decision 15), and `F_min = battery_min_soc × cap_b`:

```text
battery_export_step = export_periods set, this step in one of them

# 1. PV surplus
#    battery_export_step: DC stores only PV the hybrid inverter would clip
#    (the inverter is then full, so room below is 0); AC stores no PV;
#    the unclipped surplus stays PV_AC_Export, sold at the PV export price
#    otherwise: as today (store, then PV_AC_Export)
# 2. grid charge: none (export_periods are disjoint from charge_periods)
# 3. discharge, only if the battery did not charge this step
room    = DC: inverter AC rating - PV AC output this step
          AC: battery inverter AC rating
ac_load = min(deficit, room)                        # as today
ac_exp  = room - ac_load                            # battery_export_step only
#    (a) deliver ac_load + ac_exp if the battery then stays at or above F_b
#    (b) else deliver all energy above F_b, if that is more AC than
#        ac_load: the excess is exported and E lands exactly on F_b
#    (c) else no export: today's discharge to the load, down to F_min
```

- **House first, then export** (decision 15). The battery serves the house
  deficit as today, down to `battery_min_soc`, and exports only what is
  left of its rating and only down to `export_min_soc`.
  `export_min_soc` defaults to `battery_min_soc` and may not be below it.
  There is no rule that exports first and serves the house from the grid.
- **The `fixed_target` target is not a reserve.** `target_usable_fraction`
  is a charging goal for `charge_periods`. Export may take the battery
  below it; the next charge period charges toward it again, at its import
  price, as today.
- **PV on an export step** (decision 19). As for the vehicle: on a
  battery export step the battery does not store the PV surplus, which
  goes to the grid as `PV_AC_Export`, and the battery exports beside it.
  The one exception is DC coupling: the battery stores PV that the hybrid
  inverter would otherwise clip. On such a step the inverter is full, so
  the export room is zero and the step still has one direction. With AC
  coupling the battery stores no PV on an export step. Storing PV first
  was rejected: a small PV surplus would block a full export on that
  step, the battery would flip between charging and exporting inside one
  period, and PV that would sell at the PV price could be stored and
  resold at the storage export price. Results change only in runs with
  battery `export_periods`.
- **DC coupling** (decision 13). PV goes first through the hybrid
  inverter. Battery AC to the load and to the grid share what is left of
  the inverter's AC rating after PV's AC output that step:
  `PV AC + Battery_AC_To_Load + Battery_AC_Export ≤ inverter AC rating`.
  PV DC is never curtailed for the battery. The hybrid inverter converts
  PV and battery DC at one shared operating point (`_combined_conversion`,
  ADR 0002 A6), so battery export moves PV's AC efficiency slightly, as
  battery discharge to the load does today.
- **AC coupling** (decision 13). The battery inverter's own rating limits
  it: `Battery_AC_To_Load + Battery_AC_Export ≤ battery inverter AC
  rating`. The PV inverter is unchanged.
- **Modes and the planner** (decision 14). `export_periods` is accepted
  with `mode = "fixed_target"` and `"discharge_only"`. It is refused with
  `"daily_persistence"`: the planner's objective assumes a battery that
  serves the load only, and a planner export objective is 0.10 work.
  `"disabled"` takes no other key today, except `grid_import_limit_w`
  when `[vehicle]` is present, and keeps refusing `export_periods`.
- **Periods.** Battery `export_periods` are disjoint from its
  `charge_periods` and lie within its `discharge_periods`, as for the
  vehicle; with `overlap_policy = "hold_target"` the rule is the same,
  since the overlap concerns charge and discharge periods only.
- **Exact landings.** An export that `F_b` binds lands on `F_b` exactly.

**Both stores in one step** (decision 16). The order of ADR 0005 V4
stays. The stationary step runs first: house, then battery export. The
vehicle step runs second on what it left: the house remainder, then
vehicle export with its free charger rating. The vehicle never edits the
stationary step, so every stationary flow is the same with and without a
vehicle (ADR 0005 Q2; GQ3). Both exports cross the meter and add. The rule
"no vehicle export on a step where the stationary battery charges from the
grid" stays.

**Billing on the meter's net per step** (decision 20). The vehicle can
charge from the grid on a step where the battery or PV exports, and an
export step can carry the PV inverter's night draw as import. Examples are the vehicle's mandatory charge
(`breos/_dispatch.py`, about `:1306`) and a vehicle in `"uncontrolled"`
that charges on arrival in an evening export period; `"uncontrolled"`
refuses `charge_periods` (`breos/vehicle/config.py:273`), so no period
refusal can catch it. The energy ledger keeps the gross store flows:
dispatch never routes battery energy to the vehicle, and ADR 0005 V4
holds. The bill uses the meter's net per step:

```text
billed_import = max(0, Import_From_Grid − meter_export)
billed_export = max(0, meter_export − Import_From_Grid)
Netted_At_Meter = min(Import_From_Grid, meter_export)
meter_export = PV_AC_Export + Vehicle_AC_Export + Battery_AC_Export
```

Each is priced at that step's price: billed import at the import price,
billed export split over its sources in proportion to their shares of
`meter_export`, each at its own export price (PV at the tariff's, storage
at `[export].prices`). `Netted_At_Meter` (average W in the ledger,
`Netted_At_Meter_kWh` in the year rows) reports the netted energy. A
step with flow in one direction only has `Netted_At_Meter` = 0 and is
billed exactly as today. Netting applies to every run, not only to runs
with export from storage, so the build scans the existing goldens for
steps with both import and export; if any exist, their bill change is
listed in the CHANGELOG as a known change (GQ1, GB1). Validation still
refuses a tariff period named both in
`[smart_charging].export_periods` and in `vehicle.charge_periods`: the
money is right without it, but a configured charge in a battery export
period would be the battery charging the vehicle by plan, which V4
excludes from dispatch. GB5 checks the netting.

**Margin warning for the battery** (decision 17). A battery with both
`charge_periods` and `export_periods` gets the margin table above and the
same warning when no pair has a positive margin.

### G3. Export pricing

**The price of energy exported from storage.** The options were:

- (a) The tariff's `export_prices`, as for PV.
- (b) One price list for all export from storage.
- (c) Two lists: one for the PV-origin share, one for the rest.
- (d) One list per store.

Decided: (b) (decision 4), as one shared `[export]` section (decision
12): `[export].prices`, required when any store names `export_periods`,
with no default. It prices the vehicle's and the battery's export, of any
origin. PV inverter AC that is exported directly, `PV_AC_Export`, keeps
the tariff's `export_prices`, as today. The tariff's export price is in
most studies a PV remuneration (an EEG rate, a supplier's surplus price),
and neither jurisdiction pays that rate for grid energy fed back;
defaulting to it would pay it silently. A study that does want the
tariff's price repeats it. (c) would let a German study in direct
marketing price the eligible share under the demarcation option at its
market premium and the rest at a market value, or a Portuguese study price
only the PV-origin share; but that share comes from metering formulas, not
from BREOS's proportional origins, and pricing by origin would present a
model convention as the legal split. The origin shares are reported (G4)
and carry no money; pricing by origin is a roadmap item, after MiSpeL's
annexes 1 and 2 are read (likely the flat-rate cap of §19(3c)). (d) would
let the two stores earn different prices behind one meter, which no rule
read here supports.

- `Vehicle_Export_Revenue` and `Battery_Export_Revenue` are each store's
  AC export at `[export].prices`, per step, in year-1 prices, escalated
  with the export price escalation (`sell_price_inflation`), as PV export
  revenue is.
- PV surplus that an export step leaves to the grid is `PV_AC_Export` at
  the tariff's export price, as today.
- In the build, period prices are resolved once to a per-step price array
  (decision 11), so a later price-series input in `[export]` needs no new
  pricing code. Dispatch on such prices is new work in 0.10: the period
  rule of G2 reads period masks, not prices.

**Grid energy fed back.** Grid energy a store takes at home is part of
`Import_From_Grid` and pays the import price, as all grid charging does.
Fed back, it earns `[export].prices` like the rest of the export. The
options for the network charges and levies paid on it were nothing more,
an optional credit per kWh on the home-grid-origin share, or tracking the
network part of the price each stored kWh was bought at.

Decided: nothing more (decision 5). `feed_back_credit_per_kwh` and
`Vehicle_Feed_Back_Credit` are removed from the design, and the margin
check is `export_price × η_rt − import_price`. Whether the German relief
applies to a household charging point or battery is not verified
(Regulatory setting), and its application follows the 15-minute metering
rule of §21(4) EnFG, which BREOS's proportional origins are not. In
Portugal grid charging pays network charges like consumption. The docs say
that German grid arbitrage is shown without the network-charge relief. The
relief is a roadmap item.

### G4. Ledger and results

**Vehicle export flows.** Four new columns, average W, zero outside
`"v2g"`:

- `Vehicle_AC_Export`: charger AC that leaves through the meter;
- `PV_Origin_Vehicle_AC_Export`, `Grid_Origin_Vehicle_AC_Export` and
  `Away_Origin_Vehicle_AC_Export`: its shares. The unattributed share is
  the remainder, as for `Vehicle_AC_To_Load`.

**Battery export flows.** Three new columns, average W, zero without
battery `export_periods`:

- `Battery_AC_Export`: battery AC that leaves through the meter (from the
  hybrid inverter with DC coupling, from the battery inverter with AC
  coupling);
- `PV_Origin_Battery_AC_Export` and `Grid_Origin_Battery_AC_Export`: its
  shares, with any remainder unattributed, as for `Battery_AC_To_Load`.

The battery has no away origin.

**How export takes the origins.** The options were in proportion to the
shares at the start of the step, PV origin first, or grid origin first.
Decided: in proportion, as every discharge (ADR 0002 A8), for both
stores. The pack does not order its energy, the step keeps one origin
fraction, and an order would choose the answer to "how much stored PV was
exported", which the law settles by metering.

**What origin shares mean** (decision 18). The docs say: the shares are
computed from the step's flows, with proportional mixing inside the pack.
In practice they are measurable only with separate meters (grid, PV,
storage or charger), and they are legally defined only where a rule says
how, for example the German demarcation option with two meters. A house
with a single meter cannot observe them. They are a model account, not a
metered or legal quantity.

**The away origin.** #465 asks for away-charged energy apart from
grid-charged. Today the grid origin holds both. Splitting it by renaming
would change the meaning of released 3.1 columns, so the away origin is
added as a part of the grid origin, tracked in every vehicle mode:

- state: `Vehicle_Away_Origin_Energy_End` (Wh), at most
  `Vehicle_Grid_Origin_Energy_End`;
- removals: `Away_Origin_Vehicle_Discharge_DC`,
  `Away_Origin_Vehicle_AC_To_Load`, `Away_Origin_Vehicle_Drive_Energy`,
  `Away_Origin_Vehicle_Capacity_Window_Loss` and
  `Away_Origin_Vehicle_Replacement_Energy_Removed`, each a part of the
  grid-origin column of the same name;
- its additions are the stored away charge, `Vehicle_Away_Charge_Purchased −
  Vehicle_Away_Charge_Loss`, already in the ledger.

The home-grid origin is the grid origin less the away origin. Every
existing column keeps its meaning and its values.

**Existing columns.**

- `PV_AC_Export` stays PV inverter AC sold directly. Storage export is
  never added to it: PV production, self-consumption and the PV loss
  waterfall are built from it.
- `Import_From_Grid` is unchanged by export.
- `Vehicle_Discharge_DC`, `Vehicle_Discharge_Loss` and
  `Vehicle_Charger_Loss` cover the whole vehicle discharge, load and
  export; the battery's discharge and loss columns
  (`Battery_Discharge_DC`, `Battery_Discharge_Loss`, and the inverter loss
  of its coupling) cover the whole battery discharge in the same way.
- The site's export through the meter is `PV_AC_Export +
  Vehicle_AC_Export + Battery_AC_Export`.

**Versions.** Fourteen columns are added (ten for the vehicle, three for
the battery, and `Netted_At_Meter`) and none renamed: the ledger becomes `"3.2"` in 0.9.0, which
ships both stores. The battery's columns need no version of their own
because they ship in the same release; a release that shipped only the
vehicle would have needed a later `"3.3"`. The result format stays `"1"`.

**Year rows** (decision 10). `Export_kWh` becomes the meter's total
export, and per-source rows are added that sum to it: `PV_Export_kWh`,
`Vehicle_Export_kWh` and `Battery_Export_kWh`. The revenue follows the
same pattern: `Export_Revenue` is the total, beside `PV_Export_Revenue`,
`Vehicle_Export_Revenue` and `Battery_Export_Revenue`. Each store's row
has its origin shares beside it. Without export from storage, `Export_kWh`
and `Export_Revenue` keep today's values. Every place that reads
`Export_kWh` as the PV export (`breos/economics.py:518` is one) moves to
`PV_Export_kWh`. `Netted_At_Meter_kWh` joins the year rows (decision 20).

**PV production and self-consumption.** `PV_Production_kWh` is delivered
PV AC: PV to the load, PV-origin battery discharge to the load and
`PV_AC_Export` (`breos/projection.py:319`), plus PV-origin vehicle
discharge to the load (`:1403`). It does not contain PV-origin energy a
store exports. To keep its meaning, it gains `PV_Origin_Vehicle_AC_Export`
and `PV_Origin_Battery_AC_Export`; self-consumed PV is then
`PV_Production_kWh − PV_Export_kWh − PV-origin export of both stores`,
which equals today's value in a run without storage export.
`Self_Consumption_kWh` itself is built from flows to the load and does
not change.

**Timeseries.** `PV_AC_Export` stays PV only. The per-store export
columns, `Vehicle_AC_Export` and `Battery_AC_Export`, are added beside it.

**Emissions.** Storage export displaces grid energy as PV export does:

```text
(Import_R0 + Away_R0 − Import_From_Grid − Away − B_u) × CI
  + (PV_AC_Export + Vehicle_AC_Export + Battery_AC_Export) × CI_export
```

Without a vehicle, the self-consumed term is PV self-consumption as
defined above, and the export term is the same meter export.

`calculate_co2_projection` (`breos/emissions.py:100-122`, called from
`breos/economics.py:931-936`) takes one export array today and uses it
twice: to subtract export from PV production for the self-consumed term,
and as the displaced export. With storage export these differ, so the
function gets two arrays: the PV export plus the PV-origin export of both
stores, for the self-consumption subtraction; and the meter's total
export, for the displacement. Switching the one call to `PV_Export_kWh`
would drop storage export from the displacement credit; passing
`Export_kWh` would subtract grid-origin export from PV. In the vehicle
path the self-consumed term comes from household imports and does not
read the first array.

With `CI_export = CI`, grid energy that makes the round trip earns nothing
and its losses count against the system, as ADR 0002 A10 intends. With a
different export factor the round trip is credited at one factor and
charged at the other; that is a property of scalar annual factors, and the
docs state it.

**App result** (decision 10). `grid_export_kwh` becomes the meter's total
export, and `pv_export_kwh`, `vehicle_export_kwh` and `battery_export_kwh`
are added beside it and sum to it; without export from storage
`grid_export_kwh` keeps today's value. Only R2 can be in `"v2g"` (G7). For
R2 the `vehicle` block gains the exported energy with its origin shares and
the export revenue, per year and discounted. The battery's export, its
origin shares and its revenue are reported with the system's results.
`provenance.vehicle` and `provenance.smart_charging` record the new keys,
the margin tables of G2, and the vehicle's cap at `T` when
`charge_periods` is unset. No field is renamed or removed, so the result
format version does not change.

### G5. Regulation: what the model expresses

Decided: BREOS models energy and the prices the user gives. It encodes no
legal option and bundles no export price.

| Rule | In a study |
|---|---|
| A market value or contract price for energy exported from storage | `[export].prices` |
| EEG market premium on stored energy (demarcation or flat-rate option, §19(3b), (3c)) | For a study in direct marketing only: part of `[export].prices`, blended by the study from the reported origin shares; not modelled as a rule. In the literal text these options do not carry the fixed feed-in tariff. Pricing by origin is a roadmap item |
| The 500 kWh per kW annual limit of the flat-rate option | Not modelled; a study checks it from the year rows (site export per kW of PV) |
| Network charges and levies relieved on grid energy fed back (Germany) | Not modelled; the docs say German grid arbitrage is shown without it. Roadmap item |
| Time-variable network charges (§14a Modul 3) | A custom schedule, as today |
| Electricity tax on energy fed back | Not modelled; part of the prices the user states |
| The second meter of the demarcation option, registration | `v2g_cost` for the vehicle (G6, G7); none for the home battery |
| Portuguese surplus sale of PV-origin stored energy (market agent, or the OMIE-based last-resort formula) | `[export].prices`, as the study's stated price |
| Portuguese grid-origin export | No defined price; a study that prices it states its own assumption |
| Market services, operator control, feed-in limits | Out of scope (G1); a site connection limit is #520 |

The other options were to bundle presets for the German options, which
would need the determination's annexes and would be out of date at the
next amendment, and to refuse export from storage for a Portuguese tariff
schedule, which would let the schedule decide what a study may assume.
Neither is taken: export from storage is accepted on any tariff (decision
6). The docs carry the [Regulatory setting](#regulatory-setting) with its
"not verified" marks and the Portuguese conclusion.

### G6. Wear and economics

**Wear.** Nothing is added to either degradation model. The vehicle's
lifecycle already runs on the real on-board state of charge (ADR 0005 V9),
and the stationary battery's on its own state of charge, so export cycles
enter cycle ageing, a lower average state of charge enters calendar
ageing, and both move the day each pack reaches its replacement threshold.
Replacement follows the existing rules, and vehicle wear is valued as V10
values it, `W_{a−b} = P_a − P_b + H_b − H_a`, from each household's own
swap dates. The options were a price per kWh exported inside the dispatch
rule, which misses calendar ageing and replacement timing, and a limit on
exported energy per day or per year, as a warranty might set; neither is
taken (decision 8). An annual export energy limit is a roadmap item.

The dispatch rule does not see wear: it exports whenever G2 allows. A
period whose margin is positive before wear and negative after it is
therefore used, and the comparison reports the result. With
`reference_mode = "v2h"`, `W_{2−1}` is the wear V2G adds, and the result
gives it per kWh exported beside the margin table, so the two can be read
together. For the home battery, the extra wear shows as earlier
replacements and their cost in the system's cash flows; a study compares
a run with battery `export_periods` against the same run without them.

**Households.**

- **R0** is unchanged: no system, uncontrolled charging, no export.
- **R1.** The default reference for `"v2g"` is one step down, `"v2h"`,
  which continues decision 19 of ADR 0005: V2G → V2H → V1G → uncontrolled
  → none. R1 keeps `charge_periods`, `discharge_periods` and
  `v2h_min_soc` and drops the vehicle's export keys. `"v1g"`,
  `"uncontrolled"` and `"none"` stay valid references; `"v2g"` is not
  one.
- **R2** is the study, in `"v2g"`.
- **The home battery.** R1 and R2 share the configured system, so the
  battery's `[smart_charging]` keys, its export included, are the same in
  both, and by GQ3 its flows are too. Battery export therefore cancels
  out of the vehicle benefit and sits in the system NPV.

**Costs** (decision 8). `charger_cost` keeps its meaning, the installed
premium of the bidirectional charger over the reference charger R0 owns.
With R1 in `"v2h"`, R1 owns that bidirectional charger too, so subtracting
`charger_cost` from the vehicle benefit would charge V2G for hardware V2H
already needs. A second amount, `v2g_cost`, is what V2G adds over V2H: the
export metering, the registration, any V2G-specific hardware. It is
required with `"v2g"`, with no default; 0 is valid. It is the vehicle's
only export cost. The home battery gets no export cost key: its inverter
already exports PV, and its extra wear is in the existing lifecycle. An
annual cost, such as a meter fee, is a roadmap item.

| Comparison | CAPEX counted |
|---|---|
| System NPV and household-adjusted NPV (R2 against R0) | `charger_cost + v2g_cost` |
| Vehicle benefit, R1 in `"v2h"` | `v2g_cost` |
| Vehicle benefit, R1 in `"v1g"` or `"uncontrolled"` | `charger_cost + v2g_cost` |

No comparison counts either amount twice.

**Vehicle benefit**, R2 against R1, keeps ADR 0005 V8's form: operating
savings, less the CAPEX of the table, less `W_{2−1}`. Its operating
savings gain one part, reported separately: the vehicle export revenue.
The home bill part falls, since R2 buys back what it exported; the parts
show both.

**System NPV** keeps its meaning, the system's cash flows against R0's
bill. It now holds the export revenue of both stores and the buy-back,
and still not the vehicle wear, which is in the household-adjusted NPV.
V2H has the same asymmetry; V2G cycles the pack more, so the docs direct a
V2G study to the household-adjusted NPV and the vehicle benefit.

**Same driving.** The `comparable` flag and `outside_charging_price` are
unchanged. The export bound only ever exports energy that the V2G run's
own remaining charge-period steps can return before the departure (G2);
it does not make V2G's departures as full as V2H's. With a site import
limit a V2G departure can be short where V2H's is not (VG5). Without one,
V2H can still depart fuller, or reach a target V2G misses after a later
drive, because it kept PV that V2G exported (VG6). Any shortfall is
reported in the existing short-departure columns.

**Run time.** As a V2H run: three households in App, paired per trajectory
in Monte Carlo. Battery export adds no household.

### G7. Configuration, refusals and entry points

The layout follows decision 12: one shared `[export]` section for the
price list; each store's periods and floor where its other periods live.

```toml
[export]
prices = { peak = 0.22 }              # required when any store names export_periods

[smart_charging]
mode = "fixed_target"
charge_periods = ["off_peak"]
discharge_periods = ["peak", "standard"]
target_usable_fraction = 0.8
grid_charge_efficiency = 0.95         # DC coupling, as today
export_periods = ["peak"]             # new; optional; fixed_target or discharge_only
export_min_soc = 0.30                 # new; optional; default battery_min_soc

[vehicle]
mode = "v2g"                          # new value
charge_periods = ["super_off_peak"]
discharge_periods = ["peak"]          # optional, as in "v2h"
export_periods = ["peak"]             # required with "v2g"; needs [tariff] and [export]
v2h_min_soc = 0.30
v2g_min_soc = 0.50                    # optional; export never discharges below it
charger_cost = 2500                   # as ADR 0005 V10
v2g_cost = 400                        # required with "v2g"; installed, over V2H; 0 is valid
reference_mode = "v2h"                # the default for "v2g"
```

The values are illustrative user inputs, not sourced prices. The vehicle
here charges in a period the battery does not export in, as the refusals
below require.

- **`[export].prices`** has the shape of `tariff.export_prices`: by
  period, or by month season and period, with `all` as the fallback;
  non-negative; every period any store names in `export_periods` needs a
  price. It joins the money keys that `revalue` can change. It is resolved
  to a per-step price array for pricing (decision 11); a later price
  series (0.10) and #520's limit join this section.
- **`mode = "v2g"`.** The fourth value of the string ADR 0005 V2 left open
  for it; integer 3 in the kernel. `VehicleConfig` gains the same fields.
- **`vehicle.export_periods`** names tariff periods. They must be disjoint
  from `vehicle.charge_periods`, and, when `discharge_periods` is set, lie
  within it, since export follows the house discharge.
- **`v2g_min_soc`** defaults to `v2h_min_soc`.
  `min_soc ≤ v2h_min_soc ≤ v2g_min_soc ≤ max_soc`.
- **`[smart_charging].export_periods`** names tariff periods, disjoint from
  `[smart_charging].charge_periods` and within its `discharge_periods`.
- **`export_min_soc`** defaults to `battery_min_soc`.
  `battery_min_soc ≤ export_min_soc ≤ battery_max_soc`.
- **Refused:**
  - `[export]` without a `[tariff]`, or without any store naming
    `export_periods`; `export_periods` on either store without
    `[export].prices`, or with a period that has no price;
  - `"v2g"` without a `[tariff]`, without `export_periods` or without
    `v2g_cost`;
  - `vehicle.export_periods`, `v2g_min_soc` or `v2g_cost` in any other
    vehicle mode;
  - `reference_mode = "v2g"`;
  - a period in both `vehicle.export_periods` and `vehicle.charge_periods`,
    in both `vehicle.export_periods` and `[smart_charging].charge_periods`,
    or in both `[smart_charging].export_periods` and
    `vehicle.charge_periods` (G2, both stores in one step);
  - `[smart_charging].export_periods` or `export_min_soc` with `mode =
    "daily_persistence"` or `"disabled"`; `export_min_soc` without
    `export_periods`;
  - the removed keys `feed_back_credit_per_kwh` and `vehicle.export_prices`
    never existed in a release and are not accepted;
  - `"v2g"` with the optimizer, with `daily_persistence` or a direct
    daily-target controller, in a community site, and with BLAST in Monte
    Carlo: the refusals every vehicle has today, unchanged. A community member's
    `[smart_charging]` is accepted (amended 2026-12-02: the code never
    refused the whole table). Its `export_periods` and `export_min_soc` were
    refused until 0.9.0 added community battery export (ADR 0006 K5).
- **Warned, not refused:**
  - no positive margin in the vehicle's table of G2, or in the battery's
    when it has both `charge_periods` and `export_periods`;
  - `"v2g"` without `vehicle.charge_periods`: export capped at `T`
    (decision 3), also recorded in `provenance.vehicle`;
  - `"v2g"` with a site import limit (G2, the departure guarantee);
  - `away_charging.price` below the lowest `[export].prices` value
    (decision 7).
- **Entry points.** App and Monte Carlo for the vehicle, as V2H. Battery
  `export_periods` is accepted wherever `[smart_charging]` with
  `fixed_target` or `discharge_only` is accepted today. Monte Carlo gains
  the export and revenue columns in the `vehicle_benefit_…` family, and
  `pv_export_kwh`, `vehicle_export_kwh` and `battery_export_kwh` beside
  `grid_export_kwh`.
- **Default behaviour.** Without `mode = "v2g"` and without battery
  `export_periods`, every existing column and value is unchanged bit for
  bit. The new export columns are zero, the new per-source year rows and
  result fields equal or complete today's totals, and the away-origin
  columns are non-zero only for a vehicle that charges away. The one
  exception is net billing (decision 20): a step with both import and
  export is billed on the net in every run; the goldens are scanned for
  such steps, and any change is listed. App goldens and stored gallery
  results are regenerated for the new columns, the ledger version and
  that change only.
- **Numba.** `_dispatch_vehicle_step` gains the export flag, the count `c`
  and `F_g`, and returns the exported AC. `c` is computed once per run
  from the departure countdown and the period mask, beside
  `_vehicle_charge_ahead`. The DC step and ADR 0004's AC step gain the
  battery export flag, `F_b` and the export price-period mask, and return
  `Battery_AC_Export`. Python and Numba agree bit for bit.

### G8. Validation

**Closure.** `tests/energy_conservation.py` gains the changed identities
of [Energy closure](#energy-closure), asserted at hourly and 15-minute
steps on both backends and both battery couplings, with a vehicle that
drives, charges away and is swapped, and a battery that exports.

**Reference cases** VG1–VG6 below, compared to 1e-9 relative and the exact
landings exactly, as ADR 0005's are; and the home-battery cases VB1–VB5,
whose numbers are computed in the battery's kernel PR by a script beside
the tree, as VG1–VG6 were.

**Invariants, vehicle.**

- GQ1. Without `"v2g"`, every existing column equals 0.8.0 bit for bit
  (App goldens, golden outputs, parity harness).
- GQ2. A `"v2g"` run in which no plugged-in step falls in an export period
  equals the `"v2h"` run of the same configuration bit for bit.
- GQ3. With a vehicle in `"v2g"`, every stationary battery column equals
  the run without the vehicle (ADR 0005 Q2), with or without battery
  export.
- GQ4. No step both charges the vehicle and exports from it; no export
  outside an export period or on a step with stationary grid charging;
  after an export step the pack is at or above `bound_g`.
- GQ5. With no site limit and every target reachable, no departure is
  short (ADR 0005 Q5), and no absence has more unserved driving in `"v2g"`
  than in `"v2h"`.
- GQ6. With no house load and no site limit, the grid charge outside
  charge periods is the same in `"v2g"` as with export switched off: the
  export bound leaves nothing for the mandatory charge to buy back.
- GQ7. The away origin never exceeds the grid origin, and both reconcile
  from the ledger step by step.
- GQ8. Money: `Vehicle_Export_Revenue` and `Battery_Export_Revenue` equal
  their flows times `[export].prices` per step; the per-source export rows
  and revenues sum to `Export_kWh` and `Export_Revenue`; and the parts of
  the vehicle benefit sum to it.
- GQ9. With a site import limit, every short departure in `"v2g"` is in
  the short-departure count and the unserved driving energy; a case built
  so that the house load takes the limit in the charge period has one
  (VG5), and validation warns for `"v2g"` with a site import limit.

**Invariants, home battery.**

- GB1. Without battery `export_periods`, every stationary column equals
  the release before bit for bit, for both couplings and every
  `[smart_charging]` mode.
- GB2. No step both charges the battery and exports from it; no battery
  export outside its export periods; after an export step the battery is
  at or above `F_b`; the house is served before any battery export. On a
  battery export step the battery stores no PV, except, with DC coupling,
  PV the inverter would clip, and then it does not export (decision 19).
- GB3. With DC coupling, PV DC is never curtailed for the battery: on
  every step the PV DC the inverter takes is the same as in the run
  without battery export, and no PV DC is clipped that the run without
  export did not clip. PV AC can differ slightly on an export step,
  because PV and battery DC share one operating point
  (`_combined_conversion`), as with discharge to the load today. PV AC
  plus battery AC never exceeds the inverter AC rating.
- GB4. With AC coupling, `Battery_AC_To_Load + Battery_AC_Export` never
  exceeds the battery inverter's AC rating, and the PV inverter's flows
  are unchanged.
- GB5. Net billing (decision 20). On every step, billed import and billed
  export equal `max(0, import − meter export)` and `max(0, meter export −
  import)`, and `Netted_At_Meter` equals the smaller of the two flows;
  `Netted_At_Meter` is non-zero only on steps with both import and export.
  A case with a vehicle in `"uncontrolled"` arriving in a battery export
  period has such steps, and its bill is lower than the gross booking by
  the netted energy times the difference of the two prices.

**Home-battery cases.** Described here; the numbers come with PR 7.

- **VB1 — DC shared rating.** A DC-coupled battery with PV producing near
  the hybrid inverter's rating in an export period. Expected: PV DC is not
  curtailed (GB3); PV AC moves only by the shared operating point; battery
  export is the rating less PV AC less the battery's AC to the load; with
  PV above the rating, the battery stores the clipped PV and does not
  export; the unclipped surplus is `PV_AC_Export`, not stored. A second
  step on AC coupling with a PV surplus: the battery stores no PV and
  exports at its own rating.
- **VB2 — the export floor.** An AC-coupled battery with `export_min_soc`
  above `battery_min_soc`, over an export period long enough to reach it.
  Expected: export stops exactly at `F_b`; the house is still served below
  `F_b`, down to `battery_min_soc`; with the floor at its default, export
  and house discharge stop at the same level.
- **VB3 — planner refusal.** `mode = "daily_persistence"` with
  `export_periods`, and `"disabled"` with `export_periods`: both refused
  with a message that names the accepted modes. A config test, no
  numbers.
- **VB4 — flat prices, no benefit.** A battery under one import price and
  an `[export].prices` value not above it, first without PV (grid energy
  only, `fixed_target`), then with PV and `[export].prices` equal to the
  tariff's PV export price (`discharge_only`). Expected: the operating
  result with battery export is not better than the same run without
  `export_periods`, and the margin warning fires in the first case.
- **VB5 — order with the vehicle.** A battery and a vehicle in `"v2g"`
  that export in the same period. Expected: the stationary flows equal the
  run without the vehicle (GQ3); the vehicle serves only the house
  remainder the battery left, then exports with its free rating; the meter
  export is the sum of the PV, battery and vehicle exports; and a step
  where the battery exports while the vehicle's mandatory charge runs
  keeps both gross flows in the ledger and is billed on the net (GB5).

**Economic checks.**

- In a case without PV, under one import price and a store's export price
  not above it, the operating savings of R2 against an R1 in `"v2h"` are
  not positive, for any export period; the same holds for a battery with
  export against the same battery without it (VB4).
- A one-day upper bound: on a day of the gallery case, a linear program
  over the same tariff, limits and efficiencies gives the largest export
  margin any dispatch could earn; the rule's margin is at most that. This
  is a test of the rule, not a feature.

**What cannot be validated.** BREOS has no measured data on export from
household storage: no site with a metered bidirectional charger or a
separately metered battery export, and no vehicle pack aged under export
cycles. The validity limits ADR 0005 states for the vehicle (cell ageing
models that are not vehicle packs, no thermal management, a driving
template) apply with more weight, because V2G's result is a margin between
a revenue and a wear cost of similar size. The docs say so beside the
gallery case, a `vehicle_to_grid` example with stored R0, R1 and R2 on a
committed weather file and stated illustrative prices, and a home-battery
export case beside it.

## Energy closure

ADR 0005's identities hold with these changes; each is zero without export
from storage.

1. Load supply: unchanged. `Vehicle_AC_Export` and `Battery_AC_Export`
   are not part of it.
2. Charger, discharging (identity 4): `Vehicle_Discharge_DC −
   Vehicle_Discharge_Loss − Vehicle_Charger_Loss = Vehicle_AC_To_Load +
   Vehicle_AC_Export`.
3. Battery, discharging: the identity that closes the battery's discharge
   through its inverter (DC: the hybrid inverter; AC: the battery
   inverter) gains `Battery_AC_Export` on its output side, beside
   `Battery_AC_To_Load`.
4. Whole site (identity 7): the outputs gain `Vehicle_AC_Export` and
   `Battery_AC_Export`. The meter's export is `PV_AC_Export +
   Vehicle_AC_Export + Battery_AC_Export`, and equals the year row
   `Export_kWh` summed.
5. Origins (identity 10): export removes each store's origins in
   proportion; the export shares are the exported AC times the shares at
   the start of the step, and `Away_Origin_… ≤ Grid_Origin_…` for every
   pair of vehicle columns.
6. Rating (identity 11): `Vehicle_AC_To_Load + Vehicle_AC_Export ≤ P`.
   Battery, DC: PV AC `+ Battery_AC_To_Load + Battery_AC_Export ≤`
   inverter AC rating. Battery, AC: `Battery_AC_To_Load +
   Battery_AC_Export ≤` battery inverter AC rating.
7. New. Export bounds: after a step with `Vehicle_AC_Export > 0`,
   `Vehicle_Energy ≥ max(F_g, T − c × s_ret)`; after a step with
   `Battery_AC_Export > 0`, `Battery_Energy ≥ F_b`; both to the landing
   tolerance.
8. New. Meter netting: `Netted_At_Meter = min(Import_From_Grid,
   PV_AC_Export + Vehicle_AC_Export + Battery_AC_Export)`; billed import
   plus `Netted_At_Meter` equals `Import_From_Grid`, and billed export plus
   `Netted_At_Meter` equals the meter export. The energy identities above
   use the gross flows.

## Reference cases

The vehicle and charger of ADR 0005's cases: 40 000 Wh at full health,
`departure_soc = 0.8` (`T` = 32 000 Wh), `v2h_min_soc = 0.3` (12 000),
battery efficiencies 0.95, a 7400 W charger at 0.95 on the part-load curve,
hourly steps, no stationary battery, no site limit; `s_max` = 6678.5 Wh.
`v2g_min_soc = 0.5` (`F_g` = 20 000). Values are Wh per step. The export
price in these cases is `[export].prices`; none of them uses the removed
feed-back credit.

**VG1 — export within the bound, bought back in the charge period.** No
PV, load 1000, `E` = 30 000 at five steps before departure. The peak
period, at `k` = 5 and 4, is the discharge and the export period; the
off-peak period, at `k` = 3 and 2, is the charge period. `c` = 2 on both
peak steps, so `bound_g = max(20 000, 32 000 − 13 357) = 20 000`.

| `k` | Period | `Vehicle_AC_To_Load` | `Vehicle_AC_Export` | `Vehicle_Discharge_DC` | `Grid_AC_To_Vehicle` | `Vehicle_Energy` |
|---|---|---|---|---|---|---|
| 5 | peak | 1000 | 6400 | 8199.445983 | 0 | 21 800.554017 |
| 4 | peak | 1000 | 610.962096 | 1800.554017 | 0 | 20 000 (exactly) |
| 3 | off-peak | 0 | 0 | 0 | 7400 | 26 678.5 |
| 2 | off-peak | 0 | 0 | 0 | 5885.422167 | 32 000 (exactly) |
| 1 | standard | 0 | 0 | 0 | 0 | 32 000 |

At `k` = 5 the charger runs at full load, case (a) of G2. At `k` = 4 the
bound binds, case (b): the 1800.554017 Wh above it give 1610.962096 Wh of
AC, of which the load takes 1000. R1 in `"v2h"` discharges 1000 to the
load on both peak steps (1134.847722 from the pack each), and buys back
4718.638642 at `k` = 3.

R2 exports 7.010962 kWh and buys back 8.566784 kWh more than R1, so each
kWh bought back returns 0.818389 kWh. At an off-peak import price of 0.12
the break-even export price is 0.146630, before wear:

| Prices | Export revenue | Extra buy-back | R2 against R1 |
|---|---|---|---|
| export 0.22 in the peak, import 0.12 off-peak | 1.542412 | 1.028014 | +0.514398 |
| export 0.10, import 0.12, one price each | 0.701096 | 1.028014 | −0.326918 |

The second row is the flat-price case of G2.

**VG2 — the bound without enough charge-period steps.** Load 1000, no PV.

| Case | `E` | `k` | `c` | `bound_g` | `Vehicle_AC_Export` | `Vehicle_Discharge_DC` | `Vehicle_Energy` |
|---|---|---|---|---|---|---|---|
| One charge-period step ahead | 30 000 | 3 | 1 | 25 321.5 | 3233.370980 | 4678.5 | 25 321.5 (exactly) |
| None ahead, pack above `T` | 34 000 | 2 | 0 | 32 000 | 793.687420 | 2000 | 32 000 (exactly) |
| None ahead, pack below `T` | 30 000 | 2 | 0 | 32 000 | 0 | 0 | 30 000 |

In the third case the load is not served either: with no charge period
ahead, A17 holds the house discharge at `T` as well.

**VG3 — PV in an export period.** PV inverter without a rating at 0.96, PV
DC 5000, load 1000, `E` = 36 000, `k` = 6, `c` = 3, an export step. The
surplus is not stored: `PV_AC_To_Vehicle` 0, `PV_AC_Export` 3800. The
vehicle exports at the charger's full load: `Vehicle_AC_Export` 7400,
`Vehicle_Discharge_DC` 8199.445983, `Vehicle_Energy` 27 800.554017. The
meter's export is 11 200. In `"v2h"` the same step stores the surplus, as
ADR 0005's VH1.

**VG4 — origins.** Step `k` = 5 of VG1, with the 30 000 Wh on board made
of PV origin 15 000, grid origin 9000, of which away origin 3000, and 6000
unattributed.

| Quantity | PV origin | Grid origin | of which away | Unattributed |
|---|---|---|---|---|
| `Vehicle_Discharge_DC` 8199.445983 | 4099.722992 | 2459.833795 | 819.944598 | 1639.889197 |
| `Vehicle_AC_Export` 6400 | 3200 | 1920 | 640 | 1280 |
| `Vehicle_AC_To_Load` 1000 | 500 | 300 | 100 | 200 |
| Energy at the end, 21 800.554017 | 10 900.277008 | 6540.166205 | 2180.055402 | 4360.110803 |

The home-grid-origin export is 1920 − 640 = 1280 Wh. It is reported and
carries no money of its own (decision 4).

**Wear.** ADR 0005's VH7 applies unchanged, with R1 in `"v2h"`.

**VG5 — a site import limit makes a departure short.** VG1 with
`grid_import_limit_w` = 5000 and a load of 3000 in both charge-period
steps (`k` = 3 and 2); the load is 1000 at `k` = 5, 4 and 1, as in VG1.
The charger stores at most 4523.841205 from 5000 W in one hour. BREOS
already caps the vehicle's `s_max` at the site limit, so `s_ret` = `s_max`
= 4523.841205, `bound_h` is 13 904.635181 at `k` = 5 and 18 428.476386 at
`k` = 4, and `bound_g` = 32 000 − 2 × 4523.841205 = 22 952.317591. In the
charge period the house load leaves the charger 2000 W, which stores
1797.305050 a step; at `k` = 1 the mandatory charge has 4000 W.

| `k` | `"v2g"` `Vehicle_AC_Export` | `"v2g"` `Vehicle_Energy` | `"v2h"` `Vehicle_Energy` |
|---|---|---|---|
| 5 | 5369.188669 | 22 952.317591 (exactly `bound_g`) | 28 865.152278 |
| 4 | 0 | 21 817.469868 | 27 730.304556 |
| 3 | 0 | 23 614.774919 | 29 527.609606 |
| 2 | 0 | 25 412.079969 | 31 324.914656 |
| 1 | 0 | 29 031.176117 (site import limit binding, 3619.096148 stored) | 32 000 (exactly; 675.085344 stored) |

The `"v2g"` departure is 2968.823883 short; the `"v2h"` departure reaches
`T`. Expected of the implementation: the shortfall booked in the existing
short-departure columns, and the validation warning raised for `"v2g"`.

**VG6 — a PV period named for export earns less than V2H.** The pack
starts at `T`, 32 000. `charge_periods` is configured, but no
charge-period step is left before the departure, so A17 sets the
discharge floor at `T` in both modes; the `"v2h"` pack may still store PV
above `T`. Two export steps with a PV surplus of 3000 AC (the load
is covered), then two evening steps with a load of 2000 and no export
period. Export price 0.05,
evening import price 0.30.

| Mode | Export steps | Evening steps | Export | Evening import | Net |
|---|---|---|---|---|---|
| `"v2g"` | surplus exported; pack at `T`, no vehicle export | load imported | 6000 | 4000 | 0.30 − 1.20 = −0.900000 |
| `"v2h"` | surplus stored, 2710.250764 a step, to 37 420.501527 | vehicle serves the load, 2114.115766 DC a step | 0 | 0 | 0 |

`"v2g"` earns 0.900000 less than `"v2h"`. The `"v2h"` pack ends at
32 969.731494, above `T`.

VG5 and VG6 were computed on 2026-11-26 by `vg5_vg6_cases.py`, with the same
helpers. VG1–VG3 were computed on 2026-11-14 with `_dc_ac`, `_dc_for_ac` and the
battery-inverter helpers of `aa6c6ac`, by a script that implements G2's
rule beside the tree (`vg_reference_cases.py`, kept with this draft); it
reproduces VH3's first step, 3320.753657. They are a calculation of the
design, not a test of implemented V2G. The home-battery cases VB1–VB5 are
described in G8 and are computed in PR 7.

## Alternatives considered

- **The vehicle only, the stationary battery keeping C1.** Rejected
  (decision 1): the regulatory case is the same for both stores, and the
  pricing and ledger design serves both.
- **Export as a flag on `"v2h"`.** Rejected: the mode string was left open
  for a fourth value, and the reference household of a V2G study is the
  same household in `"v2h"`, which a flag could not name.
- **Greedy export whenever the guard allows,** as V2H discharges without
  `discharge_periods`. Rejected (G2, decision 3): a sale needs a price the
  user has named for it, and the buy-back would fall in any period.
- **A price threshold or a planner as the rule.** Deferred to 0.10, with a
  per-step price input and a planner export objective (decision 11). The
  battery's planner is refused with export until then (decision 14).
- **The tariff's export price for stored energy.** Rejected as a default
  (G3).
- **One price list per store.** Rejected (decision 12): one meter, one
  price; the stores keep their own periods and floors.
- **Pricing by origin, and PV-first or grid-first origin removal.**
  Rejected for one price list and proportional origins (G3, G4); pricing
  by origin is a roadmap item.
- **A feed-back credit on home-grid-origin export.** Removed (decision 5):
  the German relief is not verified for households and follows a metering
  rule BREOS does not model. Roadmap item.
- **Storage export inside `PV_AC_Export`.** Rejected (G4): PV production,
  self-consumption and the loss waterfall are built from that column.
- **`grid_export_kwh` kept as the PV export.** Rejected (decision 10): the
  name would be wrong once storage exports.
- **A separate away origin by renaming the grid origin.** Rejected (G4):
  it would change released columns.
- **A per-store export power key.** Rejected (decision 9) for a site
  connection limit (#520).
- **Curtailing PV to let a DC-coupled battery export.** Rejected
  (decision 13): PV goes first.
- **Exporting first and serving the house from the grid.** Rejected
  (decision 15): the house is served first, as the wiring does.
- **The vehicle step editing the stationary step.** Rejected (decision
  16), as in ADR 0005 V4.
- **Bundled legal presets.** Rejected (G5).
- **A wear price in the dispatch rule, export cost keys for the battery,
  annual costs and limits.** Rejected for now (G6, decision 8); annual
  cost and annual limit are roadmap items.
- **Market services.** Out of scope (G1).

## Implementation plan and effort

A planning estimate for one developer, without review and platform CI
runs, in the order of decision 2. The vehicle: about 10 working days in
five PRs. The home battery: somewhat more, about 12.5 working days in
five PRs; the DC-coupled shared rating and the stationary invariants
(GB1–GB4, GQ3 with battery export, every `[smart_charging]` mode on both
couplings) are the main cost, since every stationary golden must stay bit
for bit. Net billing at the meter (decision 20) is a medium change of its
own: it touches the priced flows of every run, Monte Carlo included.

| PR | Content | Days |
|---|---|---|
| 1 | `[export]` section, per-step price array, vehicle keys, validation, refusals, warnings, margin table, provenance | 2 |
| 2 | Vehicle kernel step, `c` array, `s_ret`, away origin, ledger 3.2 (vehicle columns), closure, VG1–VG6, parity | 3.5 |
| 3 | Pricing, per-source year rows and result fields, households and `v2g_cost`, App result, emissions, revalue | 2.5 |
| 4 | Monte Carlo columns and paired tests | 1 |
| 5 | Vehicle docs, regulatory notes (Germany, Portugal, origin shares), gallery case, CHANGELOG | 1.5 |
| 6 | Battery keys in `[smart_charging]`, refusals (planner, disabled, period overlaps with the vehicle), margin warning, provenance | 1.5 |
| 7 | Battery export in the DC step (shared rating, clipped PV only) and the AC step, battery ledger columns, closure, VB1–VB5, GB1–GB4, parity, goldens | 5 |
| 8 | Net billing per step: billed import and export, per-source split of billed export, `Netted_At_Meter` column and year row, scan of existing goldens, GB5 | 2.5 |
| 9 | Battery pricing and year rows, App and Monte Carlo fields, emissions (two export arrays) and self-consumption paths | 2 |
| 10 | Battery docs, export case in the gallery, CHANGELOG | 1.5 |

About 22.5 working days in all. The site connection limit (#520) follows
with its own design record and is not in this estimate.

## Questions resolved

The ten questions of the draft, and the questions the home battery added,
with the answer and the decision that holds it.

1. **The stationary battery (C1).** Lifted: both stores may export in
   named periods (decision 1); built after the vehicle (decision 2).
2. **Export below the departure target without `charge_periods`.** As
   proposed: only energy above `T`, with a warning and a provenance note
   (decision 3).
3. **One price list or prices by origin.** One list for all exported
   energy; origin shares reported, no money; pricing by origin on the
   roadmap (decision 4).
4. **The feed-back credit and the German relief.** No credit; the margin
   has no credit term; the docs say German arbitrage is shown without the
   relief; relief on the roadmap (decision 5).
5. **Portugal.** Accepted on any tariff; the texts were read on
   2026-11-27, and the docs carry the conclusion (decision 6). This
   closes the item to quote DL 93/2025 Arts. 2 and 6.
6. **Away-charged energy exported at home.** Allowed, reported by origin,
   warned when `away_charging.price` is below the lowest export price
   (decision 7).
7. **Costs beyond the one-off `v2g_cost`.** One-off only; annual cost and
   annual export limit on the roadmap (decision 8).
8. **Export power and site export limits.** No per-store key; a site
   connection limit is #520 (decision 9).
9. **`grid_export_kwh` in the App result.** The meter's total, with
   per-source fields that sum to it; same pattern in year rows and
   timeseries (decision 10).
10. **Release.** 0.9.0 on period tariffs; dynamic prices, demand response
    and a planner export objective in 0.10 (decision 11).
11. **Home battery: where its keys live.** One shared `[export]` price
    list; the battery's `export_periods` and `export_min_soc` in
    `[smart_charging]` (decision 12).
12. **Home battery: DC coupling.** Both couplings export; DC export takes
    the inverter rating PV leaves; PV DC never curtailed (decision 13).
13. **Home battery: the planner.** Refused with `daily_persistence`;
    allowed with `fixed_target` and `discharge_only` (decision 14).
14. **Home battery: the floor.** House first, then export down to
    `export_min_soc`, default and minimum `battery_min_soc`; the
    `fixed_target` target is not a reserve (decision 15).
15. **Both stores in one step.** Stationary step first, then the vehicle;
    the vehicle never edits the stationary step (decision 16).
16. **Home battery: costs and warning.** No export cost key (decision 8);
    the same margin warning as the vehicle (decision 17).
17. **What origin shares mean.** A docs note: computed, proportional,
    measurable only with separate meters, legal only where a rule defines
    them (decision 18).
18. **Home battery: PV on an export step.** As the vehicle: no PV stored,
    except PV a hybrid inverter would clip (decision 19).
19. **A vehicle charging from the grid while another source exports.**
    The ledger keeps gross flows; the bill uses the meter's net per step,
    and the netted energy is reported; the period refusal stays for
    dispatch (decision 20).

## Decisions

Decided 2026-11-27 by the maintainer. The body sections follow them.

ADR 0006 K5 records the later 0.9.0 decision to support stationary battery
export for energy community participants with PV.

1. **Scope** (G1). Both the vehicle and the home battery may export; this
   record lifts ADR 0004 C1 for the export periods the user names. Energy
   arbitrage in named tariff periods only; market services, dynamic
   prices and community sites out. Reason: the rules read treat both
   stores alike, and one design serves both.
2. **Order of work** (G1, plan). One record; vehicle first, then the home
   battery, then the site connection limit (#520); all in 0.9.0. Reason:
   the vehicle design is the base the battery reuses.
3. **Vehicle without `charge_periods`** (G2). Export only above `T`;
   validation warns; `provenance.vehicle` records that export is capped
   at `T` because `charge_periods` is unset. Reason: a sale needs a named
   buy-back price.
4. **One price list** (G3). One list for all energy exported from
   storage; origin shares (PV, grid, away) reported, carrying no money.
   Pricing by origin is a roadmap item. Reason: the legal split comes from
   metering formulas, not from model origins.
5. **No feed-back credit** (G3). `feed_back_credit_per_kwh` and
   `Vehicle_Feed_Back_Credit` removed; margin is `export_price × η_rt −
   import_price`; the docs say German grid arbitrage is shown without the
   relief; relief is a roadmap item. Reason: its application to households
   is not verified.
6. **Portugal** (Regulatory setting, G5). Accepted on any tariff; the docs
   say PV-origin export can take the self-consumption surplus price, and
   grid-origin export has no defined price. Reason: the texts read on
   2026-11-27 give that frame.
7. **Away-charged energy** (G2, G4). Allowed, reported by origin, warned
   when `away_charging.price` is below the lowest export price. Reason:
   the pack does not know where its energy came from; the warning shows
   the arbitrage.
8. **Costs** (G6). The vehicle keeps the one-off `v2g_cost` only; the home
   battery gets no export cost key. Annual cost and annual export energy
   limit are roadmap items. Reason: no sourced values; the battery's
   inverter already exports and its wear is in the lifecycle.
9. **Export power** (G2). No per-store export power key; a site grid
   connection limit in kVA for import and export, shared by PV, battery
   and vehicle with PV curtailed last, is #520, after this record. Reason:
   the limit is a site property and touches every path.
10. **Results** (G4). `grid_export_kwh` and `Export_kWh` become the
    meter's total; `pv_export_kwh`, `vehicle_export_kwh`,
    `battery_export_kwh` and the per-source year rows sum to it;
    `PV_AC_Export` stays PV only, with per-store timeseries columns beside
    it; no rename or removal, so the result format stays `"1"`. Reason:
    the name stays true and every source is visible.
11. **Release** (G1, G3). 0.9.0 on period tariffs; dynamic prices,
    per-step price series, demand response and the planner's export
    objective in 0.10, before 1.0.0. Period prices resolve to a per-step
    array in the build. Reason: a later price series then needs no new
    pricing code; dispatch on dynamic prices stays new work in 0.10.
12. **Configuration layout** (G7). One shared `[export]` section with
    `prices`; the vehicle keeps `mode = "v2g"`, `export_periods`,
    `v2g_min_soc` and `v2g_cost` under `[vehicle]`; the home battery gets
    `export_periods` and `export_min_soc` in `[smart_charging]`.
    Reason: one list prices all export from storage, while PV keeps
    `tariff.export_prices` (G3); each store's periods stay with its other
    periods.
13. **DC coupling** (G2). Both couplings export. DC: PV first, battery
    export capped by the inverter AC rating less PV's AC output that step,
    PV DC never curtailed for the battery; the shared operating point
    moves PV's AC efficiency slightly, as discharge to the load does
    today. AC: the battery inverter's rating limits it. Reason: PV energy
    is never given up for battery export.
14. **Planner** (G2, G7). Battery `export_periods` refused with
    `daily_persistence`, allowed with `fixed_target` and
    `discharge_only`; the vehicle planner stays refused. Reason: the
    planner's objective has no export term until 0.10.
15. **Home battery in an export step** (G2). House first, then export down
    to `export_min_soc` (default `battery_min_soc`, not below it); the
    `fixed_target` target is a charging goal, not a reserve; no
    export-first rule. Reason: the wiring serves the house first.
16. **Both stores in one step** (G2). Stationary step first (house, then
    export), then the vehicle (house remainder, then export with its free
    charger rating); the vehicle never edits the stationary step; no
    vehicle export beside stationary grid charging. Reason: keeps ADR
    0005's stationary guarantee.
17. **Home-battery loss warning** (G2, G7). The vehicle's margin warning,
    for a battery with both `charge_periods` and `export_periods`. Reason:
    the same loss is possible.
18. **Origin shares in the docs** (G4). Computed from the step's flows,
    proportional mixing, measurable only with separate meters, legally
    defined only where a rule says how; a single-meter house cannot
    observe them. Reason: a study must not read them as metered or legal
    quantities.
19. **Battery PV on an export step** (G2). As for the vehicle: on a
    battery export step the battery stores only PV the hybrid inverter
    would clip (DC coupling, when export room is zero anyway) and no PV
    with AC coupling; the unclipped surplus is `PV_AC_Export`. Results
    change only in runs with `export_periods`. Reason: otherwise a small
    PV surplus blocks a full export, the battery flips between charging
    and exporting inside a period, and PV sold at the PV price can be
    stored and resold at the storage price.
20. **Billing on the meter's net per step** (G2, G4). The ledger keeps
    the gross store flows (ADR 0005 V4 holds); the bill prices
    `max(0, import − export)` as import and `max(0, export − import)` as
    export, each at the step's price, and reports `Netted_At_Meter`
    (`Netted_At_Meter_kWh` in year rows). The refusal of a period in both
    `[smart_charging].export_periods` and `vehicle.charge_periods` stays,
    for dispatch, not for money. Reason: a vehicle can charge from the
    grid while another source exports (mandatory charge, `"uncontrolled"`
    arrival), which no period refusal can catch, and the meter records
    the net flow of each interval. Netting applies to every run, with or
    without export from storage (maintainer, 2026-11-27): the better model
    over unchanged released numbers. The build first scans the goldens for
    steps with both directions and lists any bill change in the CHANGELOG
    as a fix. Billed export is reduced across PV, battery and vehicle in
    proportion to their shares of the meter export.

## Roadmap items from this record

- Pricing by origin, for the German market premium on stored PV (likely
  the flat-rate cap of §19(3c)), after MiSpeL annexes 1 and 2 are read.
- German network-charge and levy relief on grid energy fed back
  (§118(6) EnWG, §21 EnFG), with a check of ADR 0005's statement on
  charging points.
- An annual export cost, such as a meter fee.
- An annual export energy limit, as a warranty might set.
- 0.10: dynamic prices and per-step price series, demand response, and
  the planner's export objective.

## Consequences

- A household can be studied with a vehicle, a home battery or both that
  sell energy to the grid in tariff periods. The vehicle is compared
  against the same household with V2H, with the export revenue, the
  buy-back, the charger and metering cost and the extra pack wear reported
  apart; the battery's export shows in the system's results and is
  compared by a run without its export periods.
- ADR 0004 C1 no longer holds in the battery's export periods. Outside
  them the stationary battery still never exports, and its dispatch still
  does not change when a vehicle is added.
- A DC-coupled battery exports only with the inverter rating PV leaves;
  PV DC is never curtailed for it, and PV AC moves only by the shared
  operating point. On an export step neither store keeps PV surplus,
  except clipped PV in a DC-coupled battery.
- The bill nets import and export at the meter per step; the ledger keeps
  the gross flows and reports the netted energy.
- Runs without export from storage keep every existing value bit for bit;
  the ledger becomes `"3.2"` and the result format stays `"1"`.
  `Export_kWh` and `grid_export_kwh` become the meter's total, with
  per-source parts.
- Every export price is the user's, in one `[export]` list. BREOS states
  which German and Portuguese rules it read, which points it could not
  verify, and that German grid arbitrage is shown without network-charge
  relief.
- Export on hourly prices, market services, a planner with export, a site
  export limit (#520, next), annual export costs and limits, pricing by
  origin, and export in a community stay outside this record.
