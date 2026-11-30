# Architecture Decision Records

Short records of decisions whose context isn't visible in the code. ADRs
exist to answer "why did you do it this way?" for future readers — the
code shows the *what*. An accepted decision is not rewritten later. An
amendment, or a note in place, marks text that a later decision replaced
or that the implementation does differently.

| ADR | Status |
|---|---|
| [0001: Documentation architecture](0001-docs-architecture.md) | Accepted; updated for 0.7.0 |
| [0002: Tariffs and smart charging](0002-tariffs-and-smart-charging.md) | Accepted, amendments A1–A20; implemented in 0.7.0, A15–A20 in 0.7.1 |
| [0003: Economic basis and currency-neutral results](0003-economic-basis.md) | Accepted, E1–E10; implemented in 0.7.0. E11–E13 Proposed, implemented for 0.7.1. E14 Proposed |
| [0004: AC-coupled batteries](0004-ac-coupled-batteries.md) | Accepted 2026-10-04, amended 2026-10-13; implemented for 0.8.0 |
| [0005: Vehicle-to-home](0005-vehicle-to-home.md) | Accepted 2026-10-24, including implemented interpretations and final amendments; implemented for 0.8.0 |
| [0006: Collective self-consumption](0006-collective-self-consumption.md) | Accepted 2026-10-24; PRs 1–5 implemented for 0.8.0; money interpretations and retention accepted, producer-credit warning and metered-import coverage presentation decided |
| [0007: String topology and electrical checks](0007-string-topology-and-electrical-checks.md) | Accepted; D1–D10 implemented for 0.8.0, including multiple PV inverters with an AC-coupled battery |
| [0008: Shading as an input](0008-shading-input.md) | Accepted 2026-10-12; levels 1 and 2 implemented for 0.8.0; series input deferred |
| [0009: Module electrical layout](0009-module-electrical-layout.md) | Accepted 2026-10-13; M1, M2, M3 and M6 implemented for 0.8.0 |
| [0010: Export to the grid from the vehicle and the home battery](0010-vehicle-to-grid.md) | Accepted 2026-11-27; being implemented for 0.9.0 |
| [0011: Site grid connection limits](0011-site-grid-connection-limit.md) | Proposed for 0.9.0 |
