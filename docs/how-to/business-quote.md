# Enter a quote for a business

The cost presets are for homes. For a business, take the prices from your offers. This
example has invented prices for 115 kWp of PV and a 100 kWh battery with its own 50 kW
inverter.

| Line of the offer | Amount |
| --- | ---: |
| PV installed, without inverter: 690 EUR/kWp | 79 350 EUR |
| PV inverter, 100 kW: 60 EUR/kW | 6000 EUR |
| Battery cabinet with its inverter: 330 EUR/kWh | 33 000 EUR |
| Battery foundation, switchgear and commissioning | 9000 EUR |

```toml
location = "porto"
pv_module = "Trina_TSM_460NEG9R28"
n_modules = 250
inverter_ac_rating_kw = 100
annual_consumption_kwh = 200000
battery_kwh = 100
battery_coupling = "ac"
battery_inverter_ac_rating_kw = 50
battery_inverter_efficiency = 0.96  # from the data sheet

[costs]
module_cost_per_w = 0               # the price per kWp holds the modules
installation_cost_per_module = 0
other_cost_per_module = 0
installation_cost_per_kwp = 690
inverter_cost_per_kw_simple = 60
storage_cost_per_kwh = 330
battery_inverter_cost_per_kw = 0    # the cabinet's price holds its inverter
installation_cost_battery = 9000    # paid once, not at a replacement
battery_replacement_cost_fixed = 2000
maintenance_cost_per_panel = 0      # the default is for homes
maintenance_cost = 1500             # per year, from a service contract
```

- **Count the battery's inverter once.** A cabinet usually holds it. Set
  `battery_inverter_cost_per_kw` to 0, which says that another price includes it.
  `[terminal_value]` then credits the inverter as part of the battery too.
- **Keep the works apart.** Foundations and switchgear stay when the battery is replaced.
  Inside `storage_cost_per_kwh` they would be paid again at each replacement, and
  `[terminal_value]` would credit them as if they were battery. If your offer gives one
  amount only, set `battery_replacement_cost` and leave `[terminal_value]` out.
- **Use one basis for tax.** A business usually leaves VAT out of every price, the
  electricity prices too.

## Compare sizes

With offers for several sizes, give the price of each size. BREOS then prices any size
between them:

```toml
[costs]
storage_cost_per_kwh = [[50, 420], [100, 330], [400, 260]]
installation_cost_per_kwp = [[50, 800], [115, 690], [300, 600]]
```

[Prices that depend on the size](../getting-started/configuration.md#prices-that-depend-on-the-size)
gives the rules.
