# HierarchicalCovidBehaviour

Code companion to the behavioural-ensemble chapter. It fits a roster of behavioural SIPHR
variants to national hospital occupancy, combines their forecasts, scores the combination,
and writes the data behind every figure in the chapter.

## Running it

```bash
julia +1.12.7 --project=. -e 'using Pkg; Pkg.instantiate()'

julia --project=. pipeline/infer.jl                  # fit everything
julia --project=. pipeline/forecast.jl               # score it
julia --project=. -t auto pipeline/attribute.jl      # explain it
julia --project=. -t auto pipeline/peaks.jl          # peak height/turn
julia --project=. pipeline/export.jl                 # figure data and headline.csv
julia --project=. pipeline/export.jl --publish       # mirror into the thesis tree
julia --project=. -e 'using Pkg; Pkg.test()'         # tests
```

Julia is pinned to 1.12.7 in `Project.toml`, and cache keys and noise seeds use `Base.hash`, which
is not stable across Julia versions: under another version every fit is silently refitted.

Run `peaks.jl` before `export.jl`: an export without it fills the peak columns of the skill table
with zeros rather than failing. Each stage takes the same two optional arguments: `--smoke` for a tiny run that proves the
machinery works, and a trailing list of countries. Run them in order and with the *same*
arguments — later stages load exactly what earlier ones wrote and stop, naming the stage to
run, if it is not there.

```bash
julia --project=. pipeline/infer.jl --smoke Belgium
julia --project=. pipeline/forecast.jl --smoke Belgium
```

`setup.toml` fits three countries by default; `export.jl` with no countries exports all twelve in
`figures.toml`'s `country_order`, skipping those whose stages have not run.

Fits are content-addressed, so every stage is resumable and re-running one costs nothing.

## Data

To build the required csv's in `data/`, download the three sources into `data/generate/sources/` (git-ignored) and run the generator:

| source | file(s) | goes in `data/generate/sources/` |
|---|---|---|
| [COVID-19 Data Hub](https://covid19datahub.io/articles/data.html), hospital occupancy and population, as a SQLite database (table `timeseries` and `location`) | `latest.db` | `covid19datahub/latest.db` |
| [Google COVID-19 Community Mobility Reports](https://www.google.com/covid19/mobility/), per-country files for 2020 and 2021 | `{2020,2021}_{BE,NL,LU,FR,PT,SE,EE,IT,IL,PE,AU,CA}_Region_Mobility_Report.csv` | `google-mobility/` |
| [Oxford COVID-19 Government Response Tracker](https://github.com/OxCGRT/covid-policy-dataset), stringency index | `data/OxCGRT_compact_national_v1.csv` | `oxcgrt/OxCGRT_compact_national_v1.csv` |

```bash
julia +1.12.7 --project=data/generate -e 'using Pkg; Pkg.instantiate()'
julia +1.12.7 --project=data/generate data/generate/generate.jl
```

`generate.jl` has its own environment, since the pipeline does not need SQLite. It writes
`data/<country>.csv`; its header says how the mobility index is built and how gaps are filled.

## Where things are

| path | what |
|---|---|
| `setup/values.toml` | every model parameter: a pinned `value` or a fitted `prior` |
| `setup/setup.toml` | the roster, countries, windows, origins, weighting and budget |
| `src/` |  model, inference, forecasting, attribution |
| `src/constants.jl` | global numbers |
| `pipeline/` | the stages to perform an experiment|
| `data/` | one CSV per country: `date, hosp, mobility, stringency, population` |
| `data/generate/` | the script that builds those CSVs from the raw sources |
| `test/` | `@testitem` suite, run by `Pkg.test()` |

## Changing something

- **A parameter's value or prior** — `setup/values.toml`. Cached fits re-key themselves.
- **The roster, the windows, the weighting, the budget** — `setup/setup.toml`.
- **A new behavioural mechanism** — one `behaviour(::Val{:name}, ...)` method in
  `src/curves.jl`, then a `[[member]]` entry. Nothing downstream changes.
- **A new weighting strategy** — one `WeightingRule` subtype and one `member_weights` method
  in `src/forecast.jl`, then name it in `setup.toml`.
