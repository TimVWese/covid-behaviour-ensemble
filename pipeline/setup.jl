# The experiment. Every number here is read from `setup/*.toml`

using HierarchicalCovidBehaviour
using HierarchicalCovidBehaviour: driver_index, quantile_column, band_frame, add_reduction!,
                                  country_name,
                                  reduction_band, within_weights, mixture, combine,
                                  opening_mixture, members_in, mask_of,
                                  normalised_shares, n_free, free_names, normalise, share,
                                  BOOTSTRAP_DRAWS, BOOTSTRAP_LEVEL, START_DATE, simulator,
                                  distributions
using Dates, DataFrames, CSV, TOML
using Statistics: mean, median
using Distributions: Gamma, Beta, Normal, LogNormal, truncated
using StableRNGs: StableRNG

const SETUP_DIR = normpath(joinpath(@__DIR__, "..", "setup"))
const SETUP = TOML.parsefile(joinpath(SETUP_DIR, "setup.toml"))
const VALUES = TOML.parsefile(joinpath(SETUP_DIR, "values.toml"))

const RESULTS = normpath(joinpath(@__DIR__, "..", "results"))
const SMOKE = "--smoke" in ARGS

# ---- priors -----------------------------------------------------------------
"The prior families `values.toml` may name. An unknown one is an error, not a fallback."
function distribution(family::AbstractString, args)
    family == "Gamma" && return Gamma(args...)
    family == "Beta" && return Beta(args...)
    family == "Normal" && return Normal(args...)
    error("unknown prior family \"$family\"; add it to `distribution` if it is intended")
end

"""
    prior(spec) -> Distribution

One prior from its TOML table: a named family with its own arguments, or the `median`/`sigma`
spelling of a LogNormal, truncated to `lower`/`upper` — which is also the box the optimiser
searches.
"""
function prior(spec::AbstractDict)
    base = haskey(spec, "median") ? LogNormal(log(spec["median"]), spec["sigma"]) :
           distribution(spec["prior"], spec["args"])
    haskey(spec, "lower") || haskey(spec, "upper") || return base
    return truncated(base, get(spec, "lower", -Inf), get(spec, "upper", Inf))
end

# ---- members ----------------------------------------------------------------
section(name) = get(VALUES, name, Dict{String,Any}())
exceptions(name) = get(section("override"), name, Dict{String,Any}())

"Specification of every parameter one member needs: backbone, its own curve's, and exceptions."
function parameter_specs(entry, country::AbstractString)
    special = exceptions(entry["name"])
    names = unique(vcat(collect(keys(VALUES["backbone"])), entry["free"], collect(keys(special))))
    specs = Dict{String,Any}()
    for name in names
        spec = get(special, name, get(VALUES["backbone"], name, get(VALUES["curve"], name, nothing)))
        isnothing(spec) && error("$(entry["name"]) needs $name, which values.toml does not define")
        specs[name] = spec
    end
    return specs
end

"""
    member(entry, country) -> Member

Assemble one roster entry for `country`: `R₀` and its own `free` list get priors, everything
else a fixed value. Fitting a pinned parameter, or pinning a fitted one, is an error here rather than
a surprise in the fit.
"""
function member(entry, country::AbstractString)
    specs = parameter_specs(entry, country)
    fitted = vcat("R₀", entry["free"])
    for name in fitted
        haskey(specs[name], "value") &&
            error("$(entry["name"]) fits $name, but values.toml pins it to a value")
    end
    pinned = sort([name for name in keys(specs) if !(name in fitted)])
    for name in pinned
        haskey(specs[name], "value") ||
            error("$(entry["name"]) does not fit $name, but values.toml gives it no value")
    end

    return Member(name = entry["name"],
                  curve = Symbol(entry["curve"]),
                  driver = haskey(entry, "driver") ? [driver_index(Symbol(entry["driver"]))] : Int[],
                  signal = haskey(entry, "signal") ? Symbol(entry["signal"]) : nothing,
                  category = get(entry, "category", "base model"),
                  fixed = (; (Symbol(n) => Float64(specs[n]["value"]) for n in pinned)...),
                  priors = (; (Symbol(n) => prior(specs[n]) for n in fitted)...))
end

"The behavioural members, in roster order."
members(country::AbstractString) = [member(entry, country) for entry in SETUP["member"]]
"The SIPHR model without behaviour, which is also a stacking candidate."
base_model(country::AbstractString) = member(SETUP["base_model"], country)
"Every candidate the weighting sees: the behavioural members, then the base model."
candidates(country::AbstractString) = vcat(members(country), base_model(country))

# ---- windows ----------------------------------------------------------------
const TRAIN_END = SETUP["data"]["train_end"]
const DATA_END = SETUP["data"]["data_end"]
const HORIZONS = SETUP["forecast"]["horizons"]
const HORIZON = first(HORIZONS)
const WEIGHT_WINDOW = SETUP["forecast"]["weight_window"]
const LEVELS = SETUP["forecast"]["quantiles"]
const INTERVALS = SETUP["forecast"]["intervals"]
"Quantile levels bounding the central [`INTERVALS`](@ref): the columns every band carries."
const BAND_LEVELS = sort(round.(vcat([(1 - c) / 2 for c in INTERVALS], [(1 + c) / 2 for c in INTERVALS]);
                               digits = 6))
"Column name of the coverage of central interval `c`: `0.95` becomes `coverage_95`."
coverage_column(c) = Symbol("coverage_", round(Int, 100c))
"Coverage of every central interval in [`INTERVALS`](@ref), under its column name."
coverages(pool, weights, observed) =
    (; (coverage_column(c) => coverage(pool, weights, observed, c) for c in INTERVALS)...)
const NOISE_REPS = SETUP["forecast"]["noise_reps"]
const SEED = SETUP["run"]["seed"]

"""
    reporting_start(country) -> Date

The first day occupancy reaches `reporting_share` of the population, or the first forecast
origin's last training day if that comes first and occupancy is positive on it. Earlier days
are unreported.
"""
function reporting_start(country::AbstractString)
    cap = SETUP["forecast"]["first_origin"] - Day(WEIGHT_WINDOW + 1)
    days = START_DATE:Day(1):DATA_END
    (; hosp, population) = observations(country, days)
    first_day = days[findfirst(>=(SETUP["data"]["reporting_share"] * population), hosp)]
    return first_day > cap && hosp[days .== cap][1] > 0 ? cap : first_day
end

"""
    train_start(country) -> Date

Where `country`'s expanding fit window opens: [`reporting_start`](@ref) minus the whole days
the unmitigated base model, seeded at `i₀` with `R₀` at the mean of its untruncated prior, takes
to reach the occupancy observed that day.
"""
function train_start(country::AbstractString)
    first_day = reporting_start(country)
    (; hosp, population) = observations(country, [first_day])
    model = base_model(country)
    run = START_DATE:Day(1):(START_DATE + Day(365))
    R₀ = mean(only(distributions(model)).untruncated)
    occupancy = simulator(model, country, run, population, last(run))([R₀])
    return first_day - Day(findfirst(>=(only(hosp)), occupancy) - 1)
end

"""
    reported(country, dates) -> (; hosp, dates, population)

[`observations`](@ref) with every day before [`reporting_start`](@ref) set to `NaN`.
"""
function reported(country::AbstractString, dates::AbstractVector{Date})
    data = observations(country, dates)
    unreported = dates .< reporting_start(country)
    return (; data..., hosp = ifelse.(unreported, NaN, data.hosp))
end

stride() = SMOKE ? SETUP["budget"]["smoke"]["stride"] : SETUP["forecast"]["stride"]

"""
    origins(country) -> Vector{Date}

Forecast-issue days on the stride grid whose training window reaches the reporting start and
that have a full shortest horizon ahead of them.
"""
function origins(country::AbstractString)
    opens, step = reporting_start(country), Day(stride())
    days = SETUP["forecast"]["first_origin"]:step:DATA_END
    grid = [origin for origin in days
            if origin - Day(WEIGHT_WINDOW + 1) >= opens &&
               origin + Day(minimum(HORIZONS) - 1) <= DATA_END]
    return SMOKE ? grid[1:min(end, SETUP["budget"]["smoke"]["max_origins"])] : grid
end

"The three windows one origin defines: what the fit sees, what the weights see, what is scored."
function windows(country::AbstractString, origin::Date, horizon::Integer)
    opens = train_start(country)
    return (train = opens:Day(1):(origin - Day(WEIGHT_WINDOW + 1)),
            weight = (origin - Day(WEIGHT_WINDOW)):Day(1):(origin - Day(1)),
            score = origin:Day(1):(origin + Day(horizon - 1)))
end

"Horizons whose score window still ends inside the observed data."
usable_horizons(origin::Date) = [h for h in HORIZONS if origin + Day(h - 1) <= DATA_END]

"What counts as an observed peak: the smoothing, prominence and spacing of its detection."
const PEAK_SMOOTHING = 7        # days, centred mean
const PEAK_PROMINENCE = 0.25    # share of the smoothed maximum
const PEAK_DISTANCE = 60        # days

# ---- budget -----------------------------------------------------------------
"How much compute a fit gets. `--smoke` shrinks every count; nothing else changes."
const BUDGET = let full = SETUP["budget"], small = SETUP["budget"]["smoke"]
    pick(key) = SMOKE ? small[key] : full[key]
    (multistart = pick("multistart"), iterations = pick("iterations"),
     warmup = pick("warmup"), draws = pick("draws"),
     walker_pairs_per_dim = SETUP["inference"]["walker_pairs_per_dim"])
end
const ESS_DAYS = SETUP["inference"]["ess_days"]

# ---- weighting --------------------------------------------------------------
const RULES = Dict(
    "stacking" => Stacking(anchor_days = SETUP["weighting"]["stacking"]["anchor_days"]),
    "uniform" => UniformWeights(anchor_days = SETUP["weighting"]["uniform"]["anchor_days"]))

"The weighting rules scored at every origin, the headline one first."
rules() = [(name, RULES[name])
           for name in vcat(SETUP["weighting"]["rule"], SETUP["weighting"]["arms"])]
const HEADLINE = SETUP["weighting"]["rule"]

# ---- where things go --------------------------------------------------------
"Directory for a run's artefacts, made if it is not there yet."
function output(parts...)
    dir = joinpath(RESULTS, parts...)
    mkpath(dir)
    return dir
end

cache_dir() = output("cache", SMOKE ? "smoke" : "full")
forecast_dir(kind, country) = output("forecasts", SMOKE ? "smoke" : "full", kind, lowercase(country))

"Countries named on the command line, or the ones the setup lists — canonicalised once, here."
const COUNTRIES = let named = filter(a -> !startswith(a, "--"), ARGS)
    country_name.(isempty(named) ? SETUP["run"]["countries"] : named)
end
