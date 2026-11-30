# One flat CSV per country, `data/<country>.csv`, with columns
# `date, hosp, mobility, stringency, population`.

const DATA_DIR = normpath(joinpath(@__DIR__, "..", "data"))

"Days since [`START_DATE`](@ref) — the ODE's time coordinate."
date_to_t(date::Date) = Float64(Dates.value(date - START_DATE))

country_path(country::AbstractString) = joinpath(DATA_DIR, lowercase(country) * ".csv")

"""
    country_name(name) -> String

The one spelling of a country used everywhere after this point. User input passes through
here exactly once, at the edge; a country with no data file is an error here rather than an
empty series somewhere downstream.
"""
function country_name(name::AbstractString)
    canonical = titlecase(strip(name))
    isfile(country_path(canonical)) ||
        throw(ArgumentError("no data file for \"$name\"; expected $(country_path(canonical))"))
    return canonical
end

const TABLES = Dict{String,DataFrame}()
const TABLE_LOCK = ReentrantLock()

# Memoised: a curve is rebuilt for every solver evaluator, the CSV behind it is not.
function country_table(country::AbstractString)
    lock(TABLE_LOCK) do
        get!(() -> CSV.read(country_path(country), DataFrame), TABLES, country)
    end
end

"""
    observations(country, dates) -> (; hosp, dates, population)

Daily hospital occupancy for `country` over `dates`, with the population it is measured
against. A window the CSV does not fully cover is an error, not a short series.
"""
function observations(country::AbstractString, dates::AbstractVector{Date})
    df = country_table(country)
    row_of = Dict(Date.(df.date) .=> eachindex(df.date))
    uncovered = filter(d -> !haskey(row_of, d), dates)
    isempty(uncovered) ||
        throw(ArgumentError("$country has no observation on $(first(uncovered))"))
    rows = [row_of[d] for d in dates]
    return (hosp = Float64.(df.hosp[rows]), dates = collect(dates),
            population = Float64(first(df.population)))
end

"""
    signal(country, name) -> (; dates, values)

The `name` column (`:mobility`, `:stringency`) of `country`'s table, already scaled to `[0, 1]`.
"""
function signal(country::AbstractString, name::Symbol)
    df = country_table(country)
    hasproperty(df, name) || throw(ArgumentError("$country has no $name column"))
    return (dates = Date.(df.date), values = Float64.(coalesce.(df[!, name], 0.0)))
end
