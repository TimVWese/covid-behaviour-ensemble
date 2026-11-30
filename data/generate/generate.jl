using CSV
using DataFrames
using Dates
using DBInterface
using Printf
using SQLite

const SOURCES = joinpath(@__DIR__, "sources")
const DATAHUB_DB = joinpath(SOURCES, "covid19datahub", "latest.db")
const MOBILITY_DIR = joinpath(SOURCES, "google-mobility")
const OXCGRT_FILE = joinpath(SOURCES, "oxcgrt", "OxCGRT_compact_national_v1.csv")
const OUT_DIR = normpath(joinpath(@__DIR__, ".."))

const START_DATE = Date(2020, 1, 1)
const END_DATE = Date(2021, 3, 1)
const DATES = collect(START_DATE:Day(1):END_DATE)
const MAX_GAP = 28

# `iso2` names the Google mobility files; `iso3` is the Data Hub `iso_alpha_3` and the OxCGRT
# `CountryCode`.
const COUNTRIES = [
    (name = "belgium",     iso2 = "BE", iso3 = "BEL"),
    (name = "netherlands", iso2 = "NL", iso3 = "NLD"),
    (name = "luxembourg",  iso2 = "LU", iso3 = "LUX"),
    (name = "france",      iso2 = "FR", iso3 = "FRA"),
    (name = "portugal",    iso2 = "PT", iso3 = "PRT"),
    (name = "sweden",      iso2 = "SE", iso3 = "SWE"),
    (name = "estonia",     iso2 = "EE", iso3 = "EST"),
    (name = "italy",       iso2 = "IT", iso3 = "ITA"),
    (name = "israel",      iso2 = "IL", iso3 = "ISR"),
    (name = "peru",        iso2 = "PE", iso3 = "PER"),
    (name = "australia",   iso2 = "AU", iso3 = "AUS"),
    (name = "canada",      iso2 = "CA", iso3 = "CAN"),
]

const CONTACT_CATEGORIES = ["retail_and_recreation", "grocery_and_pharmacy",
                            "transit_stations", "workplaces"]

"""
    fill_gaps(v, label) -> Vector{Float64}

Resolve the `missing` entries of `v` (aligned to `DATES`) by the policy at the top of this file.
`label` names the country and column in error messages.
"""
function fill_gaps(v::AbstractVector, label::AbstractString)
    n = length(v)
    obs = findall(!ismissing, v)
    isempty(obs) && error("$label: no observations in $START_DATE → $END_DATE")
    first_obs, last_obs = first(obs), last(obs)

    last_obs < n && error("$label: series ends $(DATES[last_obs]), leaving $(n - last_obs) " *
                          "trailing day(s) missing up to $END_DATE")

    run_start = 0
    for i in (first_obs + 1):last_obs
        if ismissing(v[i])
            run_start == 0 && (run_start = i)
        elseif run_start != 0
            len = i - run_start
            len >= MAX_GAP && error("$label: $len consecutive missing days from " *
                                    "$(DATES[run_start]) to $(DATES[i - 1]) (limit is $(MAX_GAP - 1))")
            run_start = 0
        end
    end

    out = zeros(Float64, n)
    out[first_obs] = v[first_obs]
    prev = first_obs
    for i in (first_obs + 1):n
        ismissing(v[i]) && continue
        gap = i - prev
        for k in 1:gap
            out[prev + k] = v[prev] + (v[i] - v[prev]) * k / gap
        end
        prev = i
    end
    return out
end

"""
    align(df, valcol) -> Vector{Union{Missing,Float64}}

Project `df` (columns `:date` and `valcol`) onto `DATES`; days absent from `df` become `missing`.
"""
function align(df::DataFrame, valcol::Symbol)
    lookup = Dict{Date,Union{Missing,Float64}}()
    for r in eachrow(df)
        lookup[r.date] = ismissing(r[valcol]) ? missing : Float64(r[valcol])
    end
    return [get(lookup, d, missing) for d in DATES]
end

function load_population(db, iso3)
    query = """
        SELECT population FROM location
        WHERE iso_alpha_3 = ? AND administrative_area_level = 1
    """
    df = DBInterface.execute(db, query, [iso3]) |> DataFrame
    (isempty(df) || ismissing(df.population[1])) && error("No Data Hub population for $iso3")
    return Int(df.population[1])
end

function load_hosp(db, iso3)
    query = """
        SELECT t.date, t.hosp
        FROM timeseries t JOIN location l ON t.id = l.id
        WHERE l.iso_alpha_3 = ? AND l.administrative_area_level = 1
          AND t.date BETWEEN ? AND ?
        ORDER BY t.date ASC
    """
    df = DBInterface.execute(db, query, [iso3, string(START_DATE), string(END_DATE)]) |> DataFrame
    isempty(df) && error("No Data Hub rows for $iso3 in $START_DATE → $END_DATE")
    df.date = Date.(df.date)
    return align(df, :hosp)
end

isblank(x) = ismissing(x) || x == ""

function load_mobility(iso2)
    cols = ["date", "sub_region_1", "sub_region_2", "metro_area",
            [c * "_percent_change_from_baseline" for c in CONTACT_CATEGORIES]...]
    frames = DataFrame[]
    for year in (2020, 2021)
        path = joinpath(MOBILITY_DIR, "$(year)_$(iso2)_Region_Mobility_Report.csv")
        isfile(path) || error("Missing Google mobility file: $path")
        df = CSV.read(path, DataFrame; select = cols)
        # National rows carry no sub-region or metropolitan-area subdivision.
        push!(frames, df[isblank.(df.sub_region_1) .& isblank.(df.sub_region_2) .&
                         isblank.(df.metro_area), :])
    end
    df = vcat(frames...; cols = :union)
    df.date = Date.(string.(df.date))

    vals = [Float64.(coalesce.(df[!, c * "_percent_change_from_baseline"], NaN))
            for c in CONTACT_CATEGORIES]
    m = reduce(+, vals) ./ length(vals)
    r = (1 .- max.(0.0, .-m) ./ 100) .^ 2
    out = DataFrame(date = df.date, mobility = [isnan(x) ? missing : 1 - x for x in r])
    return align(out, :mobility)
end

"""
    read_oxcgrt() -> DataFrame

National-total OxCGRT rows over the grid as `:CountryCode`, `:date`, `:stringency`. The compact
national file covers every country at about 1.2M rows, so it is read once and shared.
"""
function read_oxcgrt()
    isfile(OXCGRT_FILE) || error("Missing OxCGRT file: $OXCGRT_FILE")
    df = CSV.read(OXCGRT_FILE, DataFrame;
                  select = ["CountryCode", "Jurisdiction", "Date", "StringencyIndex_Average"])
    df = df[df.Jurisdiction .== "NAT_TOTAL", :]
    df.date = Date.(string.(df.Date), dateformat"yyyymmdd")
    df = df[START_DATE .<= df.date .<= END_DATE, :]
    rename!(df, :StringencyIndex_Average => :stringency)
    df[!, :stringency] = Float64.(df.stringency) ./ 100.0
    return df[!, [:CountryCode, :date, :stringency]]
end

function load_stringency(oxcgrt, iso3)
    df = oxcgrt[oxcgrt.CountryCode .== iso3, :]
    isempty(df) && error("No OxCGRT rows for $iso3")
    return align(df, :stringency)
end

function build_panels()
    isfile(DATAHUB_DB) || error("Missing Data Hub database: $DATAHUB_DB")
    db = SQLite.DB(DATAHUB_DB)
    oxcgrt = read_oxcgrt()
    mkpath(OUT_DIR)

    for c in COUNTRIES
        raw = (hosp       = load_hosp(db, c.iso3),
               mobility   = load_mobility(c.iso2),
               stringency = load_stringency(oxcgrt, c.iso3))

        out = DataFrame(date = DATES)
        for (col, v) in pairs(raw)
            out[!, col] = fill_gaps(v, "$(c.name)/$(col)")
        end
        out.population .= load_population(db, c.iso3)

        CSV.write(joinpath(OUT_DIR, "$(c.name).csv"), out)

        n_filled = map(v -> count(ismissing, v), values(raw))
        @printf("%-12s %d rows  pop %.2fM  missing days filled: hosp %d, mobility %d, stringency %d\n",
                c.name, nrow(out), out.population[1] / 1e6, n_filled...)
    end
    println("\nWrote $(length(COUNTRIES)) panels to $OUT_DIR")
end

build_panels()
