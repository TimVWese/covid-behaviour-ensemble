# Stage 2: forecast, weight and score the fits stage 1 wrote. No sampling, only a
# re-solve over each horizon and the weighting arithmetic.
#
#   julia --project=. pipeline/forecast.jl [--smoke] [Country ...]

include(joinpath(@__DIR__, "setup.jl"))
using HierarchicalCovidBehaviour: parameter_draws, REDUCTION_BAND
using Statistics: quantile

load(m, country, window) = load_fit(m, country, window;
                                    budget = BUDGET, ess_days = ESS_DAYS, seed = SEED,
                                    cache = cache_dir())
draws(post, dates, until) = predictive(post, dates, until; n_draws = BUDGET.draws, warmup = BUDGET.warmup)
equal(pool) = fill(1 / size(pool, 2), size(pool, 2))

"""
    at_origin(country, origin) -> (; pools, labels, dates, observed, weight, horizons, origin)

Everything one origin is scored from, assembled once. Every candidate — the base model among
them — is forecast from the same cutoff, the one that never saw the weight window, and reads
the observed signals up to the day before the origin only. Scoring and attribution both read
this, so they cannot drift apart.
"""
function at_origin(country::AbstractString, origin::Date)
    horizons = usable_horizons(origin)
    w = windows(country, origin, maximum(horizons))
    dates = first(w.train):Day(1):last(w.score)
    (; hosp) = reported(country, dates)

    models = candidates(country)
    pools = [draws(load(m, country, w.train), dates, origin - Day(1)) for m in models]
    return (; pools, labels = [m.name for m in models], dates, observed = hosp,
            weight = w.weight, horizons, origin)
end

"""
    rule_pools(o, rule) -> (; weighting, forecast)

The draws `rule` learns its weights on and forecasts from. A rule with `anchor_days > 0` gets
them anchored on the last training day for weighting and on the day before the origin for
forecasting; any other rule gets `o.pools` for both.
"""
function rule_pools(o, rule)
    n = anchor_days(rule)
    n == 0 && return (weighting = o.pools, forecast = o.pools)
    row(day) = Dates.value(day - first(o.dates)) + 1
    anchored_at(day) = [anchor(pool, o.observed, row(day), n) for pool in o.pools]
    return (weighting = anchored_at(first(o.weight) - Day(1)),
            forecast = anchored_at(o.origin - Day(1)))
end

"Row numbers of `window` inside `dates`, which are contiguous daily and start together."
rows_of(dates, window) = (Dates.value(first(window) - first(dates))+1):(Dates.value(last(window) - first(dates))+1)
noisy(pool, weights, seed) = add_noise(pool, weights, NOISE_REPS, StableRNG(hash(seed)))

"""
Score a weighted pool against the days it forecast. `seed` fixes the observation noise and is
deliberately keyed on the origin and horizon ALONE, so every arm is scored against the same
realisation and the comparison between them is paired.
"""
function score(pool, weights, observed, seed)
    Y, w = noisy(pool, weights, seed)
    summary = band(Y, w, LEVELS)
    return (wis = mean_wis(Y, w, observed, LEVELS),
            mae = mean(abs.(summary.median .- observed)),
            coverage = coverages(Y, w, observed),
            band = summary)
end

"The reference every score is relative to: a random walk from the last day the ensemble saw."
function naive_score(history, observed, seed)
    pool = random_walk(history, length(observed), StableRNG(hash(seed)))
    weights = equal(pool)
    return (wis = mean_wis(pool, weights, observed, LEVELS),
            median = band(pool, weights, LEVELS).median)
end

const SKILL_COLUMNS = (; country = String[], origin = Date[], weighting = String[],
                       horizon = Int[], wis = Float64[], mae = Float64[],
                       (coverage_column(c) => Float64[] for c in INTERVALS)...,
                       wis_naive = Float64[], rwis = Float64[])
const WEIGHT_COLUMNS = (country = String[], origin = Date[], weighting = String[],
                        horizon = Int[], member = String[], weight = Float64[])

"""
    score_origin!(skill, weights, bands, country, origin)

Every scoring cell of one origin — each weighting strategy against each usable horizon —
appended to the three tables. The headline strategy at the headline horizon also contributes
the forecast band the figures draw.
"""
function score_origin!(skill, weight_rows, bands, country::AbstractString, origin::Date)
    o = at_origin(country, origin)
    weight_rows_at = rows_of(o.dates, o.weight)
    history = filter(!isnan, o.observed[1:last(weight_rows_at)])
    drawn = Dict(name => rule_pools(o, rule) for (name, rule) in rules())

    for horizon in o.horizons
        score_window = windows(country, origin, horizon).score
        score_rows = rows_of(o.dates, score_window)
        observed = o.observed[score_rows]
        naive = naive_score(history, observed, (SEED, country, origin, horizon, :naive))

        for (name, rule) in rules()
            weights = member_weights(rule, [p[weight_rows_at, :] for p in drawn[name].weighting],
                                     o.observed[weight_rows_at], LEVELS)
            score_pools = [p[score_rows, :] for p in drawn[name].forecast]
            scored = score(reduce(hcat, score_pools), reduce(vcat, weights), observed,
                           (SEED, country, origin, horizon))

            push!(skill, (; country, origin, weighting = name, horizon, scored.wis, scored.mae,
                          scored.coverage..., wis_naive = naive.wis,
                          rwis = scored.wis / naive.wis))
            shares = normalise([sum(w) for w in weights])
            for (label, share) in zip(o.labels, shares)
                push!(weight_rows, (country, origin, name, horizon, label, share))
            end

            if name == HEADLINE && horizon == HORIZON
                alone = score(last(score_pools), equal(last(score_pools)), observed,
                              (SEED, country, origin, horizon))
                frame = band_frame(score_window, scored.band, BAND_LEVELS)
                frame.origin .= origin
                frame.hosp_data = observed
                frame.base_model_median = alone.band.median
                frame.naive_median = naive.median
                push!(bands, frame)
            end
        end
    end
    return skill
end

"""
    score_rolling(country)

Score every origin and write this country's rolling tables. Each is rewritten after every
origin, so an interrupted run keeps everything it had already scored.
"""
function score_rolling(country::AbstractString)
    out = forecast_dir("rolling", country)
    skill, weight_rows, bands = DataFrame(SKILL_COLUMNS), DataFrame(WEIGHT_COLUMNS), DataFrame[]

    span = reporting_start(country):Day(1):DATA_END
    CSV.write(joinpath(out, "ground_truth.csv"),
              DataFrame(date = collect(span), hosp = observations(country, span).hosp))

    days = origins(country)
    for (k, origin) in enumerate(days)
        elapsed = @elapsed score_origin!(skill, weight_rows, bands, country, origin)
        headline = filter(r -> r.origin == origin && r.weighting == HEADLINE &&
                               r.horizon == HORIZON, skill)
        leaders = filter(r -> r.origin == origin && r.weighting == HEADLINE &&
                              r.horizon == HORIZON, weight_rows)
        println(country, ": origin ", k, "/", length(days), " ", origin, "  ",
                round(elapsed, digits = 1), "s  rWIS=", round(only(headline.rwis), digits = 3),
                "  top=", leaders.member[argmax(leaders.weight)])
        flush(stdout)
        CSV.write(joinpath(out, "skill.csv"), skill)
        CSV.write(joinpath(out, "weights.csv"), weight_rows)
        CSV.write(joinpath(out, "bands.csv"), reduce(vcat, bands))
    end
    return skill
end

"""
    score_insample(country)

The in-sample figure: every candidate fitted over the whole training window and scored on its
own fit over the reported days, with the posterior median and 95 % interval of its `R₀`, then
the members pooled once under each weighting strategy.
"""
function score_insample(country::AbstractString)
    window = train_start(country):Day(1):TRAIN_END
    dates = reporting_start(country):Day(1):TRAIN_END
    shown = rows_of(window, dates)
    (; hosp) = observations(country, dates)
    models = candidates(country)
    fits = [load(m, country, window) for m in models]

    out = forecast_dir("insample", country)
    fits_dir = mkpath(joinpath(out, "fits"))
    pooled_dir = mkpath(joinpath(out, "pooled"))

    pools = [draws(f, window, last(window))[shown, :] for f in fits]
    metrics = DataFrame()
    for (m, post, pool) in zip(models, fits, pools)
        weights = equal(pool)
        Y, w = noisy(pool, weights, (m.name, :insample))
        summary = band(Y, w, LEVELS)
        frame = band_frame(dates, summary, BAND_LEVELS)
        frame.hosp_data = hosp
        curve = reduction(post, window, last(window); n_draws = BUDGET.draws, warmup = BUDGET.warmup)[shown, :]
        add_reduction!(frame, reduction_band(curve, weights))
        CSV.write(joinpath(fits_dir, "$(m.name).csv"), frame)
        R₀ = parameter_draws(post, :R₀, window, last(window); n_draws = BUDGET.draws, warmup = BUDGET.warmup)
        push!(metrics, (; model = m.name, role = m.curve === :none ? "base_model" : "member",
                        wis = mean_wis(Y, w, hosp, LEVELS), mae = mean(abs.(summary.median .- hosp)),
                        coverages(Y, w, hosp)...,
                        r0_median = median(R₀), r0_q025 = quantile(R₀, first(REDUCTION_BAND)),
                        r0_q975 = quantile(R₀, last(REDUCTION_BAND))))
    end
    sort!(metrics, :wis)
    CSV.write(joinpath(fits_dir, "metrics.csv"), metrics)

    behavioural = pools[1:(end-1)]
    pooled_metrics = DataFrame()
    # In-sample there is no origin to anchor on, so every rule weights the draws as fitted.
    for (name, rule) in rules()
        weights = reduce(vcat, member_weights(rule, behavioural, hosp, LEVELS))
        Y, w = noisy(reduce(hcat, behavioural), weights, (name, :insample_pooled))
        summary = band(Y, w, LEVELS)
        frame = band_frame(dates, summary, BAND_LEVELS)
        frame.hosp_data = hosp
        CSV.write(joinpath(pooled_dir, "$(name).csv"), frame)
        push!(pooled_metrics, (; weighting = name, wis = mean_wis(Y, w, hosp, LEVELS),
                               mae = mean(abs.(summary.median .- hosp)), coverages(Y, w, hosp)...))
    end
    CSV.write(joinpath(pooled_dir, "metrics.csv"), pooled_metrics)
    println(country, ": in-sample scored, ", nrow(metrics), " candidates, ",
            nrow(pooled_metrics), " weightings")
    return metrics
end

# Included by `attribute.jl` for `at_origin`, so only run as a stage when invoked as one.
if abspath(PROGRAM_FILE) == @__FILE__
    for country in COUNTRIES
        score_insample(country)
        score_rolling(country)
    end
end
