# Stage 4: how each model forecast the height and the turn of every observed peak.
# Load-only, like stage 3.
#
#   julia --project=. -t auto pipeline/peaks.jl [--smoke] [Country ...]

include(joinpath(@__DIR__, "attribute.jl"))
using HierarchicalCovidBehaviour: quantiles_of

"Centred `width`-day mean; `NaN` where the window runs off either end."
centred_mean(x, width) =
    let h = width ÷ 2
        [h < i <= length(x) - h ? mean(view(x, (i-h):(i+h))) : NaN for i in eachindex(x)]
    end

"""
    peak_days(x; prominence, distance) -> Vector{Int}

Indices of the peaks of `x` as `scipy.signal.find_peaks` defines them: local maxima, a plateau
counting at its middle; then, highest first, every lower peak closer than `distance` dropped;
then only those whose prominence reaches `prominence`.
"""
function peak_days(x; prominence, distance)
    found = Int[]
    i = 2
    while i < length(x)
        if x[i-1] < x[i]
            j = i
            while j < length(x) && x[j+1] == x[i]
                j += 1
            end
            j < length(x) && x[j+1] < x[i] && push!(found, (i + j) ÷ 2)
            i = j + 1
        else
            i += 1
        end
    end
    kept = trues(length(found))
    for k in sortperm(x[found]; rev = true)
        kept[k] || continue
        for l in eachindex(found)
            l != k && kept[l] && abs(found[l] - found[k]) < distance && (kept[l] = false)
        end
    end
    return filter(p -> peak_prominence(x, p) >= prominence, found[kept])
end

"Height of `x[p]` above the higher of the lowest points reached on each side before `x` exceeds it."
function peak_prominence(x, p)
    lowest(range) = let low = x[p]
        for i in range
            x[i] > x[p] && break
            low = min(low, x[i])
        end
        low
    end
    return x[p] - max(lowest(p:-1:1), lowest(p:length(x)))
end

"The dates of a country's observed peaks, from its reporting start to the end of training."
function observed_peaks(country)
    days = reporting_start(country):Day(1):TRAIN_END
    smoothed = centred_mean(reported(country, days).hosp, PEAK_SMOOTHING)
    inside = findall(!isnan, smoothed)
    x = smoothed[inside]
    return days[inside[peak_days(x; prominence = PEAK_PROMINENCE * maximum(x),
                                 distance = PEAK_DISTANCE)]]
end

"""
    peak_summary(pool, weights, observed) -> NamedTuple

The distribution of the window's maximum over the draws of `pool`, whether it covers the
observed maximum, the day on which the median trajectory and the observations peak, and whether
the median trajectory ends below its maximum.
"""
function peak_summary(pool, weights, observed)
    at = quantiles_of(vec(maximum(pool; dims = 1)), weights)
    H = maximum(observed)
    median_path = [quantiles_of(view(pool, t, :), weights)(0.5) for t in axes(pool, 1)]
    return (; H, peak_q025 = at(0.025), peak_q250 = at(0.25), peak_q750 = at(0.75),
            peak_q975 = at(0.975), cov50 = at(0.25) <= H <= at(0.75),
            cov95 = at(0.025) <= H <= at(0.975),
            median_argmax_day = argmax(median_path) - 1, obs_argmax_day = argmax(observed) - 1,
            turn = last(median_path) < maximum(median_path))
end

"Every arm's peak summary at every (peak, origin) pair of one origin."
function peaks_at_origin(country, origin, pairs)
    o = at_origin(country, origin)
    drawn = rule_pools(o, RULE)
    weight_rows = rows_of(o.dates, o.weight)
    learned = coalition_weights([p[weight_rows, :] for p in drawn.weighting], o.observed[weight_rows])
    uniform_forecast = rule_pools(o, RULES["uniform"]).forecast
    history = filter(!isnan, o.observed[1:last(weight_rows)])
    rows = NamedTuple[]
    for (; horizon, peak_date) in pairs
        score_rows = rows_of(o.dates, windows(country, origin, horizon).score)
        observed = o.observed[score_rows]
        pools = [p[score_rows, :] for p in drawn.forecast]
        uniform_pools = [p[score_rows, :] for p in uniform_forecast]
        seed = (SEED, country, origin, horizon)
        corner = [k == length(pools) ? share(w) : zero(w) for (k, w) in enumerate(learned)]
        naive = random_walk(history, horizon, StableRNG(hash((SEED, country, origin, horizon, :naive))))
        arms = [HEADLINE => noisy(reduce(hcat, pools), reduce(vcat, learned), seed),
                "uniform" => noisy(reduce(hcat, uniform_pools),
                                         reduce(vcat, member_weights(RULES["uniform"],
                                                                     uniform_pools, observed, LEVELS)), seed),
                "base_model" => noisy(reduce(hcat, pools), reduce(vcat, corner), seed),
                "hindsight" => noisy(reduce(hcat, pools),
                                  reduce(vcat, hindsight_weights(pools, observed, learned, seed)), seed),
                "naive" => (naive, equal(naive))]
        for (arm, (Y, w)) in arms
            push!(rows, (; country, horizon, peak_date, origin,
                         lead_days = Dates.value(peak_date - origin), arm,
                         peak_summary(Y, w, observed)...))
        end
    end
    return rows
end

"""
    peaks(country) -> DataFrame

One row per observed peak, scored origin whose score window contains it, and arm.
"""
function peaks(country::AbstractString)
    dates = observed_peaks(country)
    pairs = [(; horizon, peak_date, origin) for horizon in HORIZONS for origin in origins(country)
             for peak_date in dates
             if origin + Day(horizon - 1) <= TRAIN_END && origin <= peak_date <= origin + Day(horizon - 1)]
    by_origin = unique(p.origin for p in pairs)
    results = Vector{Vector{NamedTuple}}(undef, length(by_origin))
    @threads for k in eachindex(by_origin)
        results[k] = peaks_at_origin(country, by_origin[k], filter(p -> p.origin == by_origin[k], pairs))
    end
    table = DataFrame(reduce(vcat, results; init = NamedTuple[]))
    out = forecast_dir("peaks", country)
    mkpath(out)
    CSV.write(joinpath(out, "peaks.csv"), table)
    println(country, ": ", length(dates), " peaks ", dates, ", ", length(pairs), " pairs")
    flush(stdout)
    return table
end

if abspath(PROGRAM_FILE) == @__FILE__
    foreach(peaks, COUNTRIES)
end
