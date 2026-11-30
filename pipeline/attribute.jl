# Stage 3: attribution. Load-only, and no refits: the cost is the coalition
# game, which re-optimises weights over every subset of the roster at each origin.
#
#   julia --project=. -t auto pipeline/attribute.jl [--smoke] [Country ...]

include(joinpath(@__DIR__, "forecast.jl"))
using Base.Threads: @threads

const RULE = RULES[HEADLINE]

"Weights for one coalition; a single candidate skips the optimiser, since its mixture is 1."
function coalition_weights(pools, observed)
    length(pools) == 1 && return [share(only(within_weights(pools)))]
    return member_weights(RULE, pools, observed, LEVELS)
end

"""
    hindsight_weights(pools, observed, learned, seed)

The weights a perfect chooser would have used on the window they are scored on: of the
`learned` weights, equal weights, each single member, and the optimum [`optimum_on_window`](@ref)
reaches from each of these, the one with the lowest scored WIS. Within-member weights stay
pinned to the learned ones.
"""
function hindsight_weights(pools, observed, learned, seed)
    within = [share(w) for w in learned]
    length(pools) == 1 && return within
    n = length(pools)
    starts = vcat([normalise([sum(w) for w in learned]), fill(1 / n, n)],
                  [float.(1:n .== i) for i in 1:n])
    candidates = vcat([combine(s, within, size.(pools, 2)) for s in starts],
                      [optimum_on_window(RULE, pools, observed, LEVELS, within, s) for s in starts])
    return argmin(w -> coalition_wis(pools, w, observed, seed), candidates)
end

"WIS of a coalition's weighted pool over the score rows, under the shared observation noise."
function coalition_wis(pools, weights, observed, seed)
    Y, w = noisy(reduce(hcat, pools), reduce(vcat, weights), seed)
    return mean_wis(Y, w, observed, LEVELS)
end

"""
    arm_score(pools, weights, observed, seed) -> (; wis, coverage)

As [`coalition_wis`](@ref), but also the interval coverage — every arm the skill table reports
is a predictive distribution, including the single models and the hindsight one, so every arm
has a coverage.
"""
function arm_score(pools, weights, observed, seed)
    Y, w = noisy(reduce(hcat, pools), reduce(vcat, weights), seed)
    return (wis = mean_wis(Y, w, observed, LEVELS), coverage = coverages(Y, w, observed))
end

"""
    attribute_origin(country, origin) -> (; split, shapley_rows)

One origin's attribution: what the member set could have achieved in hindsight, what the
procedure actually achieved, and the per-member decomposition of the difference, at every
horizon.
"""
function attribute_origin(country::AbstractString, origin::Date)
    o = at_origin(country, origin)
    drawn = rule_pools(o, RULE)                    # every arm but uniform uses these
    n = length(o.pools) - 1                        # the base model is in every coalition
    weight_rows = rows_of(o.dates, o.weight)
    weight_observed = o.observed[weight_rows]
    masks = coalitions(n)
    with_base_model(mask) = vcat(members_in(mask, n), n + 1)

    # Learned weights depend on neither horizon nor noise, so each coalition is fitted once.
    learned = Vector{Vector{Vector{Float64}}}(undef, length(masks))
    @threads for j in eachindex(masks)
        learned[j] = coalition_weights([drawn.weighting[i][weight_rows, :]
                                        for i in with_base_model(masks[j])], weight_observed)
    end

    split = DataFrame[]
    arm_rows = DataFrame[]
    shapley_rows = DataFrame[]
    for horizon in o.horizons
        score_rows = rows_of(o.dates, windows(country, origin, horizon).score)
        observed = o.observed[score_rows]
        score_pools = [p[score_rows, :] for p in drawn.forecast]
        seed = (SEED, country, origin, horizon)   # shared with stage 2, so the arms agree

        hindsight = Vector{Vector{Vector{Float64}}}(undef, length(masks))
        @threads for j in eachindex(masks)
            hindsight[j] = hindsight_weights([score_pools[i] for i in with_base_model(masks[j])],
                                             observed, learned[j], seed)
        end

        learned_wis = Vector{Float64}(undef, length(masks))
        hindsight_wis = similar(learned_wis)
        @threads for j in eachindex(masks)
            pools = [score_pools[i] for i in with_base_model(masks[j])]
            learned_wis[j] = coalition_wis(pools, learned[j], observed, seed)
            hindsight_wis[j] = coalition_wis(pools, hindsight[j], observed, seed)
        end

        full = length(masks)                       # the all-members mask is the last one
        base_model_only = learned_wis[1]
        history = filter(!isnan, o.observed[1:last(weight_rows)])
        naive = naive_score(history, observed, (SEED, country, origin, horizon, :naive)).wis

        # Every reported arm is a predictive distribution, so every one of them has a coverage.
        # A single candidate is scored as a corner of the full pool, under the hindsight arm's noise.
        corner(i) = [k == i ? share(w) : zero(w) for (k, w) in enumerate(learned[full])]
        singles = [arm_score(score_pools, corner(i), observed, seed) for i in eachindex(score_pools)]
        hindsight_wis[full] <= (1 + 1e-9) * min(learned_wis[full], minimum(s.wis for s in singles)) ||
            error("hindsight above the learned or a single-candidate WIS at $country $origin h$horizon")
        uniform_pools = [p[score_rows, :] for p in rule_pools(o, RULES["uniform"]).forecast]
        uniform = arm_score(uniform_pools,
                                  member_weights(RULES["uniform"], uniform_pools, observed, LEVELS),
                                  observed, seed)
        reported = ["base_model" => last(singles),
                    "best_single" => argmin(s -> s.wis, singles),
                    "uniform" => uniform,
                    HEADLINE => arm_score(score_pools, learned[full], observed, seed),
                    "hindsight" => arm_score(score_pools, hindsight[full], observed, seed)]
        for (arm, scored) in reported
            push!(arm_rows, DataFrame(; country, origin, horizon, arm, scored.wis,
                                      scored.coverage..., wis_naive = naive))
        end

        # The decomposition keeps the coalition game's own values, so that the per-member
        # Shapley shortfalls still sum to `log_selection` exactly.
        push!(split, DataFrame(country = country, origin = origin, horizon = horizon,
                               wis_naive = naive,
                               log_total = log(learned_wis[full] / naive),
                               log_limit = log(hindsight_wis[full] / naive),
                               log_selection = log(learned_wis[full] / hindsight_wis[full]),
                               log_uniform = log(uniform.wis / naive),
                               log_base_model = log(base_model_only / naive),
                               learned_beats_hindsight = learned_wis[full] < hindsight_wis[full]))

        value(wis) = mask -> log(base_model_only) - log(wis[mask+1])
        φ_learned = shapley(value(learned_wis), n)
        φ_hindsight = shapley(value(hindsight_wis), n)
        push!(shapley_rows, DataFrame(country = country, origin = origin, horizon = horizon,
                                        player = o.labels[1:n],
                                        category = [m.category for m in members(country)],
                                        learned = φ_learned, hindsight = φ_hindsight,
                                        learned_share = normalised_shares(φ_learned)))
    end
    return (; split = reduce(vcat, split), arms = reduce(vcat, arm_rows),
            shapley_rows = reduce(vcat, shapley_rows; init = DataFrame()))
end

"""
    attribute(country)

Every origin's attribution, written after each one so an interrupted run keeps its progress.
"""
function attribute(country::AbstractString)
    out = forecast_dir("attribution", country)
    split, arms, shapley_rows = DataFrame[], DataFrame[], DataFrame[]
    days = origins(country)
    for (k, origin) in enumerate(days)
        elapsed = @elapsed result = attribute_origin(country, origin)
        push!(split, result.split)
        push!(arms, result.arms)
        push!(shapley_rows, result.shapley_rows)
        headline = filter(r -> r.horizon == HORIZON, result.split)
        println(country, ": origin ", k, "/", length(days), " ", origin, "  ",
                round(elapsed, digits = 1), "s  achieved=",
                round(exp(only(headline.log_total)), digits = 3), "  limit=",
                round(exp(only(headline.log_limit)), digits = 3))
        flush(stdout)
        CSV.write(joinpath(out, "error_split.csv"), reduce(vcat, split))
        CSV.write(joinpath(out, "arms.csv"), reduce(vcat, arms))
        CSV.write(joinpath(out, "shapley.csv"), reduce(vcat, shapley_rows))
    end
    return reduce(vcat, split)
end

if abspath(PROGRAM_FILE) == @__FILE__
    foreach(attribute, COUNTRIES)
end
