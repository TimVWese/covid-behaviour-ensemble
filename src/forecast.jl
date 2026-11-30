# Turning fitted posteriors into a scored predictive distribution: draws, the scoring
# rule, the rules that weight members against each other, and the naive reference.

normalise(w) = w ./ sum(w)

"""
    share(w)

`w` renormalised to sum to one, falling back to uniform when it sums to zero. A member the
mixture gave no weight at all has no internal distribution left to preserve, and its draw
weights still have to mean something to whoever reuses them.
"""
share(w) = (total = sum(w); total > 0 ? w ./ total : fill(1 / length(w), length(w)))
softmax(z) = normalise(exp.(z .- maximum(z)))

# ---- draws ------------------------------------------------------------------
"Walkers that reached the bulk, by the post-warm-up median of their own density."
function converged_walkers(logp, warmup::Integer)
    typical = [median(view(logp, (warmup+1):size(logp, 1), k)) for k in axes(logp, 2)]
    keep = findall(>=(maximum(typical) - WALKER_LOGP_TOLERANCE), typical)
    return isempty(keep) ? collect(axes(logp, 2)) : keep
end

# Draws are taken without replacement and in a fixed shuffled order, so the same posterior
# always yields the same trajectories, and a draw that fails to solve costs only itself.
function resimulate(post::Posterior, resolve, n_draws::Integer, warmup::Integer)
    walkers = converged_walkers(post.logp, warmup)
    pool = [(i, k) for i in (warmup+1):size(post.draws, 1) for k in walkers]
    shuffle!(StableRNG(hash((post.country, post.member.name, :draws))), pool)

    kept = Vector{Float64}[]
    for (i, k) in pool
        length(kept) == n_draws && break
        trajectory = resolve(post.draws[i, k, :])
        isnothing(trajectory) || push!(kept, trajectory)
    end
    length(kept) == n_draws || error(
        "only $(length(kept)) of $n_draws draws of $(post.member.name) solved over the " *
        "requested window. Members combined into one ensemble must contribute equally many " *
        "draws, so that weighting them per draw and per member are the same thing.")
    return reduce(hcat, kept)
end

"""
    predictive(posterior, dates, until; n_draws, warmup) -> Matrix

`length(dates) × n_draws` latent hospital-occupancy trajectories. `dates` may run past the
window `posterior` was fitted on, which is what makes it a forecast; observed signals are read
up to `until` and held at that day's value after it.
"""
predictive(post::Posterior, dates, until::Date; n_draws::Integer, warmup::Integer) =
    resimulate(post, simulator(post.member, post.country, dates, post.population, until),
               n_draws, warmup)

"""
    reduction(posterior, dates, until; n_draws, warmup) -> Matrix

The transmissibility reduction `f(t)` behind the same draws [`predictive`](@ref) returns.
Identically zero for members whose mechanism acts through the compartments instead.
"""
reduction(post::Posterior, dates, until::Date; n_draws::Integer, warmup::Integer) =
    resimulate(post, reduction_simulator(post.member, post.country, dates, post.population, until),
               n_draws, warmup)

"""
    parameter_draws(posterior, name, dates, until; n_draws, warmup) -> Vector

The fitted parameter `name` behind the same draws [`predictive`](@ref) returns over `dates`.
"""
function parameter_draws(post::Posterior, name::Symbol, dates, until::Date; n_draws::Integer,
                         warmup::Integer)
    k = findfirst(==(name), free_names(post.member))
    solve = simulator(post.member, post.country, dates, post.population, until)
    return vec(resimulate(post, θ -> isnothing(solve(θ)) ? nothing : [θ[k]], n_draws, warmup))
end

"""
    add_noise(pool, weights, reps, rng) -> (pool, weights)

Wrap each latent draw in `reps` observation-noise replicates, each carrying its share of the
draw's weight, turning a latent band into a posterior-predictive one. Weights must already be
fixed on the clean draws, or the noise would be deciding them.
"""
function add_noise(pool::AbstractMatrix, weights::AbstractVector, reps::Integer, rng)
    T, n = size(pool)
    noisy = Matrix{Float64}(undef, T, n * reps)
    for j in 1:n, r in 1:reps, t in 1:T
        μ = pool[t, j]
        noisy[t, (j-1)*reps+r] = μ + sqrt(μ + NOISE_FLOOR) * randn(rng)
    end
    return noisy, repeat(weights ./ reps; inner = reps)
end

# ---- scoring ----------------------------------------------------------------
"Interval score of the central `1-α` interval `[l, u]` against `y` (Bracher et al., 2021)."
interval_score(y, l, u, α) = (u - l) + 2 / α * (max(l - y, 0) + max(y - u, 0))

"""
    quantiles_of(values, weights) -> level -> value

Weighted empirical quantile function, linearly interpolated on Hazen plotting positions.
Equal weights recover the ordinary empirical quantile.
"""
function quantiles_of(v::AbstractVector, w::AbstractVector)
    kept = w .> 0
    order = sortperm(v[kept])
    vs, ws = v[kept][order], w[kept][order]
    pos = (cumsum(ws) .- ws ./ 2) ./ sum(ws)
    return function (q)
        q <= first(pos) && return float(first(vs))
        q >= last(pos) && return float(last(vs))
        k = searchsortedlast(pos, q)
        pos[k+1] == pos[k] && return float(vs[k])
        return vs[k] + (q - pos[k]) / (pos[k+1] - pos[k]) * (vs[k+1] - vs[k])
    end
end

"""
    wis(y, quantile_at, levels)

Weighted interval score of one observation: the median term plus one interval term per
symmetric pair in `levels`, normalised by the number of pairs plus a half.
"""
function wis(y, quantile_at, levels)
    lower = sort(filter(<(0.5), levels))
    total = 0.5 * abs(y - quantile_at(0.5))
    for l in lower
        total += l * interval_score(y, quantile_at(l), quantile_at(1 - l), 2l)
    end
    return total / (length(lower) + 0.5)
end

"Mean WIS of the weighted band of `pool` against `observed`."
mean_wis(pool, weights, observed, levels) =
    mean(wis(observed[t], quantiles_of(view(pool, t, :), weights), levels) for t in eachindex(observed))

"Fraction of days `observed` falls inside the central `level` band."
function coverage(pool, weights, observed, level)
    α = (1 - level) / 2
    return mean(eachindex(observed)) do t
        at = quantiles_of(view(pool, t, :), weights)
        at(α) <= observed[t] <= at(1 - α)
    end
end

"""
    band(pool, weights, levels) -> (; mean, median, std, quantiles)

Per-day summary of a weighted draw pool: the weighted moments and one weighted quantile per
level, which together are every number a forecast figure draws.
"""
function band(pool::AbstractMatrix, weights::AbstractVector, levels)
    w = normalise(weights)
    rows = axes(pool, 1)
    μ = [sum(w .* view(pool, t, :)) for t in rows]
    σ = [sqrt(max(0.0, sum(w .* (view(pool, t, :) .- μ[t]) .^ 2))) for t in rows]
    at = [quantiles_of(view(pool, t, :), w) for t in rows]
    return (mean = μ, median = [at[t](0.5) for t in rows], std = σ,
            quantiles = Dict(q => [at[t](q) for t in rows] for q in levels))
end

# ---- weighting rules --------------------------------------------------------
"""
    WeightingRule

How several members' draws become one predictive distribution. A new rule is one subtype
plus one [`member_weights`](@ref) method; every caller already takes the rule as an argument.
"""
abstract type WeightingRule end

"""
    UniformWeights(; anchor_days)

Equal weight to every member, whatever number of draws each one contributed, on draws
anchored on `anchor_days` observed days (0: draws as fitted, see [`anchor`](@ref)).
"""
@kwdef struct UniformWeights <: WeightingRule
    anchor_days::Int
end

"""
    Stacking(; anchor_days)

Member weights that minimise the combined forecast's mean WIS over the weight window, with
every draw of a member weighted alike, on draws anchored on `anchor_days` observed days
(0: draws as fitted, see [`anchor`](@ref)).
"""
@kwdef struct Stacking <: WeightingRule
    anchor_days::Int
end

"Observed days that set each draw's level under `rule`; 0 leaves the draws as fitted."
anchor_days(rule::WeightingRule) = rule.anchor_days

"""
    anchor(pool, observed, day, n) -> Matrix

`pool` with every draw multiplied by one factor, so that its mean over the `n` days ending at
row `day` equals the mean of `observed` over those days. Both means are floored at one
patient. Rows after `day` are never read; an unreported (`NaN`) day among them is an error.
"""
function anchor(pool::AbstractMatrix, observed::AbstractVector, day::Integer, n::Integer)
    rows = max(1, day - n + 1):day
    any(isnan, view(observed, rows)) && error("anchor days $(rows) include an unreported day")
    level = max(mean(view(observed, rows)), 1.0)
    factors = [level / max(mean(view(pool, rows, j)), 1.0) for j in axes(pool, 2)]
    return pool .* factors'
end

"""
    member_weights(rule, pools, observed, levels) -> Vector{Vector{Float64}}

Per-draw weights, one vector per member, together summing to one. `pools` are each member's
draws over the window `observed` covers — the weight window, never the score window.
"""
function member_weights end

member_weights(::UniformWeights, pools, observed, levels) =
    [fill(1 / (length(pools) * size(pool, 2)), size(pool, 2)) for pool in pools]

member_weights(rule::Stacking, pools, observed, levels) =
    let within = within_weights(pools)
        combine(mixture(rule, pools, observed, levels, within,
                        opening_mixture(pools, within, observed, levels)),
                within, size.(pools, 2))
    end

"Each member's draws, weighted alike."
within_weights(pools) = [fill(1 / size(pool, 2), size(pool, 2)) for pool in pools]

"""
    mixture(rule, pools, observed, levels, within, start) -> Vector

The weight on each member: the simplex point minimising the ensemble's WIS on `observed`,
searched from `start`. Taking `within` and `start` as arguments is what lets the attribution
stage fit this same mixture on a different window without changing families.
"""
function mixture(rule::Stacking, pools, observed, levels, within, start)
    combined = reduce(hcat, pools)
    objective(z, _) = mean_wis(combined, spread(softmax(z), within), observed, levels)
    best = solve(OptimizationProblem(OptimizationFunction(objective), log.(max.(start, MIXTURE_FLOOR))),
                 NelderMead();
                 maxiters = STACKING_ITERATIONS)
    return softmax(best.u)
end

"Per-draw weights implied by a between-member mixture and each member's own draw weights."
spread(mix, within) = reduce(vcat, mix[g] .* within[g] for g in eachindex(within))
combine(mix, within, lengths) = regroup(normalise(spread(mix, within)), lengths)

# Nelder-Mead's best vertex never worsens, so opening on the mixture a per-member ranking
# would choose makes the result an upper bound on that ranking.
function opening_mixture(pools, within, observed, levels)
    scores = [mean_wis(pool, within[g], observed, levels) for (g, pool) in enumerate(pools)]
    width = 1.4826 * median(abs.(scores .- median(scores))) + EPSILON
    return softmax(-(scores .- minimum(scores)) ./ width)
end

"Split a pooled weight vector back into one vector per member."
function regroup(flat, lengths)
    edges = cumsum(vcat(0, collect(lengths)))
    return [flat[(edges[i]+1):edges[i+1]] for i in eachindex(lengths)]
end

# ---- the naive reference ----------------------------------------------------
const NAIVE_DRAWS = 2000

"""
    random_walk(history, n_ahead, rng) -> Matrix

`n_ahead × NAIVE_DRAWS` forecast draws of a random walk issued from `history[end]`. Steps are
resampled from the observed first differences *and their negations*, so the walk's median
stays on the anchor; paths are then recentred per horizon and clipped at zero.
"""
function random_walk(history::AbstractVector, n_ahead::Integer, rng)
    length(history) >= 2 ||
        throw(ArgumentError("a random walk needs at least two observations, got $(length(history))"))
    anchor = float(last(history))
    steps = diff(float.(collect(history)))
    steps = vcat(steps, -steps)

    paths = Matrix{Float64}(undef, n_ahead, NAIVE_DRAWS)
    for j in 1:NAIVE_DRAWS
        level = anchor
        for h in 1:n_ahead
            level += rand(rng, steps)
            paths[h, j] = level
        end
    end
    for h in 1:n_ahead
        paths[h, :] .-= median(view(paths, h, :)) - anchor
    end
    return max.(paths, 0.0)
end
