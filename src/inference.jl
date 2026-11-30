# One likelihood, two ways of exploring it: a box-constrained multistart for the best mode,
# and an affine-invariant ensemble sampler started around it.

"""
    loglik(predicted, observed)

Log-likelihood of `observed` counts under the normal approximation to a Poisson,
`Normal(μ, √(μ + NOISE_FLOOR))`, over the days whose observation is not `NaN`. The optimiser,
the sampler and the draw weighting all score with this and nothing else.
"""
loglik(predicted, observed) =
    sum((logpdf(Normal(μ, sqrt(μ + NOISE_FLOOR)), y) for (μ, y) in zip(predicted, observed)
         if !isnan(y)); init = 0.0)

"Tempering weight `w = min(1, ess_days/T)`, correcting for autocorrelation over `T` observed days."
likelihood_weight(ess_days::Real, T::Integer) = min(1.0, ess_days / T)

"""
    log_density(member, simulate, observed; weight) -> θ -> Real

`log prior + weight · loglik`, the one density the optimiser maximises and the sampler
explores. Only the days of `observed` are scored, though `simulate` may run past them; an
unusable solve scores `-Inf`.
"""
function log_density(m::Member, simulate, observed; weight::Real)
    window = eachindex(observed)
    return function (θ)
        lp = logprior(m, θ)
        isfinite(lp) || return -Inf
        predicted = simulate(θ)
        isnothing(predicted) && return -Inf
        return lp + weight * loglik(view(predicted, window), observed)
    end
end

# ---- modes ------------------------------------------------------------------
"Push one starting point downhill; `nothing` when it fails or lands somewhere non-finite."
function descend(objective, θ0, lower, upper)
    problem = OptimizationProblem(
        OptimizationFunction((x, _) -> objective(x), AutoForwardDiff()), θ0; lb = lower, ub = upper)
    sol = try
        with_logger(NullLogger()) do
            solve(problem, Fminbox(LBFGS()); maxiters = OUTER_ITERATIONS,
                  local_maxiters = INNER_ITERATIONS, reltol = 0.0)
        end
    catch
        return nothing
    end
    θ = clamp.(sol.u, lower, upper)
    value = objective(θ)
    return isfinite(value) ? (θ, value) : nothing
end

"""
    best_mode(member, objective, n_starts, rng) -> Vector{Float64}

The highest maximum of `objective` reached from `n_starts` draws of `member`'s priors, each
pushed uphill inside the box those priors describe.
"""
function best_mode(m::Member, objective, n_starts::Integer, rng)
    lower, upper = bounds(m)
    starts = [sample_start(m, rng) for _ in 1:n_starts]   # serial, so the seed fixes them
    landed = filter(!isnothing, [descend(θ -> -objective(θ), θ0, lower, upper) for θ0 in starts])
    isempty(landed) && error("no starting point converged for $(m.name)")
    return first(argmin(last, landed))
end

# ---- posterior --------------------------------------------------------------
"""
    n_walkers(member, pairs_per_dim)

Walker count: whole pairs per fitted dimension, never fewer than `2·ndim + 2`. The floor is
what keeps a low-dimensional member off the degenerate end of the stretch move — the base model
fits one parameter, and the proportional rule alone would give it two walkers, each the
other's only partner.
"""
n_walkers(m::Member, pairs_per_dim::Real) =
    max(2 * round(Int, pairs_per_dim * n_free(m)), 2 * n_free(m) + 2)

"Nudge every coordinate into the open support of its own prior, where the density is finite."
in_support(m::Member, θ) = [open_clamp(x, minimum(d), maximum(d)) for (x, d) in zip(θ, distributions(m))]

"""
    seed_walkers(member, mode, target, n, rng) -> Vector{Vector{Float64}}

`n` initial walkers: `mode` and `n - 1` jittered copies of it, all of finite density.
"""
function seed_walkers(m::Member, mode, target, n::Integer, rng)
    θ = in_support(m, mode)
    isfinite(target(θ)) || error("the best mode of $(m.name) has no finite density once made forecastable")
    return vcat([θ], [jitter_until_finite(m, θ, target, rng) for _ in 2:n])
end

function jitter_until_finite(m::Member, centre, target, rng)
    for _ in 1:100
        θ = in_support(m, centre .* (1 .+ WALKER_JITTER .* randn(rng, length(centre))))
        isfinite(target(θ)) && return θ
    end
    return centre
end

"""
    Posterior

One member's fitted posterior over one window: `draws` is `iteration × walker × parameter`
and `logp` their densities, both raw — warm-up and walker filtering happen when draws are
taken, so the same cache serves any later choice of either.
"""
struct Posterior
    member::Member
    country::String
    dates::Vector{Date}
    population::Float64
    draws::Array{Float64,3}
    logp::Matrix{Float64}
    acceptance::Float64
    digest::String
end

"""
    sample_posterior(member, country, dates, population, observed; budget, ess_days, seed)

Fit `member` to `observed` over `dates`: a multistart for the best mode, then an
affine-invariant ensemble sampler on `log prior + w·loglik` started around it. The ODE is solved
[`FEASIBILITY_EXTRA_DAYS`](@ref) past the window, so no accepted draw can fail to forecast;
observed signals are read up to the window's last day only.
"""
function sample_posterior(m::Member, country::AbstractString, dates::AbstractVector{Date},
                          population::Real, observed::AbstractVector; budget, ess_days::Real,
                          seed::Integer)
    extended = first(dates):Day(1):(last(dates) + Day(FEASIBILITY_EXTRA_DAYS))
    simulate = simulator(m, country, extended, population, last(dates))
    weight = likelihood_weight(ess_days, count(!isnan, observed))
    target = log_density(m, simulate, observed; weight)

    rng = StableRNG(seed)
    walkers = seed_walkers(m, best_mode(m, target, budget.multistart, rng), target,
                           n_walkers(m, budget.walker_pairs_per_dim), rng)

    d = n_free(m)
    sampler = AdvancedMH.Ensemble(length(walkers),
                                  AdvancedMH.StretchProposal(MvNormal(zeros(d), I(d))))
    chain = AbstractMCMC.sample(rng, AdvancedMH.DensityModel(target), sampler, budget.iterations;
                                initial_params = walkers, progress = false)

    draws = Array{Float64,3}(undef, budget.iterations, length(walkers), d)
    logp = Matrix{Float64}(undef, budget.iterations, length(walkers))
    accepted = 0
    for (i, step) in enumerate(chain), (k, walker) in enumerate(step)
        draws[i, k, :] .= walker.params
        logp[i, k] = walker.lp
        i > 1 && (accepted += walker.accepted)
    end
    acceptance = accepted / max(1, (budget.iterations - 1) * length(walkers))

    return Posterior(m, country, collect(dates), Float64(population), draws, logp,
                     acceptance, source_digest())
end

# ---- cache ------------------------------------------------------------------
const SOURCE_FILES = ("parameters.jl", "curves.jl", "model.jl", "inference.jl")
const DIGEST = Ref("")

"""
    source_digest()

Hash of the code that decides what a fit *is*, together with the values of
[`FIT_CONSTANTS`](@ref). It enters every cache key, so changing the model invalidates cached
fits by itself, while changing a figure, an export or a reporting constant never does.
"""
function source_digest()
    isempty(DIGEST[]) || return DIGEST[]
    text = join(read(joinpath(@__DIR__, f), String) for f in SOURCE_FILES)
    return DIGEST[] = bytes2hex(sha256(string(text, FIT_CONSTANTS)))[1:16]
end

"A member's identity for caching: what it is, what is held fixed, and the priors of what is fitted."
fingerprint(m::Member) = (m.name, m.curve, m.driver, m.signal,
                          keys(m.fixed), Float64.(values(m.fixed)),
                          free_names(m), repr.(distributions(m)))

"""
    cache_path(dir, member, country, dates; budget, ess_days, seed)

Where one fit lives. Everything that changes the answer is in the name, so a stale fit can
never be served: change a prior, a window, a budget or the model code and the path moves.
"""
function cache_path(dir::AbstractString, m::Member, country::AbstractString,
                    dates::AbstractVector{Date}; budget, ess_days::Real, seed::Integer)
    key = hash((fingerprint(m), country, first(dates), last(dates), ess_days, seed,
                budget.multistart, budget.iterations, budget.walker_pairs_per_dim, source_digest()))
    mkpath(dir)
    return joinpath(dir, "$(m.name)_$(string(key, base = 16)).jld2")
end

"""
    fit(member, country, dates, population, observed; budget, ess_days, seed, cache)

[`sample_posterior`](@ref), reusing the cached result when one exists for exactly this
member, window, budget and model code.
"""
function fit(m::Member, country::AbstractString, dates::AbstractVector{Date}, population::Real,
             observed::AbstractVector; budget, ess_days::Real, seed::Integer, cache::AbstractString)
    path = cache_path(cache, m, country, dates; budget, ess_days, seed)
    isfile(path) && return JLD2.load(path, "posterior")::Posterior
    posterior = sample_posterior(m, country, dates, population, observed; budget, ess_days, seed)
    JLD2.jldsave(path; posterior)
    return posterior
end

"""
    load_fit(member, country, dates; budget, ess_days, seed, cache)

The cached posterior, or an error naming what has to be run first. Scoring uses this, so the
cheap stage can never silently turn into a multi-hour refit.
"""
function load_fit(m::Member, country::AbstractString, dates::AbstractVector{Date};
                  budget, ess_days::Real, seed::Integer, cache::AbstractString)
    path = cache_path(cache, m, country, dates; budget, ess_days, seed)
    isfile(path) || error("no fit for $(m.name) over $(first(dates))..$(last(dates)) in $country.\n" *
                          "Run `julia --project=. pipeline/infer.jl` with the same setup first.")
    return JLD2.load(path, "posterior")::Posterior
end
