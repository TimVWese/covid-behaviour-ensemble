@testitem "one likelihood, used the same way everywhere" begin
    using HierarchicalCovidBehaviour: loglik, likelihood_weight, NOISE_FLOOR
    using Distributions

    predicted, observed = [10.0, 20.0], [12.0, 18.0]
    @test loglik(predicted, observed) ≈
          sum(logpdf(Normal(μ, sqrt(μ + NOISE_FLOOR)), y) for (μ, y) in zip(predicted, observed))
    # A prediction on top of the data cannot be beaten by one beside it.
    @test loglik(observed, observed) > loglik(predicted, observed)

    # An unreported day (NaN) contributes nothing.
    @test loglik([5.0, 10.0, 20.0], [NaN, 12.0, 18.0]) ≈ loglik(predicted, observed)

    @test likelihood_weight(9.2, 5) == 1.0         # never up-weight a short window
    @test likelihood_weight(9.2, 92) ≈ 0.1
end

@testitem "the sampled target is the prior plus a tempered likelihood" begin
    using HierarchicalCovidBehaviour: log_density, logprior, loglik
    using Distributions

    m = Member(name = "T", curve = :none, driver = Int[], signal = nothing, category = "test",
               fixed = NamedTuple(), priors = (R₀ = truncated(Normal(1, 1), 0.0, 3.0),))
    observed = [10.0, 20.0]
    simulate = θ -> θ[1] > 2.5 ? nothing : [10.0 * θ[1], 20.0 * θ[1], 99.0]

    target = log_density(m, simulate, observed; weight = 0.5)
    @test target([1.0]) ≈ logprior(m, [1.0]) + 0.5 * loglik([10.0, 20.0], observed)
    @test target([2.9]) == -Inf                    # a solve that fails is impossible, not bad
    @test target([5.0]) == -Inf                    # and so is a point outside the prior box

    # Tempering scales the likelihood's contribution and leaves the prior's alone.
    untempered = log_density(m, simulate, observed; weight = 1.0)
    @test target([1.0]) - logprior(m, [1.0]) ≈ 0.5 * (untempered([1.0]) - logprior(m, [1.0]))
end

@testitem "the multistart returns the deepest maximum, and walkers start around it" begin
    using HierarchicalCovidBehaviour: best_mode, seed_walkers
    using Distributions, StableRNGs

    m = Member(name = "T", curve = :none, driver = Int[], signal = nothing, category = "test",
               fixed = NamedTuple(), priors = (x = Uniform(-3.0, 3.0),))
    # Two wells, the deeper one at -2.
    objective = θ -> -((θ[1]^2 - 4)^2 + 0.5 * θ[1])
    mode = best_mode(m, objective, 24, StableRNG(2))
    @test isapprox(mode[1], -2.0; atol = 0.05)

    walkers = seed_walkers(m, mode, objective, 6, StableRNG(3))
    @test length(walkers) == 6
    @test first(walkers) ≈ mode
    @test all(w -> abs(w[1] - mode[1]) < 0.5, walkers)
end

@testitem "the cache key moves when, and only when, the answer would" begin
    include(joinpath(@__DIR__, "..", "pipeline", "setup.jl"))
    using HierarchicalCovidBehaviour: cache_path, source_digest
    using Distributions

    dates = Date(2020, 3, 1):Day(1):Date(2020, 5, 1)
    budget = (multistart = 8, iterations = 100, warmup = 20, draws = 10,
              walker_pairs_per_dim = 1.25)
    key(m, d; kwargs...) = basename(cache_path(mktempdir(), m, "Belgium", d;
                                               budget, ess_days = 9.2, seed = 42, kwargs...))

    m = base_model("Belgium")
    @test key(m, dates) == key(m, dates)                       # deterministic
    @test key(m, dates) != key(m, Date(2020, 3, 1):Day(1):Date(2020, 6, 1))   # window
    @test key(m, dates) != key(members("Belgium")[1], dates)   # a different member

    wider = Member(name = m.name, curve = m.curve, driver = m.driver, signal = m.signal,
                   category = m.category, fixed = m.fixed,
                   priors = (R₀ = truncated(Gamma(6.25, 0.4), 0.5, 9.9),))
    @test key(m, dates) != key(wider, dates)                   # a changed prior is a changed fit

    repinned = Member(name = m.name, curve = m.curve, driver = m.driver, signal = m.signal,
                      category = m.category, fixed = merge(m.fixed, (h = 0.05,)),
                      priors = m.priors)
    @test key(m, dates) != key(repinned, dates)                # and so is a changed pin

    @test source_digest() == source_digest()
    @test length(source_digest()) == 16
end

@testitem "the cheap stage refuses to become the expensive one" begin
    include(joinpath(@__DIR__, "..", "pipeline", "setup.jl"))

    dates = Date(2020, 3, 1):Day(1):Date(2020, 5, 1)
    budget = (multistart = 8, iterations = 100, warmup = 20, draws = 10,
              walker_pairs_per_dim = 1.25)
    @test_throws ErrorException load_fit(base_model("Belgium"), "Belgium", dates;
                                         budget, ess_days = 9.2, seed = 42,
                                         cache = mktempdir())
end
