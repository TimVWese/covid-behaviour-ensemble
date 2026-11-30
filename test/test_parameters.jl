@testitem "a Member keeps its fitted parameters in θ order" begin
    using HierarchicalCovidBehaviour: parameters, free_names, n_free, bounds, logprior
    using Distributions

    m = Member(name = "Toy", curve = :none, driver = Int[], signal = nothing,
               category = "test", fixed = (α = 3.5, δ = 2.0),
               priors = (R₀ = truncated(Gamma(9, 0.1), 0.25, 1.5), A = Beta(2, 2)))

    @test free_names(m) == (:R₀, :A)
    @test n_free(m) == 2
    @test parameters(m, [0.9, 0.4]) == (α = 3.5, δ = 2.0, R₀ = 0.9, A = 0.4)

    lower, upper = bounds(m)
    @test lower ≈ [0.25, 0.0]
    @test upper ≈ [1.5, 1.0]
    @test logprior(m, [0.9, 0.4]) ≈ logpdf(m.priors.R₀, 0.9) + logpdf(m.priors.A, 0.4)
    @test logprior(m, [2.0, 0.4]) == -Inf      # outside the box is impossible, not merely bad
end

@testitem "sample_start draws inside the open box" begin
    using HierarchicalCovidBehaviour: sample_start, bounds, open_clamp
    using Distributions, StableRNGs

    m = Member(name = "Toy", curve = :none, driver = Int[], signal = nothing, category = "test",
               fixed = NamedTuple(), priors = (R₀ = truncated(Gamma(9, 0.1), 0.25, 1.5),
                                               A = truncated(Beta(5, 2), 0.0, 0.95)))
    lower, upper = bounds(m)
    starts = [sample_start(m, StableRNG(3)) for _ in 1:1]
    for θ in [sample_start(m, StableRNG(k)) for k in 1:50]
        @test all(lower .< θ .< upper)
    end
    @test starts == [sample_start(m, StableRNG(3))]    # same seed, same start

    @test open_clamp(0.0, 0.0, 1.0) > 0.0
    @test open_clamp(1.0, 0.0, 1.0) < 1.0
    @test open_clamp(0.5, 0.0, 1.0) == 0.5
end

@testitem "rates, β among them, follow from the durations they are written as" begin
    using HierarchicalCovidBehaviour: rates

    p = (δ = 2.0, ω = 4.0, ϵ = 10.0, h = 0.02, R₀ = 2.5)
    r = rates(p)
    @test r.β ≈ 1.25                     # β = R₀/δ
    @test r.PH ≈ 0.25
    @test r.IR + r.IP ≈ 1 / p.δ          # `h` only splits the outflow, it cannot change its size
    @test r.IP ≈ 0.01
    @test r.HR ≈ 1 / p.ϵ
end

@testitem "driver indices name the compartment they point at" begin
    using HierarchicalCovidBehaviour: driver_index, driver_symbol, driver_ref, REF_I

    @test driver_index(:H) == 5
    @test driver_symbol(2) == :I

    # H's reference is the occupancy that I = REF_I sustains: inflow h/δ·I, mean stay ϵ.
    on(driver) = Member(name = "T", curve = :memory, driver = [driver_index(driver)],
                        signal = nothing, category = "test",
                        fixed = (h = 0.025, ϵ = 10.0, δ = 2.5), priors = NamedTuple())
    @test driver_ref(on(:I)) == REF_I
    @test driver_ref(on(:H)) ≈ REF_I * 0.025 * 10.0 / 2.5
end
