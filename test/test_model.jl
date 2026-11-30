@testitem "the epidemic conserves people and seeds only the infectious compartment" begin
    using HierarchicalCovidBehaviour: initial_state, STATE_INDEX
    m = Member(name = "SIPHR", curve = :none, driver = Int[], signal = nothing,
               category = "base model",
               fixed = (δ = 2.0, ω = 6.0, ϵ = 11.4, h = 0.02,
                        i₀ = 1e-5), priors = NamedTuple())

    u0 = initial_state((i₀ = 1e-5,), 1_000_000, 0)
    @test length(u0) == 5
    @test u0[STATE_INDEX.I] ≈ 10.0
    @test u0[STATE_INDEX.P] == 0.0           # a late start is burn-in, not a reparameterisation
    @test u0[STATE_INDEX.H] == 0.0
    @test sum(u0) ≈ 1_000_000
end

@testitem "run the base model forward: people are conserved and the wave is unimodal" begin
    using HierarchicalCovidBehaviour: epidemic, initial_state, ode_parameters, STATE_INDEX
    using DifferentialEquations, SciMLBase, Distributions, Dates

    m = Member(name = "SIPHR", curve = :none, driver = Int[], signal = nothing,
               category = "base model",
               fixed = (δ = 2.0, ω = 6.0, ϵ = 11.4, h = 0.02,
                        i₀ = 1e-5),
               priors = (R₀ = Uniform(0.2, 4.0),))
    p = ode_parameters(m, [1.8])
    u0 = initial_state(p, 1_000_000, 0)
    sol = solve(ODEProblem(epidemic(m, "Belgium", Date(2020, 12, 31)), u0, (0.0, 200.0), p), Tsit5();
                saveat = 1.0, reltol = 1e-8, abstol = 1e-10)

    @test SciMLBase.successful_retcode(sol)
    @test all(u -> sum(u) ≈ 1_000_000, sol.u)          # no one is created or destroyed
    hosp = [u[STATE_INDEX.H] for u in sol.u]
    @test maximum(hosp) > hosp[1]
    @test argmax(hosp) < length(hosp)                        # the wave turns over inside the window
end

@testitem "every roster member simulates and differentiates" begin
    include(joinpath(@__DIR__, "..", "pipeline", "setup.jl"))
    using HierarchicalCovidBehaviour: simulator, reduction_simulator, sample_start, loglik
    using ForwardDiff, StableRNGs

    dates = Date(2020, 3, 1):Day(1):Date(2020, 4, 30)
    (; hosp, population) = observations("Belgium", dates)

    for m in candidates("Belgium")
        simulate = simulator(m, "Belgium", dates, population, last(dates))
        θ = sample_start(m, StableRNG(11))
        y = simulate(θ)
        @test !isnothing(y)
        @test length(y) == length(dates)

        gradient = ForwardDiff.gradient(θ -> loglik(simulate(θ), hosp), θ)
        @test all(isfinite, gradient)
        @test !all(iszero, gradient)

        f = reduction_simulator(m, "Belgium", dates, population, last(dates))(θ)
        @test !isnothing(f)
        @test all(0 .<= f .<= 1)
    end
end

@testitem "an impossible parameter vector is a value to test, not an exception" begin
    include(joinpath(@__DIR__, "..", "pipeline", "setup.jl"))
    using HierarchicalCovidBehaviour: simulator

    dates = Date(2020, 3, 1):Day(1):Date(2020, 4, 30)
    (; population) = observations("Belgium", dates)
    m = base_model("Belgium")
    @test simulator(m, "Belgium", dates, population, last(dates))([1e6]) === nothing
end
