@testitem "the roster is exactly what setup.toml declares" begin
    include(joinpath(@__DIR__, "..", "pipeline", "setup.jl"))
    using HierarchicalCovidBehaviour: free_names

    names = [m.name for m in candidates("Belgium")]
    @test names == ["Sine", "Stringency", "Mobility", "HospitalisationMemory",
                    "NormCompliance", "ComplianceFatigue", "FadingImitation",
                    "FadingCompartmentalAwareness", "SIPHR"]
    @test last(candidates("Belgium")).curve == :none

    # R₀ is fitted by every candidate and is never repeated in a member's own free list.
    @test all(m -> :R₀ in free_names(m), candidates("Belgium"))
    @test free_names(candidates("Belgium")[4]) == (:R₀, :A, :σ, :τ_down)

    # Everything a member does not fit, it pins.
    for m in candidates("Belgium")
        @test isempty(intersect(free_names(m), keys(m.fixed)))
        @test all(v -> isfinite(v), values(m.fixed))
    end
end

@testitem "priors are built from the TOML, including the LogNormal spelling" begin
    include(joinpath(@__DIR__, "..", "pipeline", "setup.jl"))
    using Distributions

    @test prior(Dict("prior" => "Gamma", "args" => [9.0, 0.0944],
                     "lower" => 0.25, "upper" => 1.5)) ==
          truncated(Gamma(9.0, 0.0944), 0.25, 1.5)
    # `median`/`sigma` exists so that log(60) is never written out as a literal.
    @test prior(Dict("median" => 60.0, "sigma" => 0.8)) == LogNormal(log(60.0), 0.8)
    @test_throws ErrorException prior(Dict("prior" => "Cauchy", "args" => [0.0, 1.0]))
end

@testitem "a member that is neither pinned nor fitted is an error, not a default" begin
    include(joinpath(@__DIR__, "..", "pipeline", "setup.jl"))

    # Fitting something values.toml pins.
    @test_throws ErrorException member(Dict("name" => "HospitalisationMemory", "curve" => "memory",
                                            "driver" => "H", "category" => "endogenous",
                                            "free" => ["A", "σ", "τ_down", "ν"]), "Belgium")
    # Naming a parameter values.toml has never heard of.
    @test_throws ErrorException member(Dict("name" => "HospitalisationMemory", "curve" => "memory",
                                            "driver" => "H", "category" => "endogenous",
                                            "free" => ["nonesuch"]), "Belgium")
end

@testitem "every country shares one backbone, and R₀'s prior is the one the docs state" begin
    include(joinpath(@__DIR__, "..", "pipeline", "setup.jl"))
    using Statistics: std

    @test base_model("Netherlands").fixed == base_model("Belgium").fixed == base_model("Italy").fixed
    R₀ = only(HierarchicalCovidBehaviour.distributions(base_model("Belgium")))
    @test mean(R₀.untruncated) ≈ 2.5
    @test std(R₀.untruncated) ≈ 1.0
    @test (minimum(R₀), maximum(R₀)) == (0.5, 5.0)
end

@testitem "each window opens where the seeded base model reaches the first reported day" begin
    include(joinpath(@__DIR__, "..", "pipeline", "setup.jl"))

    # Belgium reaches 1 per 100k on 14 March, after the first origin's last training day.
    @test reporting_start("Belgium") == Date(2020, 3, 13)
    @test reporting_start("Italy") == Date(2020, 3, 1)
    # France reports nothing until 18 March, so its origins start where its training reaches it.
    @test reporting_start("France") == Date(2020, 3, 18)
    @test first(origins("France")) == Date(2020, 4, 2)
    @test first(origins("Belgium")) == Date(2020, 3, 19)
    for country in ["Belgium", "Netherlands", "Italy"]
        opens, first_day = train_start(country), reporting_start(country)
        @test opens < first_day
        r = reported(country, opens:Day(1):first_day)
        @test all(isnan, r.hosp[1:(end-1)])                   # unreported days are never scored
        @test r.hosp[end] > 0
    end
end

@testitem "every origin has a full weight window behind it and a full horizon ahead" begin
    include(joinpath(@__DIR__, "..", "pipeline", "setup.jl"))

    for country in ["Belgium", "Italy"]
        days = origins(country)
        @test !isempty(days)
        @test issorted(days)
        for origin in days
            w = windows(country, origin, HORIZON)
            @test first(w.train) == train_start(country)
            @test last(w.train) == first(w.weight) - Day(1)   # the weight window is unseen
            @test last(w.weight) == first(w.score) - Day(1)    # and the score window follows it
            @test length(w.weight) == WEIGHT_WINDOW
            @test length(w.score) == HORIZON
            @test last(w.score) <= DATA_END
        end
    end
end

@testitem "observations refuse to be silently short" begin
    include(joinpath(@__DIR__, "..", "pipeline", "setup.jl"))

    dates = Date(2020, 3, 1):Day(1):Date(2020, 3, 10)
    (; hosp, population) = observations("Belgium", dates)
    @test length(hosp) == 10
    @test population > 1e7
    @test_throws ArgumentError observations("Belgium", Date(2019, 1, 1):Day(1):Date(2019, 1, 5))
    @test_throws ArgumentError observations("Atlantis", dates)
end
