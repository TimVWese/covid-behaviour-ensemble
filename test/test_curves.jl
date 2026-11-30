@testitem "each behavioural family matches the response law it documents" begin
    using Dates
    const END = Date(2020, 12, 31)
    using HierarchicalCovidBehaviour: behaviour, expsat, logistic, adoption, prevalence,
                                      driver_index, driver_ref, LIVE_STATES
    toy(curve, driver) = Member(name = "T", curve = curve, driver = [driver_index(driver)],
                                signal = nothing, category = "test",
                                fixed = (h = 0.025, ϵ = 10.0, δ = 2.5), priors = NamedTuple())

    u = [900.0, 30.0, 50.0, 10.0, 10.0, 0.3]     # 5 epi states + one behavioural
    live = sum(u[LIVE_STATES])

    memory = behaviour(toy(:memory, :H), "Belgium", END)
    @test memory.n_states == 1
    @test memory.reduction(u, (A = 0.8,), 0.0) ≈ 0.8 * expsat(0.3)

    norms = behaviour(toy(:norm_compliance, :I), "Belgium", END)
    p = (A = 0.7, z_c = 2.0)
    base = logistic(-p.z_c)
    @test norms.reduction(u, p, 0.0) ≈ p.A * (logistic(0.3 - p.z_c) - base) / (1 - base)
    @test norms.reduction([u[1:5]; 0.0], p, 0.0) ≈ 0.0 atol = 1e-12   # no driver, no reduction

    game = behaviour(toy(:fading_imitation, :H), "Belgium", END)
    @test game.reduction(u, (A = 0.6,), 0.0) ≈ 0.6 * adoption(0.3)
    du = zeros(6)
    q = (A = 0.6, η = 2.0, χ = 0.5, μ = 0.01)
    game.integrate!(du, u, q, 10.0, 1.0)
    driver = prevalence(u, [5], LIVE_STATES) / driver_ref(toy(:fading_imitation, :H)) *
             exp(-q.μ * 10.0)
    @test du[6] ≈ -q.η * (adoption(u[6]) * (driver - q.χ) + driver)
end

@testitem "compliance fatigue carries two states and damps its own reduction" begin
    using Dates
    const END = Date(2020, 12, 31)
    using HierarchicalCovidBehaviour: behaviour, expsat, driver_index

    m = Member(name = "T", curve = :compliance_fatigue, driver = [driver_index(:H)],
               signal = nothing, category = "test", fixed = (h = 0.025, ϵ = 10.0, δ = 2.5),
               priors = NamedTuple())
    b = behaviour(m, "Belgium", END)
    @test b.n_states == 2

    u = [900.0, 30.0, 50.0, 10.0, 10.0, 1.5, 0.4]
    p = (A = 0.9, σ = 1.0, τ_down = 60.0, k_F = 1e-3, r_F = 0.01)
    @test b.reduction(u, p, 0.0) ≈ p.A * expsat(1.5) * exp(-0.4)

    # Fatigue rises with adherence effort and decays on its own — it cannot switch itself off.
    du = zeros(7)
    b.integrate!(du, u, p, 0.0, 1.0)
    @test du[7] ≈ p.k_F * expsat(u[6]) - p.r_F * u[7]
    @test b.reduction(u, p, 0.0) < b.reduction([u[1:6]; 0.0], p, 0.0)
end

@testitem "awareness moves people rather than scaling transmission" begin
    using Dates
    const END = Date(2020, 12, 31)
    using HierarchicalCovidBehaviour: behaviour, driver_index

    m = Member(name = "T", curve = :fading_awareness, driver = [driver_index(:H)],
               signal = nothing, category = "test", fixed = (h = 0.025, ϵ = 10.0, δ = 2.5),
               priors = NamedTuple())
    b = behaviour(m, "Belgium", END)

    u = [900.0, 30.0, 50.0, 10.0, 10.0, 20.0]
    p = (A = 0.7, ν = 1.0, γ = 0.02, μ = 0.01)
    @test b.reduction(u, p, 0.0) == 0.0          # the mechanism is in the flows, not in `f`
    @test 6 in b.live                             # the aware are still part of the population

    du = zeros(6)
    b.integrate!(du, u, p, 5.0, 0.5)
    @test du[1] + du[2] + du[6] ≈ 0.0 atol = 1e-10   # awareness only reshuffles people
end

@testitem "the signal-driven family tracks its country's own series" begin
    using HierarchicalCovidBehaviour: behaviour, daily_signal, deadzone, date_to_t
    using Dates

    const END = Date(2020, 12, 31)
    track = daily_signal("Belgium", :stringency, END)
    @test track(-1.0) == 0.0                       # zero before the data start
    @test 0.0 <= track(date_to_t(Date(2020, 4, 1))) <= 1.0
    midpoint = (track(date_to_t(Date(2020, 4, 1))) + track(date_to_t(Date(2020, 4, 2)))) / 2
    @test track(date_to_t(Date(2020, 4, 1)) + 0.5) ≈ midpoint    # linear within the day

    # After the last observed day the signal holds that day's value (status quo).
    until = Date(2020, 10, 15)
    held = daily_signal("Belgium", :stringency, until)
    @test held(date_to_t(until) - 3.5) == track(date_to_t(until) - 3.5)
    @test held(date_to_t(until) + 0.5) == held(date_to_t(until) + 20.0) == track(date_to_t(until))
    @test track(date_to_t(until) + 20.0) != track(date_to_t(until))   # the realised one moved on

    @test deadzone(0.2, 0.5) == 0.0                # below the dead zone reads as no signal
    @test deadzone(1.0, 0.5) ≈ 1.0                 # and what is left is rescaled back to 1

    m = Member(name = "T", curve = :exogenous, driver = Int[], signal = :stringency,
               category = "test", fixed = NamedTuple(), priors = NamedTuple())
    b = behaviour(m, "Belgium", END)
    @test b.n_states == 1
    @test b.reduction([zeros(5); 0.5], (A = 0.8,), 0.0) ≈ 0.4
end

@testitem "the base model has no behaviour at all" begin
    using Dates
    const END = Date(2020, 12, 31)
    using HierarchicalCovidBehaviour: behaviour

    m = Member(name = "SEIHR", curve = :none, driver = Int[], signal = nothing,
               category = "base model", fixed = NamedTuple(), priors = NamedTuple())
    b = behaviour(m, "Belgium", END)
    @test b.n_states == 0
    @test b.reduction(zeros(5), NamedTuple(), 0.0) == 0.0
end
