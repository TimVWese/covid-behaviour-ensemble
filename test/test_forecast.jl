@testitem "interval and weighted interval scores match hand computation" begin
    using HierarchicalCovidBehaviour: interval_score, wis

    # Inside the interval, only the width is paid for.
    @test interval_score(5.0, 2.0, 8.0, 0.1) ≈ 6.0
    # Outside it, the miss is paid at 2/α per unit.
    @test interval_score(10.0, 2.0, 8.0, 0.1) ≈ 6.0 + 2 / 0.1 * 2.0

    # One symmetric pair: WIS = (½|y-median| + ½·α·IS) / 1.5.
    at = q -> q == 0.5 ? 5.0 : (q == 0.25 ? 4.0 : 6.0)
    expected = (0.5 * 0.0 + 0.25 * interval_score(5.0, 4.0, 6.0, 0.5)) / 1.5
    @test wis(5.0, at, [0.25, 0.75]) ≈ expected

    # A tighter, well-centred band scores better than a wide one.
    tight = q -> 5.0 + 1.0 * (q - 0.5)
    wide = q -> 5.0 + 20.0 * (q - 0.5)
    @test wis(5.0, tight, [0.25, 0.75]) < wis(5.0, wide, [0.25, 0.75])
end

@testitem "weighted quantiles reduce to the ordinary ones under equal weights" begin
    using HierarchicalCovidBehaviour: quantiles_of

    v = [1.0, 2.0, 3.0, 4.0]
    at = quantiles_of(v, fill(0.25, 4))
    @test at(0.5) ≈ 2.5
    @test at(0.0) ≈ 1.0
    @test at(1.0) ≈ 4.0

    # Shifting weight onto the large values drags every quantile up.
    heavy = quantiles_of(v, [0.1, 0.1, 0.1, 0.7])
    @test heavy(0.5) > at(0.5)

    # A zero-weight value does not enter, wherever it sits.
    padded = quantiles_of([1.0, 2.0, 2.6, 3.0, 4.0], [0.25, 0.25, 0.0, 0.25, 0.25])
    @test all(padded(q) ≈ at(q) for q in 0.05:0.05:0.95)
end

@testitem "coverage counts the days the band actually contains" begin
    using HierarchicalCovidBehaviour: coverage

    pool = repeat([0.0 10.0], 4, 1)        # 4 days, two draws spanning 0..10
    weights = [0.5, 0.5]
    @test coverage(pool, weights, fill(5.0, 4), 0.95) == 1.0
    @test coverage(pool, weights, fill(50.0, 4), 0.95) == 0.0
    @test coverage(pool, weights, [5.0, 5.0, 50.0, 50.0], 0.95) == 0.5
end

@testitem "observation noise widens a band without moving it" begin
    using HierarchicalCovidBehaviour: add_noise, band
    using StableRNGs, Statistics

    pool = fill(100.0, 30, 40)
    weights = fill(1 / 40, 40)
    noisy, w = add_noise(pool, weights, 20, StableRNG(5))

    @test size(noisy, 2) == 40 * 20
    @test sum(w) ≈ 1.0
    @test mean(noisy) ≈ 100.0 rtol = 0.05
    @test std(vec(noisy)) > 1.0                     # the noise is there
    clean = band(pool, weights, [0.05, 0.95])
    wide = band(noisy, w, [0.05, 0.95])
    @test wide.quantiles[0.95][1] > clean.quantiles[0.95][1]
end

@testitem "equal weights give every member the same share, whatever its draw count" begin
    using HierarchicalCovidBehaviour: UniformWeights, member_weights

    pools = [fill(1.0, 5, 10), fill(2.0, 5, 40)]
    weights = member_weights(UniformWeights(anchor_days = 0), pools, fill(1.0, 5), [0.25, 0.75])
    @test sum(sum, weights) ≈ 1.0
    @test sum(weights[1]) ≈ sum(weights[2]) ≈ 0.5
end

@testitem "stacking concentrates on the member that fits, and never scores worse than equal" begin
    using HierarchicalCovidBehaviour: Stacking, UniformWeights, member_weights, mean_wis
    using StableRNGs, Random
    levels = [0.025, 0.05, 0.25, 0.75, 0.95, 0.975]
    observed = fill(100.0, 6)
    good = 100.0 .+ 2.0 .* randn(StableRNG(1), 6, 60)
    bad = 300.0 .+ 2.0 .* randn(StableRNG(2), 6, 60)

    rule = Stacking(anchor_days = 0)
    weights = member_weights(rule, [good, bad], observed, levels)
    @test sum(sum, weights) ≈ 1.0
    @test sum(weights[1]) > 0.9                    # the member that fits takes the weight

    pooled = hcat(good, bad)
    equal = member_weights(UniformWeights(anchor_days = 0), [good, bad], observed, levels)
    @test mean_wis(pooled, reduce(vcat, weights), observed, levels) <=
          mean_wis(pooled, reduce(vcat, equal), observed, levels)
end

@testitem "anchoring sets each draw's level from the days up to the anchor, keeping its shape" begin
    using HierarchicalCovidBehaviour: anchor

    observed = [10.0, 20.0, 30.0, 40.0, 1000.0]
    pool = [1.0 2.0; 2.0 4.0; 3.0 6.0; 4.0 8.0; 5.0 10.0]
    anchored = anchor(pool, observed, 4, 3)        # days 2-4: observed mean 30, draws 3 and 6
    @test anchored[:, 1] ≈ 10 .* pool[:, 1]
    @test anchored[:, 2] ≈ 5 .* pool[:, 2]
    @test anchor(pool, [observed[1:4]; 0.0], 4, 3) == anchored   # day 5 is never read

    # Both means are floored at one patient.
    @test anchor(fill(0.5, 5, 1), zeros(5), 4, 3) == fill(0.5, 5, 1)
    # Anchoring on an unreported day is refused rather than turned into NaN draws.
    @test_throws ErrorException anchor(pool, [NaN, 20.0, 30.0, 40.0, 50.0], 3, 3)
end

@testitem "the naive walk keeps its median on the anchor and stays nonnegative" begin
    using HierarchicalCovidBehaviour: random_walk
    using StableRNGs, Statistics

    history = [100.0, 104.0, 99.0, 103.0, 101.0, 105.0]
    paths = random_walk(history, 14, StableRNG(4))

    @test size(paths, 1) == 14
    @test all(paths .>= 0)
    @test median(paths[1, :]) ≈ last(history)      # symmetrised increments, then recentred
    @test median(paths[14, :]) ≈ last(history)
    # Uncertainty grows with the horizon, which is the whole point of the reference.
    @test std(paths[14, :]) > std(paths[1, :])
    @test paths == random_walk(history, 14, StableRNG(4))
end
