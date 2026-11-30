@testitem "Shapley values decompose the total exactly" begin
    using HierarchicalCovidBehaviour: shapley, coalitions, members_in, mask_of

    @test coalitions(3) == 0:7 |> collect
    @test members_in(0b101, 3) == [1, 3]
    @test mask_of([1, 3]) == 0b101

    # An additive game hands each player exactly its own contribution.
    own = [3.0, 1.0, 2.0]
    additive(mask) = sum(own[members_in(mask, 3)]; init = 0.0)
    @test shapley(additive, 3) ≈ own

    # A game with interaction still adds up to the grand coalition's value.
    interacting(mask) = additive(mask) + (count_ones(mask) == 3 ? 5.0 : 0.0)
    φ = shapley(interacting, 3)
    @test sum(φ) ≈ interacting(0b111) - interacting(0)
    @test all(φ .> own)                    # the surplus is shared out, not dropped
end

@testitem "hindsight weights are a ceiling on the learned ones" begin
    using HierarchicalCovidBehaviour: Stacking, member_weights, optimum_on_window, mean_wis,
                                      normalise
    using StableRNGs

    levels = [0.025, 0.05, 0.25, 0.75, 0.95, 0.975]
    rule = Stacking(anchor_days = 0)
    rng = StableRNG(8)
    # One member fits the weight window, the other fits the score window: exactly the
    # situation in which choosing out of sample costs something.
    weight_observed = fill(100.0, 5)
    test_observed = fill(300.0, 5)
    a = 100.0 .+ 2.0 .* randn(rng, 10, 40)
    b = 300.0 .+ 2.0 .* randn(rng, 10, 40)

    learned = member_weights(rule, [a[1:5, :], b[1:5, :]], weight_observed, levels)
    hindsight = optimum_on_window(rule, [a[6:10, :], b[6:10, :]], test_observed, levels,
                               [normalise(w) for w in learned],
                               normalise([sum(w) for w in learned]))

    pooled = vcat(a[6:10, :], b[6:10, :])
    pooled = hcat(a[6:10, :], b[6:10, :])
    @test mean_wis(pooled, reduce(vcat, hindsight), test_observed, levels) <=
          mean_wis(pooled, reduce(vcat, learned), test_observed, levels)
end
