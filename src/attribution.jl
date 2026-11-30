"""
    coalitions(n) -> Vector{Int}

Every subset of `n` members, as bitmasks. The base model belongs to every coalition, so it is
not a player: mask `0` is the base model on its own.
"""
coalitions(n::Integer) = collect(0:(2^n-1))

"Indices of the members present in `mask`."
members_in(mask::Integer, n::Integer) = [i for i in 1:n if (mask >> (i - 1)) & 1 == 1]
"Bitmask holding exactly the members `indices`."
mask_of(indices) = foldl((m, i) -> m | (1 << (i - 1)), indices; init = 0)

"""
    shapley(value, n) -> Vector{Float64}

Exact Shapley values of `n` players for a characteristic function `value(mask)`. They sum to
`value(full) - value(empty)` by construction, so they decompose the total rather than
illustrate it.
"""
function shapley(value, n::Integer)
    share = [Float64(factorial(big(s)) * factorial(big(n - s - 1)) / factorial(big(n)))
             for s in 0:(n-1)]
    φ = zeros(n)
    for coalition in coalitions(n), i in 1:n
        (coalition >> (i - 1)) & 1 == 1 && continue
        φ[i] += share[count_ones(coalition)+1] *
                (value(coalition | (1 << (i - 1))) - value(coalition))
    end
    return φ
end

"""
    optimum_on_window(rule, pools, observed, levels, within, start)

`rule` fitted on the window it is scored on, with each member's draw weights pinned to
`within` and the search opened at the member weights `start`.
"""
optimum_on_window(rule::Stacking, pools, observed, levels, within, start) =
    combine(mixture(rule, pools, observed, levels, within, start), within, size.(pools, 2))

"Shares of the total, signed, so members can be compared when the totals cannot."
normalised_shares(φ) = φ ./ sum(abs, φ)
