# A candidate is data. One `Member` describes every roster entry, so
# downstream code never dispatches on which behavioural mechanism it is holding.

"""
    Member(; name, curve, driver, signal, category, fixed, priors)

One forecast candidate: the behavioural curve family `curve`, driven by compartment(s)
`driver`, with `fixed` parameters held constant and `priors` fitted. The fitted names are
`keys(priors)`, and that order is the parameter vector `θ` everywhere downstream. The
base model is the member whose `curve` is `:none`.
"""
@kwdef struct Member
    name::String
    curve::Symbol
    driver::Vector{Int}
    signal::Union{Symbol,Nothing}
    category::String
    fixed::NamedTuple
    priors::NamedTuple
end

Base.show(io::IO, m::Member) =
    print(io, "Member(", m.name, ", fits ", join(free_names(m), ", "), ")")

free_names(m::Member) = keys(m.priors)
n_free(m::Member) = length(m.priors)
distributions(m::Member) = values(m.priors)

"Every parameter of `m`, with the fitted ones taken from `θ` in `θ`'s own order."
parameters(m::Member, θ) = merge(m.fixed, NamedTuple{free_names(m)}(Tuple(θ)))

"The fitted parameters' support, which is also the box the optimiser searches."
bounds(m::Member) = (collect(minimum.(distributions(m))), collect(maximum.(distributions(m))))

logprior(m::Member, θ) = sum(logpdf(d, x) for (d, x) in zip(distributions(m), θ); init = 0.0)

"Nudge onto the open interval `(lo, hi)`, where densities stay finite."
open_clamp(x, lo, hi) = clamp(x, lo + EPSILON, hi - EPSILON)

"One starting point for the optimiser: a draw from each fitted parameter's own prior."
function sample_start(m::Member, rng)
    lo, hi = bounds(m)
    return [open_clamp(rand(rng, d), l, h) for (d, l, h) in zip(distributions(m), lo, hi)]
end

# ---- drivers ----------------------------------------------------------------
"Compartment index of `:S`, `:I`, `:H`, …; the driver a behavioural curve responds to."
driver_index(name::Symbol) = getproperty(STATE_INDEX, name)
driver_symbol(index::Integer) = keys(STATE_INDEX)[index]

"""
    driver_ref(member)

Prevalence of `member`'s driver that its response is measured against, so that `σ` is
dimensionless: [`REF_I`](@ref) for `I`, and for `H` the occupancy that `I = REF_I` sustains,
`REF_I·h·ϵ/δ`, from the member's pinned `h`, `ϵ` and `δ`.
"""
function driver_ref(m::Member)
    name = driver_symbol(only(m.driver))
    name === :I && return REF_I
    name === :H && return REF_I * m.fixed.h * m.fixed.ϵ / m.fixed.δ
    error("no reference prevalence for driver :$name")
end

# ---- rates ------------------------------------------------------------------
"""
    rates(p) -> NamedTuple

The rates implied by the epidemiological parameters in `p`: the transmission rate
`β = R₀/δ`, and the compartment transitions, where mean durations become rates and the
fraction `h` splits the outflow of `I` between the prehospital stage `P` and `R`.
"""
rates(p) = (β = p.R₀ / p.δ,
            IR = (1 - p.h) / p.δ,
            IP = p.h / p.δ,
            PH = inv(p.ω),
            HR = inv(p.ϵ))
