# A behavioural layer is three things: a reduction `f(u, p, t) ∈ [0,1]` scaling
# transmission, some extra ODE states appended after the epidemiological five, and an
# integrator advancing them. Adding a family is one `behaviour` method.

"Share of the live population held in `states`."
prevalence(u, states, live) = clamp(sum(@view u[states]) / sum(@view u[live]), 0, 1)

@inline logistic(z) = inv(1 + exp(-z))
"Exponential saturation, mapping a nonnegative response onto `[0, 1)`."
@inline expsat(s) = -expm1(-s)
"`tanh(R)/R`, including the removable singularity at `R = 0` where it is 1."
@inline tanh_ratio(R) = R <= EPSILON ? one(R) : tanh(R) / R
"Leaky integrator with an asymmetric timescale: [`TAU_RISE`](@ref) up, the fitted `τ_down` down."
@inline leak(driver, z, τ_down) = (driver - z) / (driver > z ? TAU_RISE : τ_down)
"Adoption `x` recovered from its state `w = log(1-x)`, which cannot round up to `x = 1`."
@inline adoption(w) = -expm1(w)
"Signal below `ψ` reads as none; what is left is rescaled back onto `[0, 1]`."
@inline function deadzone(v, ψ)
    ψ = clamp(ψ, zero(ψ), oneunit(ψ) - EPSILON)
    return max(zero(v), v - ψ) / (1 - ψ)
end

const NO_STATES = (du, u, p, t, β) -> nothing
const NO_REDUCTION = (u, p, t) -> zero(eltype(u))

"""
    behaviour(member, country, until) -> (; reduction, integrate!, n_states, live)

The behavioural layer of `member`. `reduction(u, p, t) ∈ [0,1]` scales transmission,
`integrate!(du, u, p, t, β)` advances the `n_states` behavioural states that follow the
epidemiological five, and `live` indexes the states counted as population.

`country` and `until`, the last day an observed signal is known, are only read by families
driven by such a signal. Add a family by adding one method for its `Val`; nothing downstream
changes.
"""
behaviour(m::Member, country::AbstractString, until::Date) =
    behaviour(Val(m.curve), m, country, until)

# ---- no behaviour -----------------------------------------------------------
behaviour(::Val{:none}, ::Member, ::AbstractString, ::Date) =
    (reduction = NO_REDUCTION, integrate! = NO_STATES, n_states = 0, live = LIVE_STATES)

# ---- phenomenological -------------------------------------------------------
# `A·(1 + sin(ω(t-φ)))/2` in Cartesian form: `(p, q)` carries both amplitude and phase,
# with `A = tanh(√(p²+q²)) < 1` by construction, so no bound on the amplitude is needed.
function behaviour(::Val{:sine}, ::Member, ::AbstractString, ::Date)
    ω = 2π / DAYS_PER_YEAR
    reduction = (u, p, t) -> begin
        R = hypot(p.p, p.q)
        scale = tanh_ratio(R)
        return (tanh(R) + scale * p.p * sin(ω * t) - scale * p.q * cos(ω * t)) / 2
    end
    return (; reduction, integrate! = NO_STATES, n_states = 0, live = LIVE_STATES)
end

# ---- endogenous: driven by a compartment ------------------------------------
# The gain-scaled, reference-normalised driver, remembered asymmetrically. Shared by the
# two families that differ only in how they read that memory out.
function memory_integrator(driver, ref)
    return (du, u, p, t, β) ->
        du[end] = leak(p.σ * prevalence(u, driver, LIVE_STATES) / ref, u[end], p.τ_down)
end

function behaviour(::Val{:memory}, m::Member, ::AbstractString, ::Date)
    reduction = (u, p, t) -> p.A * expsat(u[end])
    return (; reduction, integrate! = memory_integrator(m.driver, driver_ref(m)),
            n_states = 1, live = LIVE_STATES)
end

# Adherence as a social norm: a logistic in the remembered driver, centred on the midpoint `z_c`
# and rescaled so that an absent driver means no reduction.
function behaviour(::Val{:norm_compliance}, m::Member, ::AbstractString, ::Date)
    reduction = (u, p, t) -> begin
        base = logistic(-p.z_c)
        return p.A * (logistic(u[end] - p.z_c) - base) / (1 - base)
    end
    return (; reduction, integrate! = memory_integrator(m.driver, driver_ref(m)),
            n_states = 1, live = LIVE_STATES)
end

# Memory `z`, damped by a fatigue state `x` charged by sustained adherence effort. Because
# `expsat(z)` saturates, a large driver leaves the reduction governed by `exp(-x)`, which
# falls — the one member whose `f` can decline while its driver rises.
function behaviour(::Val{:compliance_fatigue}, m::Member, ::AbstractString, ::Date)
    ref = driver_ref(m)
    z, x = N_EPI_STATES + 1, N_EPI_STATES + 2
    reduction = (u, p, t) -> p.A * expsat(u[z]) * exp(-u[x])
    integrate! = (du, u, p, t, β) -> begin
        du[z] = leak(p.σ * prevalence(u, m.driver, LIVE_STATES) / ref, u[z], p.τ_down)
        du[x] = p.k_F * expsat(u[z]) - p.r_F * u[x]
    end
    return (; reduction, integrate!, n_states = 2, live = LIVE_STATES)
end

# Adoption spreads by imitation against a fixed cost `χ`, with the payoff of adopting
# fading exponentially from 1 January 2020 on. `η` is a RATE, not a gain: it sets the
# timescale of the adoption dynamics, which is why it is not `σ` (see docs/provenance.md).
function behaviour(::Val{:fading_imitation}, m::Member, ::AbstractString, ::Date)
    ref = driver_ref(m)
    reduction = (u, p, t) -> p.A * adoption(u[end])
    integrate! = (du, u, p, t, β) -> begin
        driver = prevalence(u, m.driver, LIVE_STATES) / ref * exp(-p.μ * t)
        du[end] = -p.η * (adoption(u[end]) * (driver - p.χ) + driver)
    end
    return (; reduction, integrate!, n_states = 1, live = LIVE_STATES)
end

# Awareness is a compartment, not a curve: people leave `S` for an aware state `V` at a rate
# set by the driver, drift back at `γ`, and are still infectable there at `β(1-A)`. The
# reduction is zero because the mechanism acts through the flows, not through `f`.
function behaviour(::Val{:fading_awareness}, m::Member, ::AbstractString, ::Date)
    ref = driver_ref(m)
    V = N_EPI_STATES + 1
    live = vcat(LIVE_STATES, V)
    integrate! = (du, u, p, t, β) -> begin
        becoming = p.ν * u[STATE_INDEX.S] * prevalence(u, m.driver, live) / ref *
                   exp(-p.μ * t) - p.γ * u[V]
        breakthrough = β * (1 - p.A) * prevalence(u, INFECTIOUS, live) * u[V]
        du[STATE_INDEX.S] -= becoming
        du[STATE_INDEX.I] += breakthrough
        du[V] = becoming - breakthrough
    end
    return (; reduction = NO_REDUCTION, integrate!, n_states = 1, live)
end

# ---- exogenous: driven by an observed signal --------------------------------
"""
    daily_signal(country, name, until) -> t -> value

Linear interpolation of `country`'s daily `name` series, zero before it starts. After
`until`, the last day it is observed, the series holds its value of that day.
"""
function daily_signal(country::AbstractString, name::Symbol, until::Date)
    (; dates, values) = signal(country, name)
    last_t = date_to_t(last(dates))
    daily = zeros(Float64, Int(last_t) + 1)
    for (d, v) in zip(dates, values)
        daily[Int(date_to_t(d))+1] = v
    end
    known = Int(date_to_t(until)) + 1
    known < length(daily) && (daily[(known+1):end] .= daily[known])
    return function (t)
        (t < 0 || t >= last_t) && return 0.0
        i = floor(Int, t) + 1
        frac = t - floor(t)
        return (1 - frac) * daily[i] + frac * daily[i+1]
    end
end

# The dead-zoned signal, remembered with its own fitted rise and fall timescales.
function behaviour(::Val{:exogenous}, m::Member, country::AbstractString, until::Date)
    track = daily_signal(country, m.signal, until)
    reduction = (u, p, t) -> p.A * clamp(u[end], 0, 1)
    integrate! = (du, u, p, t, β) -> begin
        s = deadzone(track(t), p.ψ)
        du[end] = (s - u[end]) / (s > u[end] ? p.τ_up : p.τ_down)
    end
    return (; reduction, integrate!, n_states = 1, live = LIVE_STATES)
end
