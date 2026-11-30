# The SIPHR backbone. State is `[S, I, R, P, H]` followed by the member's
# behavioural states. Only `I` transmits; only `H` is observed.

"Every parameter the ODE reads: the member's own, plus the transition rates they imply."
ode_parameters(m::Member, θ) = (p = parameters(m, θ); merge(p, rates(p)))

"""
    epidemic(member, country, until) -> (du, u, p, t) -> nothing

Right-hand side of `member`'s ODE: an SIPHR backbone whose transmission is scaled by
`1 - f(u, p, t)`, followed by the member's own behavioural states. Observed signals are read
up to `until` and held at that day's value after it.
"""
function epidemic(m::Member, country::AbstractString, until::Date)
    (; reduction, integrate!, live) = behaviour(m, country, until)
    return function (du, u, p, t)
        force = p.β * (1 - reduction(u, p, t)) * prevalence(u, INFECTIOUS, live)
        du[1] = -force * u[1]
        du[2] = force * u[1] - (p.IR + p.IP) * u[2]
        du[3] = p.IR * u[2] + p.HR * u[5]
        du[4] = p.IP * u[2] - p.PH * u[4]
        du[5] = p.PH * u[4] - p.HR * u[5]
        integrate!(du, u, p, t, p.β)
        return nothing
    end
end

"The seed sits entirely in `I`; everyone else is susceptible and behaviour starts at rest."
function initial_state(p, population, n_states)
    u0 = zeros(N_EPI_STATES + n_states)
    u0[STATE_INDEX.I] = p.i₀ * population
    u0[STATE_INDEX.S] = population - u0[STATE_INDEX.I]
    return u0
end

"Signal-driven families are piecewise linear in `t`, so they need day stops and a tighter solve."
solver_options(m::Member, t_span) = solver_options(Val(m.curve), t_span)
solver_options(::Val, _) = ODE_TOLERANCE
solver_options(::Val{:exogenous}, t_span) =
    (; SIGNAL_ODE_TOLERANCE..., tstops = collect(ceil(t_span[1]):floor(t_span[2])))

# One template problem per simulator; `remake` swaps in each draw's parameters and seed.
function ode_template(m::Member, country::AbstractString, t_span, until::Date)
    (; n_states) = behaviour(m, country, until)
    return ODEProblem{true,FullSpecialize}(epidemic(m, country, until),
                                           zeros(N_EPI_STATES + n_states), t_span)
end

function solve_states(template, m::Member, θ, population, n_states, t_span, saveat, save_idxs)
    p = ode_parameters(m, θ)
    return solve(remake(template; p, u0 = initial_state(p, population, n_states)), Tsit5();
                 saveat, save_idxs, maxiters = ODE_MAXITERS, verbose = None(),
                 solver_options(m, t_span)...)
end

"A solve that finished, covered every day asked for, and stayed finite and nonnegative."
usable(sol, n) = successful_retcode(sol) && length(sol.u) == n && all(x -> isfinite(x) && x >= 0, sol.u)

"""
    simulator(member, country, dates, population, until) -> θ -> Vector or nothing

A reusable solve of `member` over `dates`, reading observed signals up to `until`. Returns
daily hospital occupancy for the fitted parameters `θ`, or `nothing` when the solve fails or
leaves the physical range — so an unusable draw is a value to test, never an exception to
catch.
"""
function simulator(m::Member, country::AbstractString, dates::AbstractVector{Date}, population::Real,
                   until::Date)
    (; n_states) = behaviour(m, country, until)
    t_span = (date_to_t(first(dates)), date_to_t(last(dates)))
    saveat = t_span[1]:1.0:t_span[2]
    template = ode_template(m, country, t_span, until)
    n = length(dates)
    return function (θ)
        sol = solve_states(template, m, θ, population, n_states, t_span, saveat, OBSERVED_STATE)
        return usable(sol, n) ? sol.u : nothing
    end
end

"""
    reduction_simulator(member, country, dates, population, until) -> θ -> Vector or nothing

As [`simulator`](@ref), but returning the transmissibility reduction `f(t) ∈ [0,1]` over
`dates`. It needs the full state, because a behavioural family reads its own.
"""
function reduction_simulator(m::Member, country::AbstractString, dates::AbstractVector{Date},
                             population::Real, until::Date)
    (; reduction, n_states) = behaviour(m, country, until)
    t_span = (date_to_t(first(dates)), date_to_t(last(dates)))
    saveat = t_span[1]:1.0:t_span[2]
    template = ode_template(m, country, t_span, until)
    n = length(dates)
    return function (θ)
        sol = solve_states(template, m, θ, population, n_states, t_span, saveat, nothing)
        # Behavioural states may legitimately be negative, so only finiteness is required here.
        (successful_retcode(sol) && length(sol.u) == n && all(u -> all(isfinite, u), sol.u)) ||
            return nothing
        p = ode_parameters(m, θ)
        return [reduction(sol.u[k], p, sol.t[k]) for k in 1:n]
    end
end
