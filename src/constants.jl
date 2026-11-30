# Global numbers for the framework. Experiments are configured in `setup/*.toml`.

const EPSILON = sqrt(eps(Float64))

# ---- compartments -----------------------------------------------------------
"ODE state layout: the five epidemiological states, then one slot per behavioural state."
const STATE_INDEX = (S = 1, I = 2, R = 3, P = 4, H = 5)
const N_EPI_STATES = 5
const LIVE_STATES = 1:5          # S+I+R+P+H — the denominator of every prevalence
const OBSERVED_STATE = STATE_INDEX.H
const INFECTIOUS = [STATE_INDEX.I]

# ---- time and observation ---------------------------------------------------
const START_DATE = Date(2020, 1, 1)   # t = 0
const DAYS_PER_YEAR = 365.25
"Variance floor of the observation model: `Var = μ + NOISE_FLOOR`."
const NOISE_FLOOR = 10.0

# ---- behaviour --------------------------------------------------------------
"Infectious prevalence at a typical wave peak: the reference every endogenous driver is scaled to."
const REF_I = 0.01
"Rise timescale of every endogenous memory state (days); the fall uses the fitted `τ_down`."
const TAU_RISE = 0.1

# ---- solver -----------------------------------------------------------------
const ODE_MAXITERS = 5_000
const ODE_TOLERANCE = (reltol = 1e-5, abstol = 1e-8)
"Signal-driven curves are piecewise linear in `t`, so they need a tighter solve and day tstops."
const SIGNAL_ODE_TOLERANCE = (reltol = 1e-8, abstol = 1e-11)
"Days a fit must stay solvable past its window before its draws may be used as forecasts."
const FEASIBILITY_EXTRA_DAYS = 21

# ---- inference --------------------------------------------------------------
const OUTER_ITERATIONS = 10       # Fminbox barrier restarts per start
const INNER_ITERATIONS = 500      # L-BFGS iterations per barrier restart
const WALKER_JITTER = 0.05
const WALKER_LOGP_TOLERANCE = 50.0

# ---- scoring ----------------------------------------------------------------
const REDUCTION_BAND = (0.025, 0.975)
const STACKING_ITERATIONS = 300
"""
Smallest share the stacker may open its search on. A member can score so much worse than the
rest that its opening share underflows to exactly zero; `log(0)` then puts `-Inf` in the
simplex, whose first reflection is `NaN`.
"""
const MIXTURE_FLOOR = 1e-12

# ---- reporting --------------------------------------------------------------
const BOOTSTRAP_DRAWS = 2000
const BOOTSTRAP_LEVEL = 0.95

# ---- what a cached fit depends on -------------------------------------------
"""
The constants a fitted posterior depends on. Their VALUES enter every cache key, alongside
the text of the files that do the fitting, so changing one of them invalidates the caches on
its own. Constants that only affect reporting are deliberately absent: adding one should not
cost a refit. A new constant read by the model or the sampler belongs in this tuple.
"""
const FIT_CONSTANTS = (EPSILON, NOISE_FLOOR, REF_I, TAU_RISE, ODE_MAXITERS, ODE_TOLERANCE,
                       SIGNAL_ODE_TOLERANCE, FEASIBILITY_EXTRA_DAYS, OUTER_ITERATIONS,
                       INNER_ITERATIONS, WALKER_JITTER,
                       STATE_INDEX, N_EPI_STATES, LIVE_STATES, OBSERVED_STATE, INFECTIOUS,
                       START_DATE, DAYS_PER_YEAR)
