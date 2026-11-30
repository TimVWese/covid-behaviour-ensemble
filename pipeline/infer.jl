# Stage 1: fit every window the figures need. Computaionally expensive. It writes only caches,
# so it is resumable, and interrupting it loses at most one fit.
#
#   julia --project=. -t auto pipeline/infer.jl [--smoke] [Country ...]

include(joinpath(@__DIR__, "setup.jl"))
using Base.Threads: @spawn, Atomic, atomic_add!

"""
    fit_jobs(country) -> Vector{Tuple}

Every `(window, candidate)` the figures need: the whole training period once, and then each
forecast origin's cutoff — the one that leaves its weight window unseen. Nothing is chained
between origins, so these are independent of each other and of the order they are run in.
"""
function fit_jobs(country::AbstractString)
    training = train_start(country):Day(1):TRAIN_END
    cutoffs = [windows(country, origin, HORIZON).train for origin in origins(country)]
    return [(window, model) for window in vcat([training], cutoffs)
            for model in candidates(country)]
end

"""
    infer(country)

Fit every job, in parallel. Each fit holds no state the others can see — the parameters are
rebuilt per solve rather than shared through a buffer — so the only coordination needed is the
progress counter.

One task per fit, rather than one per thread: fits differ in cost by more than an order of
magnitude, so a thread handed a fixed block of them would sit on the slow ones while the rest
of the machine idled. Longest windows are queued first, which keeps the expensive fits off the
end of the run.
"""
function infer(country::AbstractString)
    jobs = sort(fit_jobs(country); by = job -> -length(first(job)))
    done = Atomic{Int}(0)
    started = time()
    println(country, ": ", length(jobs), " fits over ", length(origins(country)) + 1,
            " windows, on ", Threads.nthreads(), " threads")
    flush(stdout)

    @sync for (window, model) in jobs
        @spawn begin
            (; hosp, population) = reported(country, window)
            elapsed = @elapsed fit(model, country, window, population, hosp;
                                   budget = BUDGET, ess_days = ESS_DAYS, seed = SEED,
                                   cache = cache_dir())
            atomic_add!(done, 1)
            println(country, " [", lpad(done[], 3), "/", length(jobs), "] ",
                    rpad(model.name, 22), last(window), "  ",
                    lpad(round(elapsed, digits = 1), 7), "s")
            flush(stdout)
        end
    end
    println(country, ": done in ", round((time() - started) / 60, digits = 1), " min")
    flush(stdout)
end

foreach(infer, COUNTRIES)
