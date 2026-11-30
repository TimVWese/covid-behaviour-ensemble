# Output data for tables and figures in manuscript
"Column name of a quantile level: `0.025` becomes `q025`."
quantile_column(q::Real) = Symbol("q", lpad(round(Int, 1000q), 3, '0'))

"""
    band_frame(dates, b, levels) -> DataFrame

One row per day of a weighted draw pool: `date`, the median, and one column per level in
`levels`. This is the shape of every fitted and forecast band in the figures. The weighted
mean and standard deviation are deliberately not carried — the median is the published
central line, and the fan already states the spread.
"""
function band_frame(dates, b, levels)
    frame = DataFrame(date = collect(dates), median = b.median)
    for q in levels
        frame[!, quantile_column(q)] = b.quantiles[q]
    end
    return frame
end

"""
    add_reduction!(frame, r) -> DataFrame

Append the transmissibility-reduction band `f(t)` to a [`band_frame`](@ref), under the
`red_lo`/`red_median`/`red_hi` names the in-sample figure reads.
"""
function add_reduction!(frame::DataFrame, r)
    frame.red_lo, frame.red_median, frame.red_hi = r.lo, r.median, r.hi
    return frame
end

"""
    reduction_band(pool, weights) -> (; lo, median, hi)

Per-day median and [`REDUCTION_BAND`](@ref) interval of a reduction-curve pool, under the
same weights as the trajectories they came from.
"""
function reduction_band(pool::AbstractMatrix, weights::AbstractVector)
    lo, hi = REDUCTION_BAND
    at = [quantiles_of(view(pool, t, :), weights) for t in axes(pool, 1)]
    return (lo = [q(lo) for q in at], median = [q(0.5) for q in at], hi = [q(hi) for q in at])
end
