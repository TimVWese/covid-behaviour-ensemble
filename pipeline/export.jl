# Stage 5: export figures for use in manuscript. `figures.toml` says which files exist and what columns they
# carry; this file knows only how to read a stage's output and how to shape it. To change a
# figure, edit the manifest. To compute something new, add a source here.
#
#   julia --project=. pipeline/export.jl [--smoke] [Country ...]
#   julia --project=. pipeline/export.jl --publish    # mirror into the thesis tree

include(joinpath(@__DIR__, "setup.jl"))
using SHA: sha256
using Statistics: quantile

const MANIFEST = TOML.parsefile(joinpath(@__DIR__, "figures.toml"))
const THESIS = MANIFEST["publish"]["destination"]
const MEMBER_ORDER = MANIFEST["member_order"]

"Countries exported, in the manifest's order: those named on the command line, or all of them."
const EXPORTED = let named = filter(a -> !startswith(a, "--"), ARGS)
    order = MANIFEST["country_order"]
    isempty(named) ? order : sort(COUNTRIES; by = c -> something(findfirst(==(c), order), length(order) + 1))
end

"The order arms are reported in: what we ran, then what we could have run in hindsight."
const ARM_ORDER = ["base_model", "uniform", HEADLINE, "best_single", "hindsight"]

stage(kind, country, stem) = joinpath(forecast_dir(kind, country), stem)
read_stage(kind, country, stem) = CSV.read(stage(kind, country, stem), DataFrame)
have(kind, country, stem) = isfile(stage(kind, country, stem))

"Origins whose score window closes inside the training period — the ones the chapter reports."
scored(frame) = filter(r -> r.origin + Day(r.horizon - 1) <= TRAIN_END, frame)
geomean(x) = exp(mean(log.(x)))

"Percentile interval of a mean, bootstrapped over the origins it averages."
function bootstrap_interval(x, rng)
    means = [mean(rand(rng, x, length(x))) for _ in 1:BOOTSTRAP_DRAWS]
    tail = (1 - BOOTSTRAP_LEVEL) / 2
    return (quantile(means, tail), quantile(means, 1 - tail))
end

# ---- sources ----------------------------------------------------------------
# Each returns one tidy table for one country, or `nothing` when its stage has not run.

function insample_fits(country)
    have("insample", country, "fits/metrics.csv") || return nothing
    metrics = read_stage("insample", country, "fits/metrics.csv")
    return reduce(vcat, begin
        frame = read_stage("insample", country, "fits/$(name).csv")
        frame.model .= name
        frame
    end for name in metrics.model)
end

function insample_pooled(country)
    have("insample", country, "pooled/metrics.csv") || return nothing
    metrics = read_stage("insample", country, "pooled/metrics.csv")
    return reduce(vcat, begin
        frame = read_stage("insample", country, "pooled/$(name).csv")
        frame.weighting .= name
        frame
    end for name in metrics.weighting)
end

headline(frame) = scored(filter(r -> r.weighting == HEADLINE && r.horizon == HORIZON, frame))

function rolling_bands(country)
    have("rolling", country, "bands.csv") || return nothing
    frame = filter(r -> r.origin + Day(HORIZON - 1) <= TRAIN_END,
                   read_stage("rolling", country, "bands.csv"))
    return sort!(frame, [:origin, :date])
end

"Shares as one wide row per origin: the member columns are what the figure's macro reads."
function wide_by_member(frame, names, value)
    wide = unstack(select(frame, [:origin, :member, value]), :origin, :member, value)
    sort!(wide, :origin)
    ordered = select(wide, vcat([:origin], Symbol.(names)))
    insertcols!(ordered, 1, :idx => 0:nrow(ordered)-1)
    return ordered
end

rolling_weights(country) = have("rolling", country, "weights.csv") ?
    wide_by_member(headline(read_stage("rolling", country, "weights.csv")),
                   [m.name for m in candidates(country)], :weight) : nothing

rolling_skill(country) = have("rolling", country, "skill.csv") ?
    select(headline(read_stage("rolling", country, "skill.csv")),
           [:origin, :rwis, :wis_naive]) : nothing

rolling_ground_truth(country) = have("rolling", country, "ground_truth.csv") ?
    filter(:date => <=(TRAIN_END), read_stage("rolling", country, "ground_truth.csv")) : nothing

function attribution_split(country)
    have("attribution", country, "error_split.csv") || return nothing
    return sort!(scored(filter(:horizon => ==(HORIZON),
                               read_stage("attribution", country, "error_split.csv"))), :origin)
end

function attribution_shares(country, horizon = HORIZON)
    have("attribution", country, "shapley.csv") || return nothing
    frame = filter(:horizon => ==(horizon), read_stage("attribution", country, "shapley.csv"))
    frame.member, frame.weight = frame.player, frame.learned_share
    # The base model is in every coalition, so it is not a player and has no share here.
    return wide_by_member(scored(frame), [m.name for m in members(country)], :weight)
end

"""
    attribution_means(country)

Per member, the Shapley value it realised against the one available in hindsight, averaged
over origins, with a paired bootstrap interval on the shortfall. A bar crossing zero means
that member's shortfall is not individually resolvable, which is itself part of the result.
"""
function attribution_means(country)
    have("attribution", country, "shapley.csv") || return nothing
    frame = scored(filter(:horizon => ==(HORIZON), read_stage("attribution", country, "shapley.csv")))
    rng = StableRNG(SEED)
    rows = map(collect(groupby(frame, [:player, :category]))) do group
        lo, hi = bootstrap_interval(group.hindsight .- group.learned, rng)
        (player = first(group.player), category = first(group.category),
         phi_learned = mean(group.learned), phi_hindsight = mean(group.hindsight),
         gap_mean = mean(group.hindsight .- group.learned), gap_lo = lo, gap_hi = hi,
         n_origins = nrow(group))
    end
    table = DataFrame(rows)
    order = Dict(name => i for (i, name) in enumerate(MEMBER_ORDER))
    sort!(table, :player; by = player -> order[player])
    insertcols!(table, 1, :idx => 0:nrow(table)-1)
    return table
end

"""
    skill_table()

One row per country and horizon: each arm's geometric-mean WIS relative to the naive reference
as `rwis_<arm>`, and for the headline rule how often it beats that reference and its interval
coverage. `wis_naive` is the naive reference's geometric-mean WIS. `n_shapley_leaders` counts
the distinct members that have the largest learned Shapley value at some origin. Over the
(peak, origin) pairs, `n_peak_pairs` counts them and `peak_cov50`, `peak_cov95` and `peak_turn`
count those whose peak height the headline covers and whose turn it forecasts; the
`_naive` and `_base_model` columns count the same for those arms.
"""
function skill_table()
    rows = NamedTuple[]
    for country in EXPORTED
        have("attribution", country, "arms.csv") || continue
        shapley = scored(read_stage("attribution", country, "shapley.csv"))
        leaders(h) = length(unique(g.player[argmax(g.learned)]
                                   for g in groupby(filter(:horizon => ==(h), shapley), :origin)))
        peaks = have("peaks", country, "peaks.csv") ? read_stage("peaks", country, "peaks.csv") : nothing
        function peak_counts(h)
            at(arm) = isnothing(peaks) ? DataFrame(cov50 = Bool[], cov95 = Bool[], turn = Bool[]) :
                                         filter(r -> r.horizon == h && r.arm == arm, peaks)
            counts(arm, suffix) = (Symbol("peak_cov50", suffix) => count(at(arm).cov50),
                                   Symbol("peak_cov95", suffix) => count(at(arm).cov95),
                                   Symbol("peak_turn", suffix) => count(at(arm).turn))
            return (; n_peak_pairs = nrow(at(HEADLINE)), counts(HEADLINE, "")...,
                    counts("naive", "_naive")..., counts("base_model", "_base_model")...)
        end
        for group in groupby(scored(read_stage("attribution", country, "arms.csv")), :horizon; sort = true)
            arm(name) = filter(:arm => ==(name), group)
            lead = arm(HEADLINE)
            push!(rows, (; country, horizon = first(group.horizon), n_origins = nrow(lead),
                         wis_naive = geomean(lead.wis_naive),
                         (Symbol("rwis_", name) => geomean(arm(name).wis ./ arm(name).wis_naive)
                          for name in ARM_ORDER)...,
                         frac_beats_naive = mean(lead.wis .< lead.wis_naive),
                         (coverage_column(c) => mean(lead[!, coverage_column(c)])
                          for c in INTERVALS)...,
                         n_shapley_leaders = leaders(first(group.horizon)),
                         peak_counts(first(group.horizon))...))
        end
    end
    return DataFrame(rows)
end

"Per-origin rWIS of every weighting rule, every country and horizon, on the scored origins."
skill_origins() = reduce(vcat, [sort!(scored(read_stage("rolling", country, "skill.csv")),
                                      [:horizon, :weighting, :origin])
                                for country in EXPORTED if have("rolling", country, "skill.csv")])

const PHASES = ["rising", "peaking", "falling", "flat"]
const PHASE_CHANGE = 0.2    # log change over 14 days that separates rising and falling from flat

"""
    origin_phase(horizon, origin, truth, peak_origins)

`peaking` if a peak lies in the score window; otherwise `rising`, `falling` or `flat` by the log
change of the observations from the window's first to its last day against
±`PHASE_CHANGE`·horizon/14.
"""
function origin_phase(horizon, origin, truth, peak_origins)
    origin in peak_origins && return "peaking"
    window = filter(r -> origin <= r.date <= origin + Day(horizon - 1), truth)
    change, threshold = log(last(window.hosp) / first(window.hosp)), PHASE_CHANGE * horizon / 14
    return change > threshold ? "rising" : change < -threshold ? "falling" : "flat"
end

"""
    phase_shares(horizon, φ = :learned) -> DataFrame

Per member and phase, pooled over the scored origins of every country: the mean of the Shapley
value `φ` (`:learned` or `:hindsight`) normalised per origin, how many origins the member has
the largest share at, whether that count is the phase's highest, and how many origins and
countries the phase holds.
"""
function phase_shares(horizon, φ = :learned; digits = 4)
    shares = Dict(p => Vector{Float64}[] for p in PHASES)
    countries = Dict(p => Set{String}() for p in PHASES)
    for country in EXPORTED
        have("attribution", country, "shapley.csv") || continue
        truth = rolling_ground_truth(country)
        peak_origins = have("peaks", country, "peaks.csv") ?
            Set(filter(r -> r.horizon == horizon && r.arm == HEADLINE,
                       read_stage("peaks", country, "peaks.csv")).origin) : Set{Date}()
        frame = scored(filter(:horizon => ==(horizon), read_stage("attribution", country, "shapley.csv")))
        for g in groupby(frame, :origin; sort = true)
            phase = origin_phase(horizon, first(g.origin), truth, peak_origins)
            share = Dict(zip(g.player, normalised_shares(g[!, φ])))
            push!(shares[phase], [share[m] for m in MEMBER_ORDER])
            push!(countries[phase], country)
        end
    end
    rows = NamedTuple[]
    for (i, member) in enumerate(MEMBER_ORDER), (j, phase) in enumerate(PHASES)
        at = shares[phase]
        leads = [count(s -> argmax(s) == k, at) for k in eachindex(MEMBER_ORDER)]
        push!(rows, (member_idx = i - 1, member, phase_idx = j - 1, phase,
                     share = let share = mean(s[i] for s in at)
                         isnothing(digits) ? share : round(share, digits = digits)
                     end, n_leads = leads[i],
                     leader = Int(leads[i] == maximum(leads)), n_origins = length(at),
                     n_countries = length(countries[phase])))
    end
    return DataFrame(rows)
end

include(joinpath(@__DIR__, "headline.jl"))

const SOURCES = Dict(
    "insample.fits" => insample_fits,
    "insample.fit_metrics" => country -> have("insample", country, "fits/metrics.csv") ?
                                          read_stage("insample", country, "fits/metrics.csv") : nothing,
    "insample.pooled" => insample_pooled,
    "insample.pooled_metrics" => country -> have("insample", country, "pooled/metrics.csv") ?
                                             read_stage("insample", country, "pooled/metrics.csv") : nothing,
    "rolling.bands" => rolling_bands,
    "rolling.weights" => rolling_weights,
    "rolling.skill" => rolling_skill,
    "rolling.ground_truth" => rolling_ground_truth,
    "attribution.split" => attribution_split,
    "attribution.shares" => attribution_shares,
    "attribution.means" => attribution_means,
    "attribution.arms" => country -> have("attribution", country, "arms.csv") ?
                                      scored(read_stage("attribution", country, "arms.csv")) : nothing,
    "table.skill" => _ -> skill_table(),
    "table.skill_origins" => _ -> skill_origins(),
    "attribution.shares_long" => country -> attribution_shares(country, last(HORIZONS)),
    "table.phase_shares_short" => _ -> phase_shares(first(HORIZONS)),
    "table.phase_shares_long" => _ -> phase_shares(last(HORIZONS)),
    "table.phase_shares_hindsight_short" => _ -> phase_shares(first(HORIZONS), :hindsight),
    "table.phase_shares_hindsight_long" => _ -> phase_shares(last(HORIZONS), :hindsight),
    "table.peaks" => _ -> reduce(vcat, [read_stage("peaks", country, "peaks.csv")
                                        for country in EXPORTED if have("peaks", country, "peaks.csv")]))

# ---- the manifest engine ----------------------------------------------------
"Substitute a panel's country into its output path, in both the lowercase and display forms."
destination(root, path, country) =
    joinpath(root, replace(path, "{country}" => lowercase(country), "{Country}" => country))

"Write one table, ordered down to exactly the columns the figure reads."
function write_long(path, frame, panel)
    mkpath(dirname(path))
    CSV.write(path, select(frame, Symbol.(panel["columns"])))
end

"Write one file per value of `split_by`, plus the index the figure iterates over."
function write_split(dir, frame, panel)
    mkpath(dir)
    key = Symbol(panel["split_by"])
    groups = sort(unique(frame[!, key]))
    for value in groups
        write_long(joinpath(dir, "$(value).csv"), filter(key => ==(value), frame), panel)
    end
    CSV.write(joinpath(dir, "index.csv"), DataFrame(:idx => 0:length(groups)-1, key => groups))
end

"""
    export_figures(root) -> Vector{String}

Every panel the manifest declares, for every country it applies to. A panel whose stage has
not run yet is skipped by name rather than failing, so this is safe to run mid-campaign.
"""
function export_figures(root::AbstractString)
    skipped = String[]
    for panel in MANIFEST["panel"]
        countries = panel["countries"] == "all" ? EXPORTED : panel["countries"]
        for country in countries
            frame = SOURCES[panel["source"]](country)
            if isnothing(frame) || isempty(frame)
                push!(skipped, "$(panel["id"]) ($country)")
                continue
            end
            target = destination(root, panel["out"], country)
            panel["layout"] == "split" ? write_split(target, frame, panel) :
                write_long(target, frame, panel)
        end
    end
    return skipped
end

"Hash of `setup.toml` and `values.toml`, which the source digest does not cover: they decide the roster, windows and values."
setup_digest() = bytes2hex(sha256(join(read(joinpath(SETUP_DIR, f), String) for f in ("setup.toml", "values.toml"))))[1:16]

"A record of what this export is, written beside it so a published tree is never anonymous."
function write_provenance(root, skipped)
    open(joinpath(root, "setup.md"), "w") do io
        println(io, "# Export ", Dates.now())
        println(io, "\nsource digest: `", source_digest(), "`")
        println(io, "setup digest: `", setup_digest(), "`")
        println(io, "budget: `", BUDGET, "`\ncountries: ", join(EXPORTED, ", "))
        println(io, "roster: ", join([m.name for m in candidates(first(EXPORTED))], ", "))
        println(io, "\nskipped panels: ", isempty(skipped) ? "none" : join(skipped, ", "))
        println(io, "\npeaks: local maxima of the centred ", PEAK_SMOOTHING, "-day mean of the observations ",
                "(no value at the edge days), at least ", PEAK_DISTANCE, " days apart and with a prominence of at ",
                "least ", PEAK_PROMINENCE, " times its maximum; a (peak, origin) pair is every scored origin ",
                "whose score window contains the peak.")
        println(io, "\nphases: an origin is `peaking` if it forms a (peak, origin) pair at that horizon L; ",
                "otherwise `rising`, `falling` or `flat` as log(H(T+L-1)/H(T)) of the observations is above ",
                PHASE_CHANGE, "·L/14, below its negative, or between. phase_shares_L* average the learned ",
                "Shapley values normalised per origin, phase_shares_hindsight_L* the hindsight ones.")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    root = output("exports", SMOKE ? "smoke" : "full")
    # Wiping first is what makes a removed panel actually disappear from the published tree.
    rm(root; recursive = true, force = true)
    mkpath(root)
    skipped = export_figures(root)
    CSV.write(joinpath(root, "headline.csv"), headline_table())
    write_provenance(root, skipped)
    println("exported to ", root)
    isempty(skipped) || println("skipped: ", join(skipped, ", "))

    if "--publish" in ARGS
        isempty(skipped) || error("refusing to publish: $(length(skipped)) panel(s) were skipped")
        run(`rsync -a --delete --itemize-changes $(root)/ $(expanduser(THESIS))/`)
        println("published to ", THESIS)
    else
        println("dry run — pass --publish to mirror into ", THESIS)
    end
end
