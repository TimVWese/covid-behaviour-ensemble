# Export 2026-10-26T14:55:02.955

source digest: `7996263047fe0d12`
setup digest: `ec577d5348b5c667`
budget: `(multistart = 32, iterations = 2500, warmup = 1000, draws = 250, walker_pairs_per_dim = 1.25)`
countries: Belgium, Sweden, Peru, Italy, Netherlands, Australia, Canada, Luxembourg, Estonia, France, Portugal, Israel
roster: Sine, Stringency, Mobility, HospitalisationMemory, NormCompliance, ComplianceFatigue, FadingImitation, FadingCompartmentalAwareness, SIPHR

skipped panels: none

peaks: local maxima of the centred 7-day mean of the observations (no value at the edge days), at least 60 days apart and with a prominence of at least 0.25 times its maximum; a (peak, origin) pair is every scored origin whose score window contains the peak.

phases: an origin is `peaking` if it forms a (peak, origin) pair at that horizon L; otherwise `rising`, `falling` or `flat` as log(H(T+L-1)/H(T)) of the observations is above 0.2·L/14, below its negative, or between. phase_shares_L* average the learned Shapley values normalised per origin, phase_shares_hindsight_L* the hindsight ones.
