# Univariate Example

```@example
using AverageShiftedHistograms, Plots

y = randn(100_000)

o = ash(y; rng = -5:.2:5)

xy(o)  # return (rng, density)

plot(plot(o), plot(o; hist=false), layout=(2,1))

savefig("univariateplot.svg"); nothing # hide
```
![](univariateplot.svg)

## Weighted Observations

Pass weights as a `StatsBase.AbstractWeights` to give each observation its own nonnegative weight.
Only the relative sizes of the weights matter to the density.

```julia
using AverageShiftedHistograms, StatsBase

y = randn(100_000)
w = rand(100_000)

o = ash(y, weights(w); rng = -5:.2:5)

push!(o, 0.3, 2.5)        # one more observation with weight 2.5
ash!(o, randn(10), weights(rand(10)))
```
