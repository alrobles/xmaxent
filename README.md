# xmaxent

Fit a maximum entropy distribution to presence-only species records and
environmental background in R, using a C++17 core. The default `sequential`
optimizer preserves the Java Maxent reference path; OWL-QN, proximal Newton,
splines and grouped penalties are opt-in.

## Install version 0.1.0

From an R session with a C++17 toolchain:

```r
remotes::install_github("alrobles/xmaxent", ref = "v0.1.0")
```

## From a known niche to a wild species

The [recovery tutorial](https://alrobles.github.io/xmaxent/articles/species-recovery.html)
simulates a niche, samples records, compares the fitted and true maps,
and profiles a coefficient. It then fits an emerald-chinned hummingbird
from the bundled data and tests predictions in held-out geographic blocks.
The [executable article source](vignettes/articles/species-recovery.Rmd)
is also included in the repository.

```r
library(xmaxent)
habitat <- terra::rast(nrows = 10, ncols = 10, vals = rep(1:10, each = 10))
names(habitat) <- "temp"
set.seed(180)
sp <- maxent_vsp(habitat, optimum = c(temp = 6), breadth = c(temp = 2), n = 500)
features <- maxent_generate_features(sp$env_vals, types = c("linear", "quadratic"))
fs <- maxent_featured_space(nrow(sp$env_vals), sp$sample_indices, features)
fit <- maxent_fit(fs, optimizer = "newton")
mle <- maxent_refit(fs, fit)
logLik(mle)
profile <- maxent_profile(fs, mle, "temp_quadratic")
plot(relative ~ value, profile$table, type = "l")
```

Event mass is conditional on the accessible cells, exposure and number of
records. It is not occupancy or detection probability. Profile inference is
conditional on the selected active model; it is not a transfer test.

## Citation and licensing

Use `citation("xmaxent")` for the package and original Maxent references.
Package code is GPL-3.0-or-later; see [COPYING](COPYING) and the
[upstream copyright notices](inst/COPYRIGHTS). See
[data sources](inst/DATA-SOURCES) for the hummingbird and climate example.
