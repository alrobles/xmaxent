# xmaxent 0.1.0

First public source release.

* Fit Java-compatible sequential models or opt into OWL-QN and proximal
  Newton. Continuous, categorical, interaction, hinge and spline features
  are supported, with grouped or sign-constrained fits where appropriate.
* Compute the normalized event log likelihood, compare models on the same
  experiment, perform relaxed refits and profile active coefficients with
  identifiability and separation checks.
* Generate virtual species with `maxent_vsp()` and test geographic transfer
  with `maxent_spatial_cv()`, holding out events and their background.
* Includes a reproducible tutorial comparing a known niche with a fitted
  map and applying the same methods to *Abeillia abeillei*.
