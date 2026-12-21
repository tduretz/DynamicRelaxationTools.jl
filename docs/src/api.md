# API

```@docs
DynamicRelaxationTools
```

## Estimators

Each estimator has an allocating form, which creates a workspace on every call, and an in-place form (`!`) that
works in a preallocated workspace. On the CPU, the in-place form does not allocate.

```@docs
diagonal_preconditioner
diagonal_preconditioner!
probe
probe!
λmax_gershgorin
λmax_gershgorin!
gershgorin_rows
λmax_lanczos
λmax_lanczos!
```

## FSAI preconditioner

A factorised sparse approximate inverse `M = GᵀG`, used in place of the Jacobi preconditioner (`pc.P`) in
[`dr_update!`](@ref), [`update_dr_parameters!`](@ref) and [`λmax_lanczos!`](@ref) (keyword `M`). See the user guide.

```@docs
FSAIPreconditioner
fsai_preconditioner
fsai_preconditioner!
fsai_mul!
reset_momentum!
```

## Multilevel preconditioners

Bramble-Pasciak-Xu (BPX, additive) and multigrid V-cycle preconditioners from rediscretised coarse levels, matrix-free,
with Jacobi, star-patch or Chebyshev smoothing and linear or flux-preserving transfers (robust in γ/η with the star
smoother and the flux-preserving transfer). See the user guide.

```@docs
MultilevelPreconditioner
multilevel_preconditioner!
multilevel_apply!
λmax_multilevel!
```

## Star patches

Additive Schwarz on overlapping star patches of staggered velocity fields ([`StarPatches`](@ref)), robust where a
grad-div term dominates the viscosity: in 2D the two Vx and two Vy around each grid vertex (`center = :vertex`); in 3D
the four face velocities around each grid edge (`center = :edge`, default) or the twelve around each grid vertex
(`center = :vertex`). It is passed to [`dr_update!`](@ref),
[`update_dr_parameters!`](@ref) and [`λmax_lanczos!`](@ref) (keyword `M`) in place of the Jacobi preconditioner (the
diagonal from [`diagonal_preconditioner`](@ref)). See the user guide.

```@docs
StarPatches
patch_preconditioner
patch_preconditioner!
patch_solve!
```

## DR iteration parameters

```@docs
DRParams
set_λmax!
set_λmin!
update_dr_parameters!
invalidate!
reset_ardr!
dr_update!
λmin_rayleigh
dr_coefficients
ardr_coefficients
zeros_like
cpu_threads!
```

## Powell-Hestenes outer loops

```@docs
PHControl
ph_begin!
ph_check!
ph_penalty
ph_penalty!
PHDeflation
```

## Nonlinear quantities

```@docs
Relaxation
relax!
```

## Initial guesses in time loops

```@docs
Extrapolation
extrapolate!
reset_extrapolation!
restore_previous!
lagrange_weights
```

## Stopping criteria

```@docs
StoppingCriterion
set_reference!
reset_reference!
reset_window!
residual_error!
```

## Workspaces

```@docs
ProbeWorkspace
LanczosWorkspace
```

## Internals

Helpers and KernelAbstractions kernels, not exported. A field is an array or a tuple of arrays, and is handled
internally as a tuple of components.

```@autodocs
Modules = [DynamicRelaxationTools]
Public  = false
```
