"""
    DynamicRelaxationTools

Tools for dynamic relaxation (DR) solvers: matrix-free estimates of the extreme eigenvalues of the (preconditioned)
operator, from nothing but the residual function.

The residual is any function `residual!(R, x, args...)` that writes `R = A x - b` (or `b - A x`: the sign is detected)
in place. `x` and `R` are arrays or tuples of arrays (one per field, e.g. `(Vx, Vy, Vz)`) with the same structure and
sizes: row `I` of component `c` of `R` is the equation of unknown `I` of component `c` of `x`. Fixed entries
(Dirichlet nodes) are excluded with a `mask` (same structure, nonzero = unknown). All operations are broadcasts,
reductions or KernelAbstractions kernels, so `x` and `R` may live on any backend (CPU, CUDA, Metal, ...), views
included.

- [`probe`](@ref): diagonal and absolute row sums of the Jacobian by colour probing
- [`diagonal_preconditioner`](@ref): Jacobi preconditioner |diag(A)| by (cheaper) colour probing
- [`λmax_gershgorin`](@ref): Gershgorin bound of λmax of D⁻¹A from probing (optionally balanced by a scale per field),
  [`gershgorin_rows`](@ref): the rows that set it
- [`λmax_lanczos`](@ref): λmax of D⁻¹A by Lanczos iterations (matrix-free, symmetric operators)
- [`fsai_preconditioner`](@ref): factorised sparse approximate inverse `M = GᵀG` (closed form on the same-field
  pattern, from one colour probing), a drop-in for the Jacobi preconditioner in [`dr_update!`](@ref),
  [`update_dr_parameters!`](@ref) and [`λmax_lanczos`](@ref)
- [`patch_preconditioner`](@ref): star patches ([`StarPatches`](@ref)) of staggered velocity fields, inverted exactly
  (additive Schwarz): in 2D the 4×4 blocks of the two Vx and two Vy around each grid vertex; in 3D the 4×4 blocks of
  the four face velocities around each grid edge, or the 12×12 blocks of the twelve around each grid vertex: robust where a grad-div (penalty, bulk
  viscosity) term dominates the viscosity, e.g. weak inclusions
- [`MultilevelPreconditioner`](@ref): Bramble-Pasciak-Xu (additive) or V-cycle multilevel preconditioner from
  rediscretised coarse levels, matrix-free (DR iterations nearly independent of the resolution)
- [`DRParams`](@ref), [`update_dr_parameters!`](@ref): DR iteration parameters, λmin-based damping (Rayleigh quotient)
  or AR-DR (adaptive-restart momentum)
- [`PHControl`](@ref), [`ph_penalty`](@ref), [`PHDeflation`](@ref): Powell-Hestenes outer loops, inexact (balanced)
  inner solves, penalty parameter from the viscosity field, and deflation of soft pressure modes (e.g. the level of
  the pressure with a free surface)
- [`Relaxation`](@ref), [`relax!`](@ref): linear or exponential relaxation of nonlinear quantities between DR
  iterations
- [`StoppingCriterion`](@ref), [`residual_error!`](@ref): stopping tests combining relative and absolute (RMS,
  scaled) residuals, or an estimate of the solution error
- [`Extrapolation`](@ref), [`extrapolate!`](@ref): initial guesses in time loops, extrapolation of the previous
  solutions (the predictor of implicit ODE solvers)
- [`solve_krylov!`](@ref), [`krylov_fields`](@ref): Krylov methods of Krylov.jl (CG, CR, MINRES, FGMRES, GMRES) on the
  same residuals and fields, preconditioned by any of the above ([`precondition!`](@ref)); with `using Krylov`
- [`DefectCorrection`](@ref), [`dc_step!`](@ref), [`defect_correction!`](@ref): mixed precision, the state and its
  residual in high precision (CPU, Float64), rough corrections in low precision (GPU, Float32) by DR or Krylov

Each has an in-place form (`probe!`, `diagonal_preconditioner!`, `λmax_gershgorin!`, `λmax_lanczos!`,
`fsai_preconditioner!`) that works in a
preallocated workspace ([`ProbeWorkspace`](@ref), [`LanczosWorkspace`](@ref), [`FSAIPreconditioner`](@ref)) and does not allocate on the CPU (on
GPUs: only the small device buffers of the reductions), for repeated calls inside a solver.
"""
module DynamicRelaxationTools

using KernelAbstractions, LinearAlgebra, StaticArrays
import KernelAbstractions as KA

include("fields.jl")
include("kernels.jl")
include("tridiagonal.jl")
include("probing.jl")
include("lanczos.jl")
include("relaxation.jl")
include("fsai.jl")
include("starpatches.jl")    # StarPatches: type and constructor
include("patches3d.jl")      # edge stars (3D); kernels shared with patches.jl
include("patches_vertex3d.jl")  # vertex stars (3D, 12×12)
include("patches.jl")       # vertex stars (2D), λ estimates of all star patches
include("multilevel.jl")
include("powell_hestenes.jl")
include("nonlinear.jl")
include("stopping.jl")
include("extrapolation.jl")
include("krylov.jl")          # Krylov.jl solvers on DRT fields (package extension: `using Krylov`)
include("defect_correction.jl")  # mixed precision: high-precision state, low-precision corrections

export probe, diagonal_preconditioner, λmax_gershgorin, λmax_lanczos, gershgorin_rows
export ProbeWorkspace, LanczosWorkspace, probe!, diagonal_preconditioner!, λmax_gershgorin!, λmax_lanczos!
export DRParams, set_λmax!, set_λmin!, invalidate!, reset_ardr!, update_dr_parameters!, dr_update!
export FSAIPreconditioner, fsai_preconditioner!, fsai_preconditioner, fsai_mul!, reset_momentum!
export StarPatches, patch_preconditioner!, patch_preconditioner, patch_solve!
export MultilevelPreconditioner, multilevel_preconditioner!, multilevel_apply!, λmax_multilevel!
export dr_coefficients, ardr_coefficients, λmin_rayleigh, zeros_like, cpu_threads!
export PHControl, ph_begin!, ph_check!, ph_penalty, ph_penalty!, PHDeflation, ph_deflate!, ph_deflation_reset!
export Relaxation, relax!
export StoppingCriterion, set_reference!, reset_reference!, reset_window!, residual_error!
export lagrange_weights, Extrapolation, extrapolate!, reset_extrapolation!, restore_previous!
export precondition!, residual_sign, krylov_fields, solve_krylov!
export DefectCorrection, dc_step!, defect_correction!, residual_to_lo!, add_correction!

end
