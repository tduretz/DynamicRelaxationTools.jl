# Krylov methods (CG, CR, MINRES, FGMRES, GMRES of Krylov.jl) on DRT residuals, with the DRT preconditioners.
# The solvers live in the package extension DynamicRelaxationToolsKrylovExt (loaded with `using Krylov`); this file
# holds the documented entry points and the preconditioner applications, which need nothing from Krylov.jl.

"""
    z = precondition!(z, P, r; mask=nothing)

`z = M r` for a DRT preconditioner `P` (fields with the structure of the unknowns, `z = 0` on the fixed entries):
a [`MultilevelPreconditioner`](@ref), an [`FSAIPreconditioner`](@ref), [`StarPatches`](@ref), or the result of
[`diagonal_preconditioner`](@ref) (`z = r ./ P`). `M` approximates the inverse of the SPD operator `s ∂R/∂x`
(`s` the sign of the residual, [`residual_sign`](@ref)): it is SPD for symmetric operators.
"""
function precondition!(z, P::MultilevelPreconditioner, r; mask=nothing)
    multilevel_apply!(z, P, r)
    mask === nothing || apply_mask!(comps(z), masks(mask, comps(z)))
    return z
end
function precondition!(z, P::FSAIPreconditioner, r; mask=nothing)
    fsai_mul!(z, P, r)
    mask === nothing || apply_mask!(comps(z), masks(mask, comps(z)))
    return z
end
precondition!(z, P::StarPatches, r; mask=nothing) = (patch_solve!(z, P, r; mask); z)
function precondition!(z, P::NamedTuple, r; mask=nothing)                  # diagonal_preconditioner: (; P, D, s, ...)
    hasproperty(P, :P) || throw(ArgumentError("precondition!: a NamedTuple preconditioner must be the result of diagonal_preconditioner"))
    tforeach((zc, pc, rc) -> (zc .= rc ./ pc), comps(z), comps(P.P), comps(r))
    mask === nothing || apply_mask!(comps(z), masks(mask, comps(z)))
    return z
end
precondition!(z, ::Nothing, r; mask=nothing) =
    (tforeach((zc, rc) -> copyto!(zc, rc), comps(z), comps(r)); mask === nothing || apply_mask!(comps(z), masks(mask, comps(z))); z)

"""
    s = residual_sign(P)

The sign `s = ±1` of the residual a preconditioner was built for: `R = s (A x - b)`, `A` SPD (`s = -1`: `R = b - A x`).
"""
residual_sign(P::MultilevelPreconditioner) = P.s[]
residual_sign(P::NamedTuple) = hasproperty(P, :s) ? P.s :
    throw(ArgumentError("residual_sign: no field s in the preconditioner; pass s"))
residual_sign(P) = throw(ArgumentError("residual_sign: unknown for $(typeof(P)); pass s = ±1 (R = s (A x - b), A SPD)"))

"""
    ks = krylov_fields(method, x; memory=30)

Workspace of a Krylov solve on fields with the structure of `x` (an array or a tuple of arrays, any backend):
the Krylov.jl workspace on one flat vector of all the components, and the buffers of the operator and preconditioner.
`method`: `:cg`, `:cr`, `:minres` (symmetric operator and preconditioner), `:fgmres` (flexible: any preconditioner,
e.g. one that varies between applications), `:gmres`. (Preconditioned CR of Krylov.jl may stop with "indefinite
system" at tight tolerances, rtol ≲ 1e-8, from round-off in its curvature recurrence: use CG or MINRES there.) `memory`: Krylov vectors of FGMRES and GMRES (restarted).
Needs Krylov.jl (`using Krylov`: package extension).
"""
function krylov_fields end

"""
    st = solve_krylov!(x, ks, residual!, R, args...; P=nothing, s=residual_sign(P), mask=nothing, rtol=1e-6, atol=0,
                       itmax=0, verbose=0)

Solve the linear (affine) system `residual!(R, x, args...) = 0` for `x` with the Krylov method of the workspace `ks`
([`krylov_fields`](@ref)), from the initial guess `x`, preconditioned by the DRT preconditioner `P`
([`precondition!`](@ref); `nothing`: none). The operator is applied matrix-free, `A v = s (R(x₀ + v) - R(x₀))`, one
residual evaluation per application, on the fields of `x` (restored after each). `s`: the sign of the residual,
`R = s (A x - b)` with `A` SPD for CG/CR/MINRES (`s = -1` for `R = b - A x`); `mask`: fixed entries (nonzero = unknown),
left unchanged. Stops at `‖r‖ ≤ atol + rtol ‖r₀‖` (the norm of the method: preconditioned for CG, CR, MINRES) or after
`itmax` iterations (0: Krylov.jl's default). Returns `(; niter, solved, status)`.

For a defect correction (`x = 0`, the residual `R(u + x) = R(u) + R₀(x)` with a fixed `R(u)`), pass the homogeneous
residual plus the fixed part, as in `dc_residual!`. Needs Krylov.jl (`using Krylov`).
"""
function solve_krylov! end
