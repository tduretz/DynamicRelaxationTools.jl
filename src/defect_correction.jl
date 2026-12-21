# Mixed-precision defect correction: the state u and its residual R(u) in high precision (e.g. Float64 on the CPU),
# the correction δ in low precision (e.g. Float32 on a GPU, where Float64 is slow or absent), solved only roughly:
#
#     r = R(u) (high),   solve R₀(δ) = -r (low, to a relative rtol ~ 0.1),   u += δ (high),   repeat.
#
# The low-precision operator R₀ need not be the exact Jacobian of R: the iteration converges while ‖I - J₀⁻¹ J‖ < 1
# (e.g. a flat-mesh operator for a mildly deformed mesh, a frozen viscosity), to the accuracy of the high-precision
# residual, not to the round-off floor of the low precision.

"""
    dc = DefectCorrection(x_lo)

Workspace of a defect correction whose correction has the structure, element type and backend of `x_lo` (an array or
a tuple of arrays): the correction `δ`, the low-precision copy `r` of the high-precision residual, the residual of the
correction problem and the DR buffers.
"""
struct DefectCorrection{X}
    δ::X            # correction (low precision)
    r::X            # R(u), converted (low precision)
    Rl::X           # residual of the correction problem
    v::X            # DR: ∂δ/∂τ
    R0::X           # DR: residual snapshot of AR-DR
end
DefectCorrection(x_lo) = DefectCorrection(ntuple(_ -> zeros_like(x_lo), 5)...)

"Default transfer of the high-precision residual to the low-precision workspace (element conversion on the host)."
function residual_to_lo!(r_lo, R_hi)
    tforeach((a, b) -> copyto!(a, b isa Array && eltype(b) == eltype(a) ? b : Array{eltype(a)}(Array(b))),
             comps(r_lo), comps(R_hi))
    return r_lo
end
"Default transfer of the correction: u += δ in the precision of u (fixed entries of `mask` unchanged)."
function add_correction!(u, δ, mask)
    tforeach(comps(u), comps(δ), masks(mask, comps(u))) do uc, dc, mc
        d = Array(dc)
        mc === nothing ? (uc .+= d) : (uc .+= d .* (Array(mc) .!= 0))
    end
    return u
end

"The residual of the correction problem: R₀(δ) + r."
struct CorrectionResidual{F,X}
    residual_lo!::F
    r::X
end
function (c::CorrectionResidual)(R, δ, args...)
    c.residual_lo!(R, δ, args...)
    tforeach((a, b) -> (a .+= b), comps(R), comps(c.r))
    return nothing
end

drprec(P::NamedTuple) = hasproperty(P, :P) ? P.P : P                   # diagonal_preconditioner → the array(s) P
drprec(P) = P

"""
    st = dc_step!(u, dc, R_hi, residual_lo!, args_lo...; inner, P=nothing, mask=nothing, mask_lo=mask,
                  rtol=0.1, itmax=10_000, nout=10, to_lo! =residual_to_lo!, add! =add_correction!)

One defect-correction step for the high-precision state `u`, whose residual `R_hi = R(u)` the caller has just
evaluated: the low-precision correction problem `residual_lo!(Rl, δ, args_lo...) + r = 0` (`residual_lo!` the
homogeneous, linear(ised) residual of the correction, `r = to_lo!(dc.r, R_hi)`) is solved from `δ = 0` to
`‖R₀(δ) + r‖ ≤ rtol ‖r‖`, then `add!(u, δ, mask)` (default `u += δ` on the unknowns).

`inner`: a [`krylov_fields`](@ref) workspace (Krylov.jl method, `P` its preconditioner: needs `using Krylov`) or a
[`DRParams`](@ref) (AR-DR with preconditioner `P`, `ardr = true`; λmax set by the caller, e.g.
[`λmax_multilevel!`](@ref)). `to_lo!`, `add!`: the transfers (e.g. with a scaling of the low-precision problem, or
between backends); the defaults convert on the host. Returns `(; niter, rel)`: inner iterations, and the relative
residual reached (Krylov: the method's own measure).
"""
function dc_step!(u, dc::DefectCorrection, R_hi, residual_lo!::F, args_lo::Vararg{Any,N}; inner, P=nothing,
                  mask=nothing, mask_lo=mask, rtol=0.1, itmax::Integer=10_000, nout::Integer=10,
                  to_lo! = residual_to_lo!, add! = add_correction!) where {F,N}
    to_lo!(dc.r, R_hi)
    tforeach(c -> fill!(c, zero(eltype(c))), comps(dc.δ))
    res! = CorrectionResidual(residual_lo!, dc.r)
    if inner isa DRParams
        ms = masks(mask_lo, comps(dc.δ))
        tforeach(c -> fill!(c, zero(eltype(c))), comps(dc.v))
        e0 = sqrt(fmapsum(abs2, ms, comps(dc.r))); e = e0; it = 0
        invalidate!(inner)
        Pd = drprec(P)
        while it < itmax
            it += 1
            res!(dc.Rl, dc.δ, args_lo...)
            if it % nout == 0
                e = sqrt(fmapsum(abs2, ms, comps(dc.Rl)))
                isfinite(e) || error("dc_step!: DR diverged at iteration $it")
                e <= rtol * e0 && break
            end
            update_dr_parameters!(inner, dc.Rl, dc.R0, dc.v, Pd, it; mask=mask_lo)
            dr_update!(dc.δ, dc.v, dc.Rl, Pd, inner; mask=mask_lo)
        end
        st = (; niter=it, rel=e / max(e0, floatmin(typeof(e0))))
    else
        k = solve_krylov!(dc.δ, inner, res!, dc.Rl, args_lo...; P, mask=mask_lo, rtol, itmax)
        st = (; niter=k.niter, rel=NaN)
    end
    add!(u, dc.δ, mask)
    return st
end

"""
    st = defect_correction!(u, residual_hi!, R_hi, args_hi, dc, residual_lo!, args_lo...; tol=1e-8, maxit=100,
                            between=nothing, kw...)

Defect-correction loop on a linear (or Picard-frozen) problem: `residual_hi!(R_hi, u, args_hi...)`, then
[`dc_step!`](@ref) (keywords `kw`: `inner`, `P`, `mask`, `rtol`, ...), until the high-precision residual satisfies
`‖R_hi‖ ≤ tol ‖R_hi⁰‖` (masked 2-norm) or `maxit` steps. `between(u, k)`: called after each correction (e.g. a
Powell-Hestenes or Picard update; it may change the problem). Returns `(; nsteps, niter, rel, history)`.
"""
function defect_correction!(u, residual_hi!::F, R_hi, args_hi::Tuple, dc::DefectCorrection, residual_lo!::G,
                            args_lo::Vararg{Any,N}; tol=1e-8, maxit::Integer=100, between=nothing, mask=nothing,
                            kw...) where {F,G,N}
    ms = masks(mask, comps(u))
    nrm() = (residual_hi!(R_hi, u, args_hi...); sqrt(fmapsum(abs2, ms, comps(R_hi))))
    e0 = nrm(); e = e0; hist = [one(e0)]; niter = 0; k = 0
    while k < maxit && e > tol * e0
        k += 1
        niter += dc_step!(u, dc, R_hi, residual_lo!, args_lo...; mask, kw...).niter
        between === nothing || between(u, k)
        e = nrm(); push!(hist, e / e0)
    end
    return (; nsteps=k, niter, rel=e / e0, history=hist)
end
