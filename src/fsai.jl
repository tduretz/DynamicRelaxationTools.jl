# FSAI (factorised sparse approximate inverse) preconditioner, matrix-free: M = GᵀG ≈ A⁻¹, with G lower triangular on
# the same-field pattern {self, lower neighbour in each direction} (1D: W; 2D: W, S; 3D: W, S, B).
#
# Closed form. FSAI determines row I of G from the local system A[P,P] y = e_I on its pattern P (Kolotilina &
# Yeremin). When a component couples to itself through a (2N+1)-point stencil (no diagonal couplings), the lower
# neighbours of I are not coupled to each other, A[P,P] is an arrow matrix, and
#     g_I = 1/√(d_I - Σ_k c_k²/d_k),    g_k = -(c_k/d_k) g_I
# with d the diagonal of A (the Jacobi preconditioner), c_k the coupling of I to its lower neighbour in direction k and
# d_k the diagonal there. d and the c_k come from one colour probing (period 3, the cost of a diagonal probing with
# the default period): every colour reveals, at each row, the entry of the one perturbed neighbour. Couplings between
# components (e.g. Vx-Vy) are not used. With diagonal couplings (9-point stencils, curvilinear meshes), the closed
# form is no longer the exact FSAI, but M = GᵀG is still symmetric positive definite: the probing reports their size.
#
# DR. The update stays in the unknowns, ∂u∂τ = β ∂u∂τ - s GᵀG R, u += α ∂u∂τ (two kernels per field: W = G R, then
# the fused update), so the momentum is continuous when G is rebuilt. For the λmin estimate (Rayleigh quotient,
# Δuᵀ M⁻¹ Δu) the transformed momentum ṽ = β ṽ - s G R is also kept: ∂u∂τ = Gᵀ ṽ while G is unchanged, hence
# ∂u∂τᵀ M⁻¹ ∂u∂τ = ṽᵀṽ, without M⁻¹ (whose application, a triangular solve, is sequential). λmax: Lanczos on
# G A Gᵀ (same spectrum as M A), through the residual R̃(y) = G R(x₀ + Gᵀ y).

"""
    M = FSAIPreconditioner(R, x; check=true)

Workspace and state of the FSAI preconditioner `M = GᵀG` for fields with the structure, sizes, element type and
backend of `R` and `x` (arrays or tuples of arrays of any dimension). Filled by [`fsai_preconditioner!`](@ref), used by
[`dr_update!`](@ref), [`update_dr_parameters!`](@ref) (in place of the Jacobi preconditioner), [`λmax_lanczos!`](@ref)
(keyword `M`) and [`fsai_mul!`](@ref). `check=true` keeps an array per field for the size of the diagonal couplings.

Fields: `D` (signed diagonal), `g`, `gl` (diagonal of G and, per field, the `ndims` arrays of its coefficients on the
lower neighbours), `vt` (the transformed momentum ṽ; zero it with [`reset_momentum!`](@ref) together with `∂u∂τ`),
and work arrays.
"""
struct FSAIPreconditioner{X<:Tuple,Y<:Tuple,L<:Tuple,C}
    x0::X
    xb::X
    R0::Y
    D::X
    g::X
    gl::L
    W::X
    vt::X
    Y::X
    Rt::X
    Rin::Y
    Cd::C
    s::Base.RefValue{Int}
end
function FSAIPreconditioner(R, x; check=true)
    Rs, xs = comps(R), comps(x)
    check_fields(Rs, xs)
    gl = map(c -> ntuple(_ -> fill!(similar(c), zero(eltype(c))), Val(ndims(c))), xs)
    return FSAIPreconditioner(fsimilar(xs), fsimilar(xs), fsimilar(Rs), fsimilar(xs), fsimilar(xs), gl, fsimilar(xs),
                              fsimilar(xs), fsimilar(xs), fsimilar(xs), fsimilar(Rs), check ? fsimilar(xs) : nothing,
                              Ref(0))
end

"""
    reset_momentum!(M::FSAIPreconditioner)

Zero the transformed momentum ṽ of `M`: call it whenever `∂u∂τ` is zeroed, so that `∂u∂τ = Gᵀ ṽ` still holds (the
λmin estimate relies on it).
"""
reset_momentum!(M::FSAIPreconditioner) = (fzero!(M.vt); M)

# `map` over the component tuples, for side effects: unlike the generic `tforeach` (a varargs closure), it specialises
# with five or more tuples (heterogeneous components, coefficient tuples), so the calls below do not allocate
@inline cforeach(f::F, ts::Vararg{Tuple,N}) where {F,N} = (map(f, ts...); nothing)

# --- pointwise kernels -------------------------------------------------------------------------------------------------

@inline unitoffset(::Val{N}, k) where {N} = CartesianIndex(ntuple(m -> Int(m == k), Val(N)))
@inline setcomp!(L::NTuple{N,Any}, k, I, v) where {N} =
    (ntuple(m -> (m == k && (@inbounds L[m][I] = v); nothing), Val(N)); nothing)
# Active rows: unknowns with a nonzero diagonal (rows a residual leaves at zero are treated as fixed, as the
# Jacobi preconditioner does with P = 1)
@inline isactive(I, mask, D) = isunknown(mask, I) && @inbounds !iszero(D[I])
@inline haslower(I::CartesianIndex{N}, k, mask, D) where {N} = I[k] > 1 && isactive(I - unitoffset(Val(N), k), mask, D)
@inline hasupper(I::CartesianIndex{N}, k, A) where {N} = I[k] < size(A, k)

"""
Probing, colour c of period p: at each unknown row I, the one perturbed unknown within ±p/2 is I - δ (offset δ_d of
the colour in direction d). δ = 0: diagonal; δ = e_k: coupling to the lower neighbour in direction k; nonzero δ_d in
two or more directions: a diagonal coupling (only its size is kept, in Cd); other offsets (upper or wider neighbours
along one direction) do not enter the closed form and are skipped.
"""
@inline function colour_offset(Id, cd, pd)
    r = mod(Id - cd, pd)
    return (2r < pd || (2r == pd && Id > r)) ? r : r - pd      # nearest perturbed entry (p even: the one inside)
end
@inline function fsai_probe_at!(I::CartesianIndex{N}, D, L, Cd, R, R0, mask, c, p, ih) where {N}
    @inbounds if isunknown(mask, I)
        nz = 0; kl = 0; unit = true
        for d in 1:N
            δ = colour_offset(I[d], c[d], p[d])
            if δ != 0
                nz += 1; kl = d
                unit &= δ == 1
            end
        end
        v = (R[I] - R0[I]) * ih
        if nz == 0
            D[I] = v
        elseif nz == 1
            unit && setcomp!(L, kl, I, v)
        else
            probe_diagonal_coupling!(Cd, I, v)
        end
    end
    return nothing
end
@inline probe_diagonal_coupling!(::Nothing, I, v) = nothing
@inline probe_diagonal_coupling!(Cd, I, v) = (@inbounds Cd[I] = max(Cd[I], abs(v)); nothing)

@inline lowerterm(I::CartesianIndex{N}, k, gl, D, mask, s) where {N} =
    @inbounds haslower(I, k, mask, D) ? gl[k][I]^2 / (s * D[I - unitoffset(Val(N), k)]) : zero(eltype(D))

@inline lowercoef(I::CartesianIndex{N}, k, gl, D, mask, gI) where {N} =
    @inbounds haslower(I, k, mask, D) ? -gl[k][I] / D[I - unitoffset(Val(N), k)] * gI : zero(gI)

"Closed form of row I of G, in place: gl holds the probed couplings on entry, the coefficients of G on exit."
@inline function fsai_coef_at!(I::CartesianIndex{N}, g, gl, D, mask, s) where {N}
    # The closures below capture values only, no type (a captured type is a dynamic call in GPU kernels on Julia 1.10)
    z = zero(eltype(g))
    @inbounds if isactive(I, mask, D)
        acc = s * D[I] - sum(ntuple(k -> lowerterm(I, k, gl, D, mask, s), Val(N)))
        gI  = acc > 0 ? inv(sqrt(acc)) : z / z                  # NaN: non-positive pivot, detected on the host
        g[I] = gI
        c = ntuple(k -> lowercoef(I, k, gl, D, mask, gI), Val(N))  # read the couplings before overwriting them
        ntuple(k -> (gl[k][I] = c[k]; nothing), Val(N))
    else
        g[I] = z
        ntuple(k -> (gl[k][I] = z; nothing), Val(N))
    end
    return nothing
end

"(G R)[I]: gather from the lower neighbours."
@inline Gat(I::CartesianIndex{N}, R, g, gl) where {N} =
    @inbounds g[I] * R[I] + sum(ntuple(k -> I[k] > 1 ? gl[k][I] * R[I - unitoffset(Val(N), k)] : zero(eltype(R)), Val(N)))
"(Gᵀ W)[I]: gather from the upper neighbours."
@inline function Gtat(I::CartesianIndex{N}, W, g, gl) where {N}
    @inbounds begin
        z = g[I] * W[I]
        return z + sum(ntuple(k -> (J = I + unitoffset(Val(N), k); hasupper(I, k, W) ? gl[k][J] * W[J] : zero(z)), Val(N)))
    end
end

@inline fsai_G_at!(I, W, R, g, gl) = (@inbounds W[I] = Gat(I, R, g, gl); nothing)
@inline fsai_Gt_at!(I, X, X0, Y, g, gl) = (@inbounds X[I] = X0[I] + Gtat(I, Y, g, gl); nothing)

"DR update at I: ṽ = β ṽ - s W, ∂u∂τ = β ∂u∂τ - s Gᵀ W, u += α ∂u∂τ (W = G R); fixed entries: ∂u∂τ = ṽ = 0."
@inline function fsai_dr_at!(I, d, u, vt, W, g, gl, mask, a, b, ms)
    @inbounds if isunknown(mask, I)
        vt[I] = b * vt[I] + ms * W[I]
        dI    = b * d[I] + ms * Gtat(I, W, g, gl)
        d[I]  = dI
        u[I] += a * dI
    else
        d[I]  = zero(eltype(d))
        vt[I] = zero(eltype(vt))
    end
    return nothing
end

# CPU paths of the two kernels of every DR iteration: the interior of each line along the first dimension, where every
# neighbour exists, as a branch-free SIMD loop; the first or last entry of the line and the lines on the boundary of
# the other dimensions with the generic pointwise functions. GPUs: one KernelAbstractions kernel (launch!).
function apply_G!(W, R, g, gl::NTuple{N,Any}) where {N}
    isgpu(W) && return launch!(fsai_G_at!, W, R, g, gl)
    sz = size(W)
    @inbounds for J in CartesianIndices(Base.tail(sz))
        Jt = Tuple(J)
        if all(Jt .> 1)
            fsai_G_at!(CartesianIndex(1, Jt...), W, R, g, gl)
            @simd for i in 2:sz[1]
                I = CartesianIndex(i, Jt...)
                W[I] = g[I] * R[I] + sum(ntuple(k -> gl[k][I] * R[I - unitoffset(Val(N), k)], Val(N)))
            end
        else
            for i in 1:sz[1]
                fsai_G_at!(CartesianIndex(i, Jt...), W, R, g, gl)
            end
        end
    end
    return nothing
end
function apply_dr_update!(d, u, vt, W, g, gl::NTuple{N,Any}, mask, a, b, ms) where {N}
    isgpu(d) && return launch!(fsai_dr_at!, d, u, vt, W, g, gl, mask, a, b, ms)
    sz = size(d); T = eltype(d)
    @inbounds for J in CartesianIndices(Base.tail(sz))
        Jt = Tuple(J)
        if all(Jt .< Base.tail(sz))
            @simd for i in 1:sz[1]-1
                I  = CartesianIndex(i, Jt...)
                z  = g[I] * W[I] + sum(ntuple(k -> (K = I + unitoffset(Val(N), k); gl[k][K] * W[K]), Val(N)))
                m  = isunknown(mask, I)
                vt[I] = ifelse(m, b * vt[I] + ms * W[I], zero(T))
                dI = ifelse(m, b * d[I] + ms * z, zero(T))
                d[I] = dI
                u[I] += a * dI
            end
            fsai_dr_at!(CartesianIndex(sz[1], Jt...), d, u, vt, W, g, gl, mask, a, b, ms)
        else
            for i in 1:sz[1]
                fsai_dr_at!(CartesianIndex(i, Jt...), d, u, vt, W, g, gl, mask, a, b, ms)
            end
        end
    end
    return nothing
end

# --- construction ------------------------------------------------------------------------------------------------------

zero_couplings!(gl::Tuple) = cforeach(glc -> foreach(a -> fill!(a, zero(eltype(a))), glc), gl)
couplings_or_nothing(::Nothing, xs) = map(_ -> nothing, xs)
couplings_or_nothing(Cd::Tuple, xs) = Cd

"""
    f = fsai_preconditioner!(M, residual!, R, x, args...; mask=nothing, period=3, h=1, base=:current)
    f = fsai_preconditioner(residual!, R, x, args...; check=true, kw...)

Build the FSAI preconditioner `M = GᵀG` ([`FSAIPreconditioner`](@ref)) of the Jacobian `A = ∂R/∂x` of
`residual!(R, x, args...)`, matrix-free: one colour probing (`Σ_c prod(min.(period, size(x_c)))` residual
evaluations, plus two; with the default period 3, the cost of [`diagonal_preconditioner!`](@ref) with its default)
gives the diagonal and the couplings of each unknown to its lower neighbours, then the closed form of G (one kernel).
The couplings are exact if `period ≥ 2w + 1`, w the half-width of the stencil of a field on itself (as for the row
sums of [`probe!`](@ref)): the default 3 covers compact stencils (FD/FV, staggered Stokes, Q1). Keywords as
[`probe!`](@ref).

The closed form is the exact FSAI on the pattern when no field couples to itself diagonally; `f.cdiag`, the largest
ratio of a diagonal coupling to the diagonal of its row (with `check=true`), measures the departure. `M` stays
symmetric positive definite either way; an operator that is not positive definite on the pattern gives a non-positive
pivot, an `ArgumentError`. `x` and the state of `residual!` are restored, `R` holds `R(x)`.

`fsai_preconditioner!` does not allocate on the CPU (on GPUs: the small device buffers of the reductions);
`fsai_preconditioner` allocates `M`. Returns `(; M, s, nres, cdiag)`: `s = ±1` the sign of the diagonal (as `pc.s`
of [`diagonal_preconditioner!`](@ref): pass it to [`DRParams`](@ref)), `nres` the number of residual evaluations,
`cdiag` (`0` with `check=false`).
"""
function fsai_preconditioner!(M::FSAIPreconditioner, residual!::F, R, x, args::Vararg{Any,N}; mask=nothing, period=3,
                              h=1, base=:current) where {F,N}
    Rs, xs = comps(R), comps(x)
    check_fields(Rs, xs)
    check_workspace(M.x0, xs, "x"); check_workspace(M.R0, Rs, "R")
    ms  = masks(mask, xs)
    T   = realtype(xs)
    th  = T(h); ih = one(T) / th
    Cds = couplings_or_nothing(M.Cd, xs)
    fcopy!(M.x0, xs)                                           # state to restore
    if base === :zero
        fzero!(M.xb)
    elseif base === :current
        fcopy!(M.xb, xs)
    else
        throw(ArgumentError("base: :current or :zero"))
    end
    fzero!(M.D); zero_couplings!(M.gl)
    M.Cd === nothing || fzero!(M.Cd)
    fcopy!(xs, M.xb)
    residual!(restructure(R, M.R0), x, args...)                # R0 = R(xb)
    cforeach(xs, M.xb, M.D, M.gl, Cds, Rs, M.R0, ms) do xc, xbc, Dc, Lc, Cdc, Rc, R0c, mc
        p = colour_period(period, size(xc))
        for col in CartesianIndices(p)
            c = Tuple(col)
            xv, xbv, mv = colour_view(xc, c, p), colour_view(xbc, c, p), colour_view(mc, c, p)
            launch!(perturb_at!, xv, xbv, mv, th)                  # x = xb + h e_c (x = xb elsewhere)
            residual!(R, x, args...)
            launch!(fsai_probe_at!, Dc, Lc, Cdc, Rc, R0c, mc, c, p, ih)   # every row: diagonal and couplings
            launch!(restore_at!, xv, xbv)                          # x = xb again
        end
        nothing
    end
    synchronize(xs)
    fcopy!(xs, M.x0)
    residual!(R, x, args...)                                   # restore R(x)
    s = diagonal_sign(M.D)
    M.s[] = s
    cforeach((gc, glc, Dc, mc) -> launch!(fsai_coef_at!, gc, glc, Dc, mc, T(s)), M.g, M.gl, M.D, ms)
    fmax(isnan, M.g) && throw(ArgumentError(
        "FSAI: non-positive pivot (the operator is not positive definite on the same-field pattern)"))
    cdiag = M.Cd === nothing ? zero(T) : T(maximum(map(_maxratio, M.Cd, M.D)))
    nres  = 2 + sum(map(xc -> prod(colour_period(period, size(xc))), xs))
    return (; M, s, nres, cdiag)
end
"""
    fsai_preconditioner(residual!, R, x, args...; check=true, mask=nothing, h=1, base=:current)

[`fsai_preconditioner!`](@ref) in a new [`FSAIPreconditioner`](@ref) (allocates it).
"""
fsai_preconditioner(residual!::F, R, x, args::Vararg{Any,N}; check=true, kw...) where {F,N} =
    fsai_preconditioner!(FSAIPreconditioner(R, x; check), residual!, R, x, args...; kw...)

# --- application -------------------------------------------------------------------------------------------------------

"""
    fsai_mul!(z, M::FSAIPreconditioner, r)

`z = GᵀG r` (fields with the structure of the unknowns; two kernels per field, `M.W` as work array).
"""
function fsai_mul!(z, M::FSAIPreconditioner, r)
    zs, rs = comps(z), comps(r)
    cforeach((Wc, rc, gc, glc) -> apply_G!(Wc, rc, gc, glc), M.W, rs, M.g, M.gl)
    cforeach((zc, Wc, gc, glc) -> (fill!(zc, zero(eltype(zc))); launch!(fsai_Gt_at!, zc, zc, Wc, gc, glc)), zs, M.W, M.g, M.gl)
    return z
end

"""
    dr_update!(u, ∂u∂τ, R, M::FSAIPreconditioner, p::DRParams; mask=nothing)

The DR update with the FSAI preconditioner (two kernels per field):

    ∂u∂τ = β ∂u∂τ - s GᵀG R,    u += α ∂u∂τ,    and ṽ = β ṽ - s G R (the transformed momentum, for λmin)

on the unknowns (fixed entries unchanged; `∂u∂τ = 0` there).
"""
function dr_update!(u, ∂u∂τ, R, M::FSAIPreconditioner, p::DRParams; mask=nothing)
    us, ds, Rs = comps(u), comps(∂u∂τ), comps(R)
    ms = masks(mask, us)
    cforeach((Wc, Rc, gc, glc) -> apply_G!(Wc, Rc, gc, glc), M.W, Rs, M.g, M.gl)
    cforeach(ds, us, M.vt, M.W, M.g, M.gl, ms) do dc, uc, vc, Wc, gc, glc, mc
        T = eltype(dc)
        apply_dr_update!(dc, uc, vc, Wc, gc, glc, mc, T(p.α), T(p.β), T(-p.s))
    end
    return nothing
end

"""
    λmin_rayleigh(R, R0, ∂u∂τ, M::FSAIPreconditioner, α; mask=nothing)

Rayleigh-quotient estimate of the smallest eigenvalue of `M A` from the last increment `Δu = α ∂u∂τ`:
`|∂u∂τᵀ(R - R0)| / (α ṽᵀṽ)`, since `Δuᵀ M⁻¹ Δu = α² ṽᵀṽ` (`∂u∂τ = Gᵀ ṽ`, exact while G is unchanged). Used by
[`update_dr_parameters!`](@ref) when `M` is passed in place of the Jacobi preconditioner.
"""
function λmin_rayleigh(R, R0, ∂u∂τ, M::FSAIPreconditioner, α; mask=nothing)
    Rs, R0s, ds = comps(R), comps(R0), comps(∂u∂τ)
    ms  = masks(mask, ds)
    num = fmapsum(rayleigh_num, ms, ds, Rs, R0s)
    den = fmapsum(abs2, ms, M.vt)
    return den > 0 ? abs(num)/(α*den) : zero(num)
end

# --- λmax of G A Gᵀ ----------------------------------------------------------------------------------------------------

"The transformed residual R̃(y) = G R(x₀ + Gᵀ y) (x₀ = M.xb), whose Jacobian is s G A Gᵀ."
struct FSAIResidual{F,PM,X,Y}
    residual!::F
    M::PM
    x::X
    Rin::Y
end
function (op::FSAIResidual)(Rt, y, args::Vararg{Any,N}) where {N}
    M = op.M
    cforeach((xc, xbc, yc, gc, glc) -> launch!(fsai_Gt_at!, xc, xbc, yc, gc, glc), comps(op.x), M.xb, comps(y), M.g, M.gl)
    op.residual!(op.Rin, op.x, args...)
    cforeach((rc, ric, gc, glc) -> apply_G!(rc, ric, gc, glc), comps(Rt), comps(op.Rin), M.g, M.gl)
    return nothing
end

# λmax_lanczos! with the keyword M: Lanczos on y ↦ G A Gᵀ y (base = :current: linearisation at the current x)
function λmax_lanczos_M!(lw::LanczosWorkspace, M::FSAIPreconditioner, residual!::F, R, x, args::Tuple;
                            mask, k, v0, h, bound, base, reorthogonalize, rtol, seed) where {F}
    xs = comps(x)
    check_workspace(M.x0, xs, "x")
    fcopy!(M.x0, xs)
    if base === :zero
        fzero!(M.xb)
    elseif base === :current
        fcopy!(M.xb, xs)
    else
        throw(ArgumentError("base: :current or :zero"))
    end
    op = FSAIResidual(residual!, M, x, restructure(R, M.Rin))
    l  = λmax_lanczos!(lw, op, restructure(x, M.Rt), restructure(x, M.Y), args...; mask, k, v0, h, bound,
                       base=:zero, reorthogonalize, rtol, seed)
    fcopy!(xs, M.x0)
    residual!(R, x, args...)                                   # restore R(x) and the state of the residual
    return l
end
