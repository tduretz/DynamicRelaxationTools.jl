# Vertex (star) patches of a 2D staggered velocity field: additive Schwarz on the 4×4 blocks of the two Vx and two Vy
# around each grid vertex.
#
# Why. A grad-div term γ ∇(∇·v) (penalty or Powell-Hestenes term, bulk viscosity of a compressible material) much
# larger than the viscosity η makes the divergence-free velocity fields near-null modes of the momentum operator.
# Point (Jacobi) and single-field line preconditioners cannot represent a local divergence-free field, so where
# γ/η ≫ 1 (e.g. weak inclusions) they leave these modes unconverged, invisibly to residual-based stopping tests. The
# smallest local divergence-free field of a staggered grid is the circulation of the four velocities around a vertex
# (the discrete curl of a vertex stream function): patches containing them are robust in γ/η (Schöberl 1999; Farrell,
# Mitchell & Wechsung 2019).
#
# Layout. Vertex (i, j), i ∈ 1:ncx+1, j ∈ 1:ncy+1, with ncx = size(Vy, 1), ncy = size(Vx, 2); its members:
#   1: Vx[i - sx, j - 1] (below), 2: Vx[i - sx, j] (above), 3: Vy[i - 1, j - sy] (left), 4: Vy[i, j - sy] (right),
# sx = 1 if Vx holds the interior nodes only (size(Vx, 1) = ncx - 1), 0 if all (ncx + 1); likewise sy. Members
# outside the arrays or fixed (mask) are identity rows of the block.
#
# Probing. One colour probing per field, period 2 along the field's own direction and 3 across (Vx: (2, 3), Vy: (3, 2);
# 6 colours per field in 2D): the stencils have half-width 1, and the patches only need the couplings within a vertex
# (Vx with itself, with its neighbour across, with the four Vy around it). Two Vx two apart along x are never in one
# patch, and a Vy row couples to two consecutive Vx columns only, so period 2 is unambiguous along x (likewise Vy along
# y); along y the Vx above and below a vertex are in the same patch, so period 3. For each colour the probe kernel
# runs only on the two strided sets of vertices that hold a perturbed member. Blocks are symmetrised.
#
# Storage. Per vertex, the 10 entries of the symmetric block (upper triangle, column by column: 11, 12, 22, 13, 23, 33,
# 14, 24, 34, 44), overwritten by those of its inverse, in one array (`slot_storage`: slot first on the CPU, last on
# GPUs). Factorisation: StaticArrays in each thread, on the block scaled to a unit diagonal.
#
# Application. Each unknown sums the rows of the inverses of its two vertices (no write conflicts), fused with the DR
# update. λmax of M⁻¹A: Lanczos on A M⁻¹ in the M⁻¹ inner product (only M⁻¹ products). λmin: the Rayleigh quotient
# (R - R0)ᵀ M⁻¹ (R - R0) / |Δuᵀ(R - R0)|.

"2D vertex stars (`StarPatches{:vertex,2}`): the workspace for `x = (Vx, Vy)`."
function vertex_star_2d(R, x)
    Rs, xs = comps(R), comps(x)
    check_fields(Rs, xs)
    (length(xs) == 2 && all(c -> ndims(c) == 2, xs)) ||
        throw(ArgumentError("StarPatches{:vertex}: x = (Vx, Vy), two 2D fields"))
    foreach(Base.require_one_based_indexing, xs)
    Vx, Vy = xs
    ncx, ncy = size(Vy, 1), size(Vx, 2)
    dx, dy = ncx + 1 - size(Vx, 1), ncy + 1 - size(Vy, 2)
    (dx in (0, 2) && dy in (0, 2)) || throw(ArgumentError(
        "StarPatches{:vertex}: sizes $(size(Vx)), $(size(Vy)) are not a staggered (Vx, Vy) pair: expected Vx " *
        "(ncx ± 1) × ncy and Vy ncx × (ncy ± 1)"))
    T = realtype(xs)
    nv = (ncx + 1, ncy + 1)
    B = slot_storage(Vx, T, 10, nv)
    Y = slot_storage(Vx, T, 4, isgpu(Vx) ? (0, 0) : nv)                       # Y: CPU path only
    return VertexStar2D((dx ÷ 2, dy ÷ 2), B, fsimilar(xs), fsimilar(xs), fsimilar(Rs), fsimilar(xs), fsimilar(xs), Y,
                        Ref(0))
end

# --- layout ------------------------------------------------------------------------------------------------------------

"Field (1: Vx, 2: Vy) and indices of member k of vertex (i, j)."
@inline function patch_member(k, i, j, sx, sy)
    k == 1 && return (1, i - sx, j - 1)
    k == 2 && return (1, i - sx, j)
    k == 3 && return (2, i - 1, j - sy)
    return (2, i, j - sy)
end
@inline inbounds2(A, a, b) = (1 <= a <= size(A, 1)) & (1 <= b <= size(A, 2))
"Member k of vertex (i, j) is an unknown (inside its array, not fixed)."
@inline function member_ok(Fx, Fy, mx, my, k, i, j, sx, sy)
    f, a, b = patch_member(k, i, j, sx, sy)
    return f == 1 ? inbounds2(Fx, a, b) && isunknown(mx, CartesianIndex(a, b)) :
                    inbounds2(Fy, a, b) && isunknown(my, CartesianIndex(a, b))
end
"Value of field (Fx, Fy) at member k of vertex (i, j); 0 if it is not an unknown."
@inline function member_val(Fx, Fy, mx, my, k, i, j, sx, sy)
    f, a, b = patch_member(k, i, j, sx, sy)
    T = eltype(Fx)
    @inbounds if f == 1
        return (inbounds2(Fx, a, b) && isunknown(mx, CartesianIndex(a, b))) ? Fx[a, b] : zero(T)
    else
        return (inbounds2(Fy, a, b) && isunknown(my, CartesianIndex(a, b))) ? T(Fy[a, b]) : zero(T)
    end
end
"Copy the two fields (explicit: the generic tuple map does not always inline here and then allocates)."
@inline copy2!(a::Tuple, b::Tuple) = (copyto!(a[1], b[1]); copyto!(a[2], b[2]); a)
"Slot of entry (k, l) of a symmetric 4×4 block in the upper-triangle storage."
@inline upper4(k, l) = (m = max(k, l); n = min(k, l); (m * (m - 1)) ÷ 2 + n)

# --- kernels -----------------------------------------------------------------------------------------------------------

"""
Probing, one colour: vertex (i, j) = start + (I - 1) .* step (a vertex whose member k is perturbed) reads the response
of its members' rows to member k.
"""
@inline function patch_probe_member_at!(I, Cv, B, Rx, Ry, R0x, R0y, Fx, Fy, mx, my, k, start, step, ih, sx, sy)
    i, j = start[1] + (I[1] - 1) * step[1], start[2] + (I[2] - 1) * step[2]
    C = CartesianIndex(i, j)
    @inbounds if member_ok(Fx, Fy, mx, my, k, i, j, sx, sy)
        for l in 1:4
            member_ok(Fx, Fy, mx, my, l, i, j, sx, sy) || continue
            v = (member_val(Rx, Ry, nothing, nothing, l, i, j, sx, sy) -
                 member_val(R0x, R0y, nothing, nothing, l, i, j, sx, sy)) * ih
            badd!(B, upper4(k, l), C, l == k ? v : v / 2)   # off-diagonal: mean of (l, k) and (k, l)
        end
    end
    return nothing
end

"Colour periods of the probing: Vx (2, 3), Vy (3, 2) (clamped to the sizes)."
patch_periods(xs) = (colour_period((2, 3), size(xs[1])), colour_period((3, 2), size(xs[2])))

"Inverse of the symmetric 4×4 `A` (unit diagonal) by the clamped-pivot `L D Lᵀ` of [`spd_inverse_n`](@ref)."
@inline spd_inverse(A::SMatrix{4,4}, τ) = spd_inverse_n(A, τ)

"""
Vertex I: the block (sign s, identity rows for missing or fixed members) replaced by its inverse, computed on the block
scaled to a unit diagonal by a Cholesky factorisation with pivots clamped at 16 eps ([`spd_inverse`](@ref)): its
divergence-free direction can have a relative eigenvalue (≈ η/γ) below the floating-point resolution (Float32 in a
weak inclusion), where rounding alone would make the block indefinite. A non-positive diagonal entry: NaN in B[1] (an
error).
"""
@inline function patch_factor_at!(I, B1, B, Fx, Fy, mx, my, sx, sy, s)
    T = eltype(B1); i, j = I[1], I[2]
    @inbounds begin
        ok = SVector(member_ok(Fx, Fy, mx, my, 1, i, j, sx, sy), member_ok(Fx, Fy, mx, my, 2, i, j, sx, sy),
                     member_ok(Fx, Fy, mx, my, 3, i, j, sx, sy), member_ok(Fx, Fy, mx, my, 4, i, j, sx, sy))
        b  = ntuple(m -> s * bget(B, m, I), Val(10))
        e(k, l) = (ok[k] & ok[l]) ? b[upper4(k, l)] : (k == l ? one(T) : zero(T))
        A  = SMatrix{4,4,T}(e(1, 1), e(2, 1), e(3, 1), e(4, 1), e(1, 2), e(2, 2), e(3, 2), e(4, 2),
                            e(1, 3), e(2, 3), e(3, 3), e(4, 3), e(1, 4), e(2, 4), e(3, 4), e(4, 4))
        d  = diag(A)
        if !all(>(zero(T)), d)
            B1[I] = T(NaN)
            return nothing
        end
        w  = one(T) ./ sqrt.(d)                            # unit diagonal: no overflow (Float32), better conditioned
        Ai = spd_inverse(A .* (w * w'), 16 * eps(T)) .* (w * w')
        for l in 1:4, k in 1:l
            bset!(B, upper4(k, l), I, Ai[k, l])
        end
    end
    return nothing
end

"z at unknown I of field f = Σ over its two vertices of (row of the vertex's inverse) · (vertex's values of r)."
@inline function patch_z(I, f, B, rx, ry, mx, my, sx, sy)
    a, b = I[1], I[2]
    if f == 1                                              # Vx: above-member (2) of (a+sx, b), below-member (1) of (a+sx, b+1)
        return patch_row(B, 2, a + sx, b, rx, ry, mx, my, sx, sy) + patch_row(B, 1, a + sx, b + 1, rx, ry, mx, my, sx, sy)
    else                                                   # Vy: right-member (4) of (a, b+sy), left-member (3) of (a+1, b+sy)
        return patch_row(B, 4, a, b + sy, rx, ry, mx, my, sx, sy) + patch_row(B, 3, a + 1, b + sy, rx, ry, mx, my, sx, sy)
    end
end
@inline function patch_row(B, k, i, j, rx, ry, mx, my, sx, sy)
    C = CartesianIndex(i, j)
    @inbounds begin
        r   = SVector(member_val(rx, ry, mx, my, 1, i, j, sx, sy), member_val(rx, ry, mx, my, 2, i, j, sx, sy),
                      member_val(rx, ry, mx, my, 3, i, j, sx, sy), member_val(rx, ry, mx, my, 4, i, j, sx, sy))
        row = SVector(bget(B, upper4(k, 1), C), bget(B, upper4(k, 2), C), bget(B, upper4(k, 3), C), bget(B, upper4(k, 4), C))
    end
    return dot(row, r)
end

"z = M⁻¹ r at unknown I of field f (0 on fixed entries)."
@inline function patch_solve_at!(I, z, f, B, rx, ry, mx, my, mf, sx, sy)
    @inbounds z[I] = isunknown(mf, I) ? patch_z(I, f, B, rx, ry, mx, my, sx, sy) : zero(eltype(z))
    return nothing
end

"The DR update at unknown I of field f: ∂u∂τ = β ∂u∂τ - s M⁻¹R, u += α ∂u∂τ (∂u∂τ = 0 on fixed entries)."
@inline function patch_dr_at!(I, du, u, f, B, Rx, Ry, mx, my, mf, sx, sy, α, β, s)
    @inbounds if isunknown(mf, I)
        v = β * du[I] - s * patch_z(I, f, B, Rx, Ry, mx, my, sx, sy)
        du[I] = v
        u[I] += α * v
    else
        du[I] = zero(eltype(du))
    end
    return nothing
end

# --- CPU: two passes (each vertex solved once, vectorised loops) -----------------------------------------------------

@inline mval(r, ::Nothing, a, b) = @inbounds r[a, b]
@inline mval(r, m, a, b) = @inbounds ifelse(iszero(m[a, b]), zero(eltype(r)), r[a, b])
"Inverse block of vertex (i, j) as an SMatrix."
@inline function vertex_inverse(B, i, j)
    C = CartesianIndex(i, j)
    b1, b2, b3, b4, b5 = bget(B, 1, C), bget(B, 2, C), bget(B, 3, C), bget(B, 4, C), bget(B, 5, C)
    b6, b7, b8, b9, b10 = bget(B, 6, C), bget(B, 7, C), bget(B, 8, C), bget(B, 9, C), bget(B, 10, C)
    return SMatrix{4,4}(b1, b2, b4, b7, b2, b3, b5, b8, b4, b5, b6, b9, b7, b8, b9, b10)
end
@inline function store_vertex!(Y, i, j, y)
    C = CartesianIndex(i, j)
    bset!(Y, 1, C, y[1]); bset!(Y, 2, C, y[2]); bset!(Y, 3, C, y[3]); bset!(Y, 4, C, y[4])
    return nothing
end
"Pass 1: Y[·][i, j] = (inverse block of vertex (i, j)) · (its values of r). Interior vertices without bounds checks."
function vertex_solve_cpu!(Y, B, rx, ry, mx, my, sx, sy)
    nc1, nc2 = size(bslot(B, 1))
    @inbounds for j in 2:nc2-1
        @simd for i in 2:nc1-1
            r = SVector(mval(rx, mx, i - sx, j - 1), mval(rx, mx, i - sx, j), mval(ry, my, i - 1, j - sy),
                        mval(ry, my, i, j - sy))
            store_vertex!(Y, i, j, vertex_inverse(B, i, j) * r)
        end
    end
    for j in 1:nc2, i in (1, nc1)                          # boundary ring: members may be missing
        vertex_solve_edge!(Y, B, i, j, rx, ry, mx, my, sx, sy)
    end
    for j in (1, nc2), i in 2:nc1-1
        vertex_solve_edge!(Y, B, i, j, rx, ry, mx, my, sx, sy)
    end
    return nothing
end
@inline function vertex_solve_edge!(Y, B, i, j, rx, ry, mx, my, sx, sy)
    r = SVector(member_val(rx, ry, mx, my, 1, i, j, sx, sy), member_val(rx, ry, mx, my, 2, i, j, sx, sy),
                member_val(rx, ry, mx, my, 3, i, j, sx, sy), member_val(rx, ry, mx, my, 4, i, j, sx, sy))
    store_vertex!(Y, i, j, vertex_inverse(B, i, j) * r)
end
"Pass 2, Vx: z[a, b] = Y₂[a+sx, b] + Y₁[a+sx, b+1]; Vy: z[a, b] = Y₄[a, b+sy] + Y₃[a+1, b+sy]."
@inline patch_zx(Y, a, b, sx) = bget(Y, 2, CartesianIndex(a + sx, b)) + bget(Y, 1, CartesianIndex(a + sx, b + 1))
@inline patch_zy(Y, a, b, sy) = bget(Y, 4, CartesianIndex(a, b + sy)) + bget(Y, 3, CartesianIndex(a + 1, b + sy))
@inline keep(::Nothing, a, b) = true
@inline keep(m, a, b) = @inbounds !iszero(m[a, b])
function patch_solve_cpu!(z, Y, f, m, sx, sy)
    T = eltype(z)
    @inbounds for b in axes(z, 2)
        if f == 1
            @simd for a in axes(z, 1)
                z[a, b] = ifelse(keep(m, a, b), patch_zx(Y, a, b, sx), zero(T))
            end
        else
            @simd for a in axes(z, 1)
                z[a, b] = ifelse(keep(m, a, b), patch_zy(Y, a, b, sy), zero(T))
            end
        end
    end
    return nothing
end
function patch_dr_cpu!(du, u, Y, f, m, sx, sy, α, β, s)
    T = eltype(du)
    @inbounds for b in axes(du, 2)
        @simd for a in axes(du, 1)
            z = f == 1 ? patch_zx(Y, a, b, sx) : patch_zy(Y, a, b, sy)
            k = keep(m, a, b)
            v = ifelse(k, β * du[a, b] - s * z, zero(T))
            du[a, b] = v
            u[a, b] += α * v                               # v = 0 on fixed entries: u unchanged
        end
    end
    return nothing
end

# --- construction ------------------------------------------------------------------------------------------------------

"""
Perturb each colour of each field in turn (periods: [`patch_periods`](@ref)), evaluate, accumulate the blocks of the
vertices holding a perturbed member: a Vx at (a, b) is member 2 of vertex (a + sx, b) and member 1 of (a + sx, b + 1);
a Vy at (a, b) is member 4 of vertex (a, b + sy) and member 3 of (a + 1, b + sy).
"""
function patch_probe_colours!(M::VertexStar2D, residual!::F, R, x, args::Tuple, th, ih, ms) where {F}
    Rs, xs = comps(R), comps(x)
    Fx, Fy = xs
    ps = patch_periods(xs)
    for f in 1:2
        xc, xbc, mc, p = xs[f], M.xb[f], ms[f], ps[f]
        for col in CartesianIndices(p)
            c = Tuple(col)
            xv, xbv, mv = colour_view(xc, c, p), colour_view(xbc, c, p), colour_view(mc, c, p)
            launch!(perturb_at!, xv, xbv, mv, th)                  # x = xb + h e_c (x = xb elsewhere)
            residual!(R, x, args...)
            if f == 1                                              # (member, first vertex) of the two sets
                probe_vertices!(M, Rs, Fx, Fy, ms, 2, (c[1] + M.sh[1], c[2]), p, ih)
                probe_vertices!(M, Rs, Fx, Fy, ms, 1, (c[1] + M.sh[1], c[2] + 1), p, ih)
            else
                probe_vertices!(M, Rs, Fx, Fy, ms, 4, (c[1], c[2] + M.sh[2]), p, ih)
                probe_vertices!(M, Rs, Fx, Fy, ms, 3, (c[1] + 1, c[2] + M.sh[2]), p, ih)
            end
            launch!(restore_at!, xv, xbv)                          # x = xb again
        end
    end
    return nothing
end
"Probe kernel on the vertices start:step:end (member k perturbed in each)."
function probe_vertices!(M::VertexStar2D, Rs, Fx, Fy, ms, k, start, step, ih)
    B1 = bslot(M.B, 1)
    nc = size(B1)
    (start[1] <= nc[1] && start[2] <= nc[2]) || return nothing
    Cv = view(B1, start[1]:step[1]:nc[1], start[2]:step[2]:nc[2])
    launch!(patch_probe_member_at!, Cv, M.B, Rs[1], Rs[2], M.R0[1], M.R0[2], Fx, Fy, ms[1], ms[2], k, start, step, ih,
            M.sh[1], M.sh[2])
    return nothing
end

"Sign of the probed diagonals of the blocks: +1 (R = A x - b) or -1 (R = b - A x)."
function patch_sign(M::VertexStar2D)
    d = (bslot(M.B, 1), bslot(M.B, 3), bslot(M.B, 6), bslot(M.B, 10))
    dmax, dmin = fmax(identity, d), -fmax(-, d)
    tol = 1000 * eps(realtype(d)) * max(dmax, -dmin)
    dmax > tol && dmin < -tol && throw(ArgumentError(
        "patch preconditioner: the diagonal changes sign (min $dmin, max $dmax)"))
    dmax == 0 && dmin == 0 && throw(ArgumentError("patch preconditioner: zero diagonal"))
    return dmin < 0 ? -1 : 1
end

"""
    l = patch_preconditioner!(M, residual!, R, x, args...; mask=nothing, h=1, base=:current)
    l = patch_preconditioner(residual!, R, x, args...; kw...)

Vertex-patch preconditioner of a DR scheme for 2D staggered velocity fields `x = (Vx, Vy)` (see
[`StarPatches`](@ref)): additive Schwarz on the blocks of the Jacobian `A = ∂R/∂x` of `residual!(R, x, args...)`
restricted to the two Vx and two Vy around each grid vertex, `M⁻¹ = Σ_vertices Pᵀ (P A Pᵀ)⁻¹ P`, the blocks probed
(one colour probing per field, periods (2, 3) for Vx and (3, 2) for Vy: 12 residual evaluations, plus two),
symmetrised and inverted.
Requirements: rows that couple only to unknowns within one grid spacing in each direction (each field on itself and
on the other; couplings reaching further are not detected and contaminate the blocks), a positive diagonal (otherwise an
`ArgumentError`). Blocks are inverted after scaling to a unit diagonal, by a Cholesky factorisation with pivots
clamped at `16 eps`: exact when the block is resolved at the working precision (a divergence-free eigenvalue below the
precision, e.g. Float32 in a very weak inclusion, is set to `16 eps` and decoupled). A block that is not positive
definite (non-positive diagonal entry, or a pivot below `-√eps`) is an `ArgumentError`.

These blocks contain the local divergence-free velocity fields, which a grad-div term (penalty, Powell-Hestenes or
bulk-viscosity term `γ ∇(∇·v)`) does not resist: where `γ ≫ η` (e.g. weak inclusions) they are near-null modes of
`A` that Jacobi or single-field line preconditioners leave unconverged, unseen by residual-based stopping tests. Vertex
patches converge them. λmax of `M⁻¹A` is about 4 (overlap of the patches), as for Jacobi; estimate it with
[`λmax_lanczos!`](@ref) (keyword `M`).

- `mask`, `h`, `base`: as in [`probe`](@ref). Fixed entries (and entries outside the arrays) are identity rows of the
  blocks, decoupled from the unknowns.

Returns `(; M, s, nres)`: `s = ±1` the sign of the diagonal, `nres` the number of residual evaluations. `x` is restored
on return and `R` holds `R(x)`. Does not allocate on the CPU.
"""
function patch_preconditioner!(M::VertexStar2D, residual!::F, R, x, args::Vararg{Any,N}; mask=nothing, h=1,
                               base=:current) where {F,N}
    Rs, xs = comps(R), comps(x)
    check_fields(Rs, xs)
    check_workspace(M.x0, xs, "x"); check_workspace(M.R0, Rs, "R")
    ms = masks(mask, xs)
    check_masks(ms, xs)
    T  = realtype(xs)
    th = T(h); ih = one(T) / th
    copy2!(M.x0, xs)                                           # state to restore
    if base === :zero
        fzero!(M.xb)
    elseif base === :current
        copy2!(M.xb, xs)
    else
        throw(ArgumentError("base: :current or :zero"))
    end
    bzero!(M.B)
    copy2!(xs, M.xb)
    residual!(restructure(R, M.R0), x, args...)                # R0 = R(xb)
    patch_probe_colours!(M, residual!, R, x, args, th, ih, ms)
    synchronize(xs)
    copy2!(xs, M.x0)
    residual!(R, x, args...)                                   # restore R(x)
    s = patch_sign(M)
    M.s[] = s
    B1 = bslot(M.B, 1)
    launch!(patch_factor_at!, B1, M.B, xs[1], xs[2], ms[1], ms[2], M.sh[1], M.sh[2], T(s))
    fmax(v -> !isfinite(v), (M.B.a,)) && throw(ArgumentError(
        "patch preconditioner: a block is not positive definite (a non-positive diagonal entry, or a pivot " *
        "below -√eps after scaling to a unit diagonal)"))
    nres = 2 + sum(map(prod, patch_periods(xs)))
    return (; M, s, nres)
end
"""
    l = patch_preconditioner(residual!, R, x, args...; mask=nothing, h=1, base=:current)

[`patch_preconditioner!`](@ref) in a new [`StarPatches`](@ref) workspace (allocates it), centred on `center`
(`:vertex` in 2D, `:edge` in 3D by default).
"""
patch_preconditioner(residual!::F, R, x, args::Vararg{Any,N}; center::Symbol=default_center(x), kw...) where {F,N} =
    patch_preconditioner!(StarPatches(R, x; center), residual!, R, x, args...; kw...)

# --- application -------------------------------------------------------------------------------------------------------

"""
    patch_solve!(z, M::VertexStar2D, r; mask=nothing)

`z = M⁻¹ r` (fields with the structure of the unknowns): each unknown sums the rows of the inverse blocks of its two
vertices. On fixed entries `z = 0`.
"""
function patch_solve!(z, M::VertexStar2D, r; mask=nothing)
    zs, rs = comps(z), comps(r)
    check_same(zs, rs, "patch_solve!: r"); check_workspace(M.x0, zs, "patch_solve!")
    ms = masks(mask, zs)
    check_masks(ms, zs)
    if isgpu(zs[1])
        launch!(patch_solve_at!, zs[1], 1, M.B, rs[1], rs[2], ms[1], ms[2], ms[1], M.sh[1], M.sh[2])
        launch!(patch_solve_at!, zs[2], 2, M.B, rs[1], rs[2], ms[1], ms[2], ms[2], M.sh[1], M.sh[2])
    else
        vertex_solve_cpu!(M.Y, M.B, rs[1], rs[2], ms[1], ms[2], M.sh[1], M.sh[2])
        patch_solve_cpu!(zs[1], M.Y, 1, ms[1], M.sh[1], M.sh[2])
        patch_solve_cpu!(zs[2], M.Y, 2, ms[2], M.sh[1], M.sh[2])
    end
    return z
end

"""
    dr_update!(u, ∂u∂τ, R, M::VertexStar2D, p::DRParams; mask=nothing)

The DR update with the vertex-patch preconditioner (one kernel per field):

    ∂u∂τ = β ∂u∂τ - s M⁻¹ R,    u += α ∂u∂τ

on the unknowns (fixed entries unchanged; `∂u∂τ = 0` there). Sizes are checked (`DimensionMismatch`).
"""
function dr_update!(u, ∂u∂τ, R, M::VertexStar2D, p::DRParams; mask=nothing)
    us, ds, Rs = comps(u), comps(∂u∂τ), comps(R)
    ms = masks(mask, us)
    check_same(ds, us, "dr_update!: ∂u∂τ"); check_same(Rs, us, "dr_update!: R"); check_masks(ms, us)
    check_workspace(M.x0, us, "dr_update!: M")
    T = eltype(ds[1])
    α, β, s = T(p.α), T(p.β), T(p.s)
    if isgpu(ds[1])                                        # one kernel per field, each vertex solved by its members
        launch!(patch_dr_at!, ds[1], us[1], 1, M.B, Rs[1], Rs[2], ms[1], ms[2], ms[1], M.sh[1], M.sh[2], α, β, s)
        launch!(patch_dr_at!, ds[2], us[2], 2, M.B, Rs[1], Rs[2], ms[1], ms[2], ms[2], M.sh[1], M.sh[2], α, β, s)
    else                                                   # CPU: each vertex solved once, then gathered
        vertex_solve_cpu!(M.Y, M.B, Rs[1], Rs[2], ms[1], ms[2], M.sh[1], M.sh[2])
        patch_dr_cpu!(ds[1], us[1], M.Y, 1, ms[1], M.sh[1], M.sh[2], α, β, s)
        patch_dr_cpu!(ds[2], us[2], M.Y, 2, ms[2], M.sh[1], M.sh[2], α, β, s)
    end
    return nothing
end

"""
    λmin_rayleigh(R, R0, ∂u∂τ, M::StarPatches, α; mask=nothing)

Rayleigh-quotient estimate of the smallest eigenvalue of `M⁻¹A` from the last increment `Δu = α ∂u∂τ` and the residual
change `R - R0 = s A Δu`, in the `A` inner product (only `M⁻¹` is available):
`(R - R0)ᵀ M⁻¹ (R - R0) / (α |∂u∂τᵀ(R - R0)|)`. One application of `M⁻¹`. Used by [`update_dr_parameters!`](@ref)
when `M` is passed in place of the Jacobi preconditioner.
"""
function λmin_rayleigh(R, R0, ∂u∂τ, M::StarPatches, α; mask=nothing)
    Rs, R0s, ds = comps(R), comps(R0), comps(∂u∂τ)
    ms = masks(mask, ds)
    tforeach((wc, rc, r0c) -> (wc .= rc .- r0c), M.W, Rs, R0s)
    patch_solve!(M.Z, M, M.W; mask)
    num = fmapsum(restart_dot, ms, M.W, M.Z)
    den = fmapsum(restart_dot, ms, ds, M.W)
    return den != 0 ? abs(num) / (α * abs(den)) : zero(num)
end

# --- λmax of M⁻¹A: Lanczos on A M⁻¹ in the M⁻¹ inner product -------------------------------------------------------

"""
out = s (R(xb + h̃ v) - R(xb)) / h̃ = A v on the unknowns (0 on fixed entries): one residual evaluation. h̃ = h / max|v|:
a perturbation of size h whatever the scale of v (the Lanczos vectors are tiny in the M⁻¹ norm, and R(xb) may hold a
large forcing: in Float32, R(xb + h v) - R(xb) would cancel).
"""
function patch_apply_A!(out, lw::LanczosWorkspace, v, residual!::F, R, x, args::Tuple, th, s, ms) where {F}
    xs, Rs = comps(x), comps(R)
    vmax = fmax(abs, v)
    T = typeof(th)
    hv = vmax > 0 ? th / T(vmax) : th
    tforeach((xc, xbc, vc) -> (xc .= xbc .+ hv .* vc), xs, lw.xb, v)
    residual!(R, x, args...)
    sih = s / hv
    tforeach((oc, Rc, R0c) -> (oc .= sih .* (Rc .- R0c)), out, Rs, lw.R0)
    apply_mask!(out, ms)
    return out
end

# λmax_lanczos! with the keyword M: Lanczos on K = A M⁻¹ (the spectrum of M⁻¹A), self-adjoint in the M⁻¹ inner product.
# With q_j M⁻¹-orthonormal and z_j = M⁻¹ q_j: α_j = z_jᵀ A z_j, w = A z_j - α_j q_j - β_{j-1} q_{j-1},
# β_j = (wᵀ M⁻¹ w)^½. One residual evaluation (A z_j) and one M⁻¹ per step; the norms involve no finite difference
# (in the A inner product they would, and lose orthogonality in Float32). The q_j are kept in lw.Q, so the Ritz vector
# u = Σ c_j q_j is in the space of the start vector (a warm restart with v0 = u is consistent); z_j in lw.W, M⁻¹ w in
# lw.vp, w in lw.w.
function λmax_lanczos_M!(lw::LanczosWorkspace, M::StarPatches, residual!::F, R, x, args::Tuple;
                         mask, k, v0, h, bound, base, reorthogonalize, rtol, seed) where {F}
    bound in (:ritz, :safe, :sharp) || throw(ArgumentError("bound: :ritz, :safe or :sharp"))
    1 <= k <= kmax(lw) || throw(ArgumentError("k = $k: 1 ≤ k ≤ $(kmax(lw)) (LanczosWorkspace size)"))
    reorthogonalize && throw(ArgumentError("λmax_lanczos! with patches: reorthogonalize is not supported"))
    Rs, xs = comps(R), comps(x)
    check_fields(Rs, xs)
    check_workspace(lw.x0, xs, "x"); check_workspace(lw.R0, Rs, "R"); check_workspace(M.x0, xs, "M")
    ms = masks(mask, xs)
    T  = realtype(xs)
    tol = rtol === nothing ? sqrt(eps(T)) : Float64(rtol)
    th = T(h)
    s  = M.s[]
    s == 0 && throw(ArgumentError("λmax_lanczos!: patches not built (patch_preconditioner!)"))
    copyfields!(lw.x0, xs)
    if base === :zero
        fzero!(lw.xb)
    elseif base === :current
        copyfields!(lw.xb, xs)
    else
        throw(ArgumentError("base: :current or :zero"))
    end
    copyfields!(xs, lw.xb)
    residual!(restructure(R, lw.R0), x, args...)           # R0 = R(xb)
    q = lw.Q[1]
    if v0 === nothing
        tforeach(q, ms, ntuple(identity, Val(length(xs)))) do qc, mc, c
            launch!(random_at!, qc, mc, UInt64(seed) * 0x2545f4914f6cdd1d + UInt64(c))
        end
    else
        copyfields!(q, comps(v0))
        apply_mask!(q, ms)
    end
    z = patch_solve!(lw.W, M, q; mask)
    nq = sqrt(max(fdot(q, z), zero(T)))
    nq > 0 || throw(ArgumentError("Lanczos: zero start vector"))
    tforeach(qc -> (qc ./= nq), q); tforeach(zc -> (zc ./= nq), z)
    α, β = lw.α, lw.β
    βp = zero(T)
    nm = 0
    nres = 2
    for j in 1:k
        q, z = lw.Q[j], lw.W
        w = patch_apply_A!(lw.w, lw, z, residual!, R, x, args, th, s, ms)   # A z_j
        nres += 1
        a = fdot(w, z)
        nm = j
        α[j] = a
        if j == 1
            let a = a
                tforeach((wc, qc) -> (wc .-= a .* qc), w, q)
            end
        else
            let a = a, βp = βp
                tforeach((wc, qc, qpc) -> (wc .-= a .* qc .+ βp .* qpc), w, q, lw.Q[j-1])
            end
        end
        zn = patch_solve!(lw.vp, M, w; mask)               # M⁻¹ w
        b  = sqrt(max(fdot(w, zn), zero(T)))
        β[j] = b
        (j == k || b <= 10eps(T) * abs(a) || ritz_converged(lw, α, β, j, tol)) && break
        let b = b
            tforeach((qc, wc) -> (qc .= wc ./ b), lw.Q[j+1], w)
            tforeach((zc, znc) -> (zc .= znc ./ b), z, zn)
        end
        βp = b
    end
    synchronize(xs)
    fcopy!(xs, lw.x0)
    residual!(R, x, args...)                               # restore R(x)
    θ    = tri_eigval(α, β, nm, nm)
    θmin = tri_eigval(α, β, nm, 1)
    c    = tri_topvector!(lw.z, lw.dd, lw.ll, α, β, nm, θ)
    bound_safe, bound_sharp = θ + abs(β[nm]), θ + abs(β[nm] * c[nm])
    fzero!(lw.u)
    for i in 1:nm
        zi = T(c[i])
        tforeach((uc, qc) -> (uc .+= zi .* qc), lw.u, lw.Q[i])
    end
    λ = bound === :ritz ? θ : bound === :safe ? bound_safe : bound_sharp
    return (; λmax=λ, θ, θmin, bound_safe, bound_sharp, u=restructure(x, lw.u), s, nsteps=nm, nres)
end
