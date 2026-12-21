# Matrix-free Lanczos estimate of λmax of the (Jacobi-)preconditioned operator.

"""
    lw = LanczosWorkspace(R, x; k=20)

Work arrays of [`λmax_lanczos!`](@ref) for up to `k` Lanczos steps, for fields with the structure, sizes, element
type and backend of `R` and `x`: allocated once, reused by every call. Holds the `k` Lanczos vectors (for the Ritz
vector and the reorthogonalisation): memory `(k + 7) ×` the size of `x`. The Ritz vector of the last call is `lw.u`.
"""
struct LanczosWorkspace{X<:Tuple,Y<:Tuple}
    x0::X
    xb::X
    W::X
    vp::X
    w::X
    u::X
    R0::Y
    Q::Vector{X}
    α::Vector{Float64}
    β::Vector{Float64}
    z::Vector{Float64}
    dd::Vector{Float64}
    ll::Vector{Float64}
end
function LanczosWorkspace(R, x; k=20)
    Rs, xs = comps(R), comps(x)
    check_fields(Rs, xs)
    k >= 1 || throw(ArgumentError("k ≥ 1"))
    f() = fsimilar(xs)
    return LanczosWorkspace(f(), f(), f(), f(), f(), f(), fsimilar(Rs), [f() for _ in 1:k],
                            zeros(k), zeros(k), zeros(k), zeros(k), zeros(k))
end
kmax(lw::LanczosWorkspace) = length(lw.Q)

"Scaling W = |D|^(-1/2) on the unknowns, 0 on the fixed entries and where D = 0 (D = nothing: W = 1 on the unknowns)."
function lanczos_scaling!(W::Tuple, D, ms::Tuple)
    tforeach(c -> fill!(c, one(eltype(c))), W)
    apply_mask!(W, ms)
    D === nothing && return W
    Ds = comps(D)
    check_workspace(W, Ds, "D")
    tforeach(W, Ds) do Wc, Dc
        Wc .= ifelse.(iszero.(Dc), zero(eltype(Wc)), Wc ./ sqrt.(abs.(Dc)))
    end
    return W
end

"w = s W (R(xb + h W v) - R(xb)) / h: one residual evaluation (B v, B = s W A W)."
function apply_B!(lw::LanczosWorkspace, v, residual!::F, R, x, args::Tuple, th, ih, s) where {F}
    xs, Rs = comps(x), comps(R)
    tforeach((xc, xbc, Wc, vc) -> (xc .= xbc .+ th .* Wc .* vc), xs, lw.xb, lw.W, v)
    residual!(R, x, args...)
    sih = s * ih
    # ifelse, not W * (...): rows a residual leaves unwritten (masked) may hold anything, and 0 * NaN = NaN
    tforeach((wc, Wc, Rc, R0c) -> (wc .= ifelse.(iszero.(Wc), zero(eltype(wc)), sih .* Wc .* (Rc .- R0c))),
             lw.w, lw.W, Rs, lw.R0)
    return lw.w
end

"""
    l = λmax_lanczos!(lw, residual!, R, x, args...; D=nothing, M=nothing, mask=nothing, k=kmax, v0=nothing, h=1,
                      bound=:safe, base=:current, reorthogonalize=false, rtol=√eps, seed=1)
    l = λmax_lanczos(residual!, R, x, args...; k=20, kw...)

Largest eigenvalue of `D⁻¹A` (`D` given: the diagonal of `A`, e.g. from [`diagonal_preconditioner`](@ref) or
[`probe`](@ref)) or of `A` (`D = nothing`), `A = ∂R/∂x` the Jacobian of `residual!(R, x, args...)`, by `k` Lanczos
steps on the symmetric operator `B = s |D|^(-1/2) A |D|^(-1/2)`, matrix-free: `A v = (R(x + h v) - R(x)) / h`, one
residual evaluation per step. `s = ±1` makes `B` positive (`R = A x - b` or `R = b - A x`): the sign of `D`, or, if
`D = nothing`, of the first Rayleigh quotient. Assumes a symmetric `A` (or `D⁻¹A` similar to a symmetric matrix).

- `mask`: as in [`probe`](@ref); the fixed entries are not perturbed.
- `M`: an [`FSAIPreconditioner`](@ref) (built by [`fsai_preconditioner!`](@ref)) instead of `D`: λmax of `M A`, by
  Lanczos on `B = s G A Gᵀ` (same spectrum), through the residual `G R(x₀ + Gᵀ y)` in the variables `y` (`x₀ = 0` or
  the current `x`, see `base`). `u` is then in the variables `y` (pass it as `v0` to a later call with `M`). Or
  [`StarPatches`](@ref): λmax of `M⁻¹A`, by Lanczos on `A M⁻¹` in the `M⁻¹` inner product (needs only `M⁻¹`; `u` is then in
  the space of the residuals: pass it as `v0` to a later call with `M`).
- `base = :current`: `A v = (R(x + h v) - R(x)) / h` (Jacobian at `x`); `:zero`: `A v = (R(h v) - R(0)) / h`, for
  an affine residual: no cancellation with a large `x` (recommended in Float32).
- `v0`: start vector (e.g. the Ritz vector `u` of a previous call: warm restart); default a reproducible random
  vector (`seed`).
- `bound`: which estimate `λmax` returns. `:ritz`, the Ritz value θ (a lower bound, converging from below); `:safe`,
  θ + |β_k| (an upper bound in practice, for cold starts); `:sharp`, θ + |β_k z_k| = ‖B u - θ u‖ (residual bound:
  an eigenvalue lies within it of θ; for warm starts, when θ is already close to λmax).
- `rtol`: stop before `k` steps once the top Ritz pair has converged, `β_j |z_j| ≤ rtol θ` (default `√eps` of the field
  type). Past that point the vectors lose orthogonality and the last `β` (in the `:safe` bound) is unreliable.
- `reorthogonalize`: full reorthogonalisation against the stored Lanczos vectors. Without it, θ still converges to
  λmax (ghost copies only duplicate converged values).

`λmax_lanczos!` works in the [`LanczosWorkspace`](@ref) `lw` (`k ≤` its size) and does not allocate on the CPU
(the eigenvalues of the tridiagonal matrix by bisection, its top eigenvector by inverse iteration);
`λmax_lanczos` allocates a workspace for `k` steps. `x` is restored on return and `R` holds `R(x)`.

Returns `(; λmax, θ, θmin, bound_safe, bound_sharp, u, s, nsteps, nres)`: `θ`, `θmin` the extreme Ritz values
(`θmin` converges slowly: not a reliable λmin unless `k` reaches the number of unknowns), `u` the Ritz vector of θ
(`lw.u`, structure of `x`, in the scaled variables: pass it as `v0`), `nsteps` the number of Lanczos steps done,
`nres` the residual evaluations.
"""
function λmax_lanczos!(lw::LanczosWorkspace, residual!::F, R, x, args::Vararg{Any,N}; D=nothing, M=nothing, mask=nothing,
                       k=kmax(lw), v0=nothing, h=1, bound=:safe, base=:current, reorthogonalize=false, rtol=nothing,
                       seed=1) where {F,N}
    if M !== nothing                                       # FSAI (G A Gᵀ, src/fsai.jl) or patches (src/patches.jl)
        D === nothing || throw(ArgumentError("λmax_lanczos!: give either D (Jacobi) or M (FSAI, patches)"))
        return λmax_lanczos_M!(lw, M, residual!, R, x, args; mask, k, v0, h, bound, base, reorthogonalize, rtol, seed)
    end
    bound in (:ritz, :safe, :sharp) || throw(ArgumentError("bound: :ritz, :safe or :sharp"))
    1 <= k <= kmax(lw) || throw(ArgumentError("k = $k: 1 ≤ k ≤ $(kmax(lw)) (LanczosWorkspace size)"))
    Rs, xs = comps(R), comps(x)
    check_fields(Rs, xs)
    check_workspace(lw.x0, xs, "x"); check_workspace(lw.R0, Rs, "R")
    ms = masks(mask, xs)
    T  = realtype(xs)
    tol = rtol === nothing ? sqrt(eps(T)) : Float64(rtol)
    th = T(h); ih = one(T) / th
    lanczos_scaling!(lw.W, D, ms)
    s  = D === nothing ? 0 : diagonal_sign(comps(D))
    fcopy!(lw.x0, xs)                                      # state to restore
    if base === :zero
        fzero!(lw.xb)
    elseif base === :current
        fcopy!(lw.xb, xs)
    else
        throw(ArgumentError("base: :current or :zero"))
    end
    fcopy!(xs, lw.xb)
    residual!(restructure(R, lw.R0), x, args...)           # R0 = R(xb)
    # start vector, restricted to the unknowns; the Lanczos vectors live in lw.Q (v = Q[j], previous = Q[j-1])
    v = lw.Q[1]
    if v0 === nothing
        tforeach(v, ms, ntuple(identity, Val(length(xs)))) do vc, mc, c
            launch!(random_at!, vc, mc, UInt64(seed) * 0x2545f4914f6cdd1d + UInt64(c))
        end
    else
        fcopy!(v, comps(v0))
    end
    tforeach((vc, Wc) -> (vc .= ifelse.(iszero.(Wc), zero(eltype(vc)), vc)), v, lw.W)
    nv = fnorm(v)
    nv > 0 || throw(ArgumentError("Lanczos: zero start vector"))
    tforeach(vc -> (vc ./= nv), v)
    fzero!(lw.vp)                                          # the vector before Q[1]
    α, β = lw.α, lw.β
    βp = zero(T)
    nm = 0
    for j in 1:k
        v, vp = lw.Q[j], j == 1 ? lw.vp : lw.Q[j-1]
        w  = apply_B!(lw, v, residual!, R, x, args, th, ih, s == 0 ? 1 : s)
        a  = fdot(w, v)
        if s == 0                                          # sign from the first Rayleigh quotient
            s = a < 0 ? -1 : 1
            if s < 0
                tforeach(wc -> (wc .= .-wc), w)
                a = -a
            end
        end
        nm = j
        α[j] = a
        let a = a, βp = βp                                 # fresh bindings: no boxed captures
            tforeach((wc, vc, vpc) -> (wc .-= a .* vc .+ βp .* vpc), w, v, vp)
        end
        if reorthogonalize
            for i in 1:j
                q = lw.Q[i]
                r = fdot(q, w)
                tforeach((wc, qc) -> (wc .-= r .* qc), w, q)
            end
        end
        b = fnorm(w)
        β[j] = b
        (b <= 10eps(T) * abs(a) || j == k || ritz_converged(lw, α, β, j, tol)) && break
        let b = b
            tforeach((qc, wc) -> (qc .= wc ./ b), lw.Q[j+1], w)   # next Lanczos vector
        end
        βp = b
    end
    synchronize(xs)
    fcopy!(xs, lw.x0)
    residual!(R, x, args...)                               # restore R(x)
    # Ritz values and vector (host, Float64, no allocation)
    θ    = tri_eigval(α, β, nm, nm)
    θmin = tri_eigval(α, β, nm, 1)
    z    = tri_topvector!(lw.z, lw.dd, lw.ll, α, β, nm, θ)
    bound_safe, bound_sharp = θ + abs(β[nm]), θ + abs(β[nm] * z[nm])
    fzero!(lw.u)
    for i in 1:2:nm                                        # u = Σ z_i Q_i, two vectors per pass
        zi = T(z[i])
        if i < nm
            zj = T(z[i+1])
            tforeach((uc, qc, rc) -> (uc .+= zi .* qc .+ zj .* rc), lw.u, lw.Q[i], lw.Q[i+1])
        else
            tforeach((uc, qc) -> (uc .+= zi .* qc), lw.u, lw.Q[i])
        end
    end
    λ = bound === :ritz ? θ : bound === :safe ? bound_safe : bound_sharp
    return (; λmax=λ, θ, θmin, bound_safe, bound_sharp, u=restructure(x, lw.u), s, nsteps=nm, nres=nm + 2)
end
"""
    λmax_lanczos(residual!, R, x, args...; k=20, D=nothing, mask=nothing, v0=nothing, h=1, bound=:safe, base=:current,
                 reorthogonalize=false, seed=1)

[`λmax_lanczos!`](@ref) in a new [`LanczosWorkspace`](@ref) for `k` steps (allocates it).
"""
λmax_lanczos(residual!::F, R, x, args::Vararg{Any,N}; k=20, kw...) where {F,N} =
    λmax_lanczos!(LanczosWorkspace(R, x; k), residual!, R, x, args...; k, kw...)
