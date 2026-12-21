# Powell-Hestenes (augmented Lagrangian) outer loop: inexact inner DR solves and the penalty parameter.

"""
    ph = PHControl(T=Float64; mode=:balanced, σ=0.3, rel_drop=1e-3)

Stopping rule of the inner DR solve of a Powell-Hestenes (PH) outer loop, `p ← p + γ Rp` after each inner solve:

    for itPH = 1:maxPH
        ph_begin!(ph, err_glob, err_p, ϵ)
        while !ph.converged && ...
            # DR iteration
            check && ph_check!(ph, err_dr, ‖R‖, ‖J‖)
        end
        p .+= γ .* Rp; invalidate!(dr)
    end

- `mode = :balanced`: the inner solve stops once `‖R‖ ≤ σ ‖J‖` for each block of unknowns, where `J` is the change of
  that block's residual that the next PH update will cause (e.g. `J = ∇(γ Rp)` for the momentum equations). Solving
  further is wasted: the residual jumps by `‖J‖` at the update. Falls back to `:fixed` once the pressure error
  `err_p ≤ ϵ` (then `J` is too small to be a useful target). `0 < σ < 1`.
- `mode = :fixed`: the inner solve stops once `err_dr ≤ rel_drop · err_glob` (relative drop per PH iteration).

`T` is the floating-point type of the tolerances. Only scalars are passed: the norms are computed by the solver, on any
grid and backend. See [`ph_begin!`](@ref), [`ph_check!`](@ref).
"""
mutable struct PHControl{T<:AbstractFloat}
    mode::Symbol
    σ::T
    rel_drop::T
    balanced::Bool   # balanced test active in the current PH iteration
    ϵ_dr::T          # :fixed tolerance of the current PH iteration
    converged::Bool  # the inner solve can stop
end
function PHControl(::Type{T}=Float64; mode::Symbol=:balanced, σ=0.3, rel_drop=1e-3) where {T<:AbstractFloat}
    mode in (:balanced, :fixed) || throw(ArgumentError("mode = :balanced or :fixed"))
    0 < σ < 1 || throw(ArgumentError("σ = $σ: 0 < σ < 1"))
    rel_drop > 0 || throw(ArgumentError("rel_drop = $rel_drop: must be positive"))
    return PHControl{T}(mode, T(σ), T(rel_drop), false, zero(T), false)
end

"""
    ph_begin!(ph::PHControl, err_glob, err_p, ϵ)

Start a PH iteration: choose the stopping rule of the inner solve from the global error `err_glob`, the pressure
(constraint) error `err_p` and the tolerance `ϵ`, and reset `ph.converged`.
"""
function ph_begin!(ph::PHControl{T}, err_glob, err_p, ϵ) where {T}
    ph.balanced  = ph.mode === :balanced && err_p > ϵ
    ph.ϵ_dr      = ph.balanced ? zero(T) : T(err_glob*ph.rel_drop)
    ph.converged = false
    return ph
end

"""
    converged = ph_check!(ph::PHControl, err_dr, R, J)

Test at a residual check of the inner solve. `err_dr`: error of the inner solve (used by `:fixed`). `R`, `J`: norm of
the residual and of its jump at the next PH update (used by `:balanced`), scalars or tuples with one entry per block of
unknowns (e.g. `(‖R_V‖, ‖R_Pf‖)` and `(‖J_V‖, ‖J_Pf‖)` for a two-phase solver). Sets and returns `ph.converged`.
"""
ph_check!(ph::PHControl, err_dr, R::Real, J::Real) = ph_check!(ph, err_dr, (R,), (J,))
function ph_check!(ph::PHControl, err_dr, R::Tuple, J::Tuple)
    length(R) == length(J) || throw(DimensionMismatch("R and J: same number of blocks"))
    ph.converged = ph.balanced ? _balanced(ph.σ, R, J) : err_dr <= ph.ϵ_dr
    return ph.converged
end
_balanced(σ, R::Tuple, J::Tuple) = first(R) <= σ*first(J) && _balanced(σ, Base.tail(R), Base.tail(J))
_balanced(σ, ::Tuple{}, ::Tuple{}) = true

"""
    ph_penalty!(γ, η; f=2.5, γ_phy=nothing, ηref=median(η))

In-place form of [`ph_penalty`](@ref): writes the penalty into `γ`. Allocates nothing when `ηref` is given.
"""
function ph_penalty!(γ, η; f=2.5, γ_phy=nothing, ηref=_median(η))
    T = eltype(γ)
    fT, r = T(f), T(ηref)
    if γ_phy === nothing
        γ .= fT .* max.(η, r)
    else
        γp = γ_phy isa Number ? T(γ_phy) : γ_phy    # a Float64 scalar must not reach a Float32 kernel (Metal)
        γ .= min.(γp, fT .* max.(η, r))
    end
    return γ
end
"""
    γ = ph_penalty(η; f=2.5, γ_phy=nothing, ηref=median(η))
    ph_penalty!(γ, η; f=2.5, γ_phy=nothing, ηref=median(η))

Penalty parameter of the PH iterations from the viscosity field `η` (at the pressure points):

    γ = min(γ_phy, f max(η, ηref))

- `f η`: a pressure mode controlled by a viscosity `η` is reduced by ≈ `1/(1 + f)` per PH iteration, whatever the
  viscosity contrast. A scalar penalty from statistics of `η` cannot do that, and its best factor varies by orders of
  magnitude from one problem to another.
- `ηref` (default: the median of `η`, i.e. the dominant phase): floor. The pressure of a weak inclusion is set by the
  surrounding matrix, not by its own viscosity; without the floor such modes converge very slowly.
- `γ_phy` (scalar or field, e.g. the bulk viscosity or `K Δt`; `nothing`: incompressible): cap. With `γ = γ_phy` the
  PH update solves the compressible part of the pressure exactly, and larger values are unstable. Replaces the
  harmonic mean of `γ_phy` and a numerical penalty.

The factor `f` is not critical: `f ≈ 2.5–6` is close to optimal over the problems of the Validation page. Allocates one
host copy of `η` for the median; pass `ηref` to avoid it.
"""
ph_penalty(η; kw...) = ph_penalty!(similar(η), η; kw...)

function _median(x)
    v = sort!(vec(Array(x)))
    n = length(v)
    return isodd(n) ? v[(n+1)÷2] : (v[n÷2] + v[n÷2+1])/2
end

"""
    d = PHDeflation(modes...; stiffness=nothing, weights=nothing, memory=3, maxratio=100)
    c = ph_deflate!(P, Rp, γ, d; ω=1)
    ph_deflation_reset!(d)

Deflation of soft pressure modes in a Powell-Hestenes loop. The update `P ← P + γ Rp` reduces the error along an
eigenvector `φ` of the Schur complement `S` (eigenvalue `s`) by the factor `1/(1 + γ s)`, close to one for a soft mode
`γ s ≪ 1`: e.g. the level of the pressure with a free surface held by a stabilisation spring `k` (`s = 1/(k H)`, `H` the
depth), or the pressure of a weakly coupled region. After the plain update, `ph_deflate!` corrects `P` along each mode:

    P ← P + c φ,   c = ω r / s,   r = ⟨φ, Rp⟩ / ⟨φ, φ⟩     (with the plain update: the exact correction along φ)

- `modes`: arrays of the shape of `P`, or `:constant` (default when no mode is given) for the uniform pressure. Each
  mode is corrected independently: they should be (nearly) S-orthogonal, e.g. constants on disjoint regions.
- `stiffness`: `s` per mode (a number, or a tuple/vector with one entry per mode), in the units of `Rp / P` (e.g.
  `Rp = -∇·v`: `s = 1/(k H)` for the free-surface level). `nothing`: estimated by a secant along the mode from successive
  PH iterations, `ŝ_γ = (r_prev - r) / Δ_prev` (`Δ_prev` the total increment of `P` along φ at the previous update), and
  `c = ω (r / ŝ_γ - Δ_plain)` with `Δ_plain = ⟨φ, γ Rp⟩ / ⟨φ, φ⟩`. No correction until two iterations are recorded, or
  when no estimate is positive. With inexact inner solves the response to a large correction is not complete at the
  next PH iteration: the secant then underestimates `ŝ_γ`, and the correction overshoots. The largest positive estimate
  of the last `memory` iterations is used (an overestimate only under-corrects), and `|c| ≤ maxratio |Δ_plain|`.
  A known stiffness is more robust: prefer it when the physics gives it.
- `weights`: inner-product weights (e.g. cell volumes on a non-uniform grid), `nothing`: unweighted.
- `γ`: the penalty used in the plain update (a number or a field).
- `ω`: relaxation of the correction.

Call `ph_deflate!(P, Rp, γ, d)` right after `P .+= γ .* Rp`, with the same `Rp` (the residual before the update).
Returns the corrections `c` (a vector, one per mode). `ph_deflation_reset!` forgets the secant history (e.g. at a new
time step, or after a change of the coefficients). Works on any array backend (one reduction per mode and product).
"""
mutable struct PHDeflation{M<:Tuple,W,T<:AbstractFloat}
    modes::M
    w::W
    s::Vector{T}        # given stiffness (NaN: estimated)
    r::Vector{T}        # previous projected residual
    Δ::Vector{T}        # previous total increment along the mode
    ŝ::Matrix{T}        # last secant estimates (memory × modes; NaN: none)
    n::Int              # updates recorded since the last reset
    maxratio::T
end
function PHDeflation(modes...; stiffness=nothing, weights=nothing, memory=3, maxratio=100,
                     T::Type{<:AbstractFloat}=Float64)
    ms = isempty(modes) ? (:constant,) : modes
    for m in ms
        (m === :constant || m isa AbstractArray) || throw(ArgumentError("PHDeflation: a mode is an array or :constant"))
    end
    nm = length(ms)
    s = stiffness === nothing ? fill(T(NaN), nm) :
        stiffness isa Number  ? fill(T(stiffness), nm) : T.(collect(stiffness))
    length(s) == nm || throw(DimensionMismatch("stiffness: one value per mode ($nm)"))
    all(x -> isnan(x) || x > 0, s) || throw(ArgumentError("stiffness must be positive"))
    maxratio > 0 || throw(ArgumentError("maxratio must be positive"))
    memory >= 1 || throw(ArgumentError("memory ≥ 1"))
    return PHDeflation{typeof(ms),typeof(weights),T}(ms, weights, s, zeros(T, nm), zeros(T, nm),
                                                     fill(T(NaN), memory, nm), 0, T(maxratio))
end

ph_deflation_reset!(d::PHDeflation) = (d.n = 0; fill!(d.r, 0); fill!(d.Δ, 0); fill!(d.ŝ, NaN); d)

# ⟨φ, a⟩ and ⟨φ, φ⟩ (weights w), on any backend; φ = :constant without a ones array
_pdot(::Val{:constant}, a, ::Nothing) = Float64(sum(a))
_pdot(::Val{:constant}, a, w)         = Float64(mapreduce(*, +, w, a))
_pdot(φ::AbstractArray, a, ::Nothing) = Float64(mapreduce(*, +, φ, a))
_pdot(φ::AbstractArray, a, w)         = Float64(sum(w .* φ .* a))
_pnorm2(::Val{:constant}, P, ::Nothing) = Float64(length(P))
_pnorm2(::Val{:constant}, P, w)         = Float64(sum(w))
_pnorm2(φ::AbstractArray, P, w)         = _pdot(φ, φ, w)
_mode(m) = m === :constant ? Val(:constant) : m
_scaled(γ::Number, Rp) = Rp                     # (γ uniform: Δ_plain = γ r, no product field)
_scaled(γ, Rp)         = γ .* Rp

function ph_deflate!(P, Rp, γ, d::PHDeflation{M,W,T}; ω=1) where {M,W,T}
    size(Rp) == size(P) || throw(DimensionMismatch("P and Rp: same size"))
    c = zeros(T, length(d.modes))
    for (i, m) in enumerate(d.modes)
        φ  = _mode(m)
        φφ = _pnorm2(φ, P, d.w)
        r  = _pdot(φ, Rp, d.w) / φφ
        Δp = γ isa Number ? Float64(γ) * r : _pdot(φ, _scaled(γ, Rp), d.w) / φφ
        ci = 0.0
        if !isnan(d.s[i])
            ci = ω * r / d.s[i]
        elseif d.n >= 1
            ŝn = d.Δ[i] != 0 ? (d.r[i] - r) / d.Δ[i] : NaN   # effective (augmented) stiffness along φ
            mem = size(d.ŝ, 1)
            d.ŝ[mod1(d.n, mem), i] = isfinite(ŝn) && ŝn > 0 ? ŝn : NaN
            ŝ = maximum(x -> isnan(x) ? -Inf : x, view(d.ŝ, :, i))   # conservative: the largest recent estimate
            if ŝ > 0
                ci = ω * (r / ŝ - Δp)
                lim = d.maxratio * abs(Δp)
                ci = clamp(ci, -lim, lim)
            end
        end
        if ci != 0
            cT = eltype(P)(ci)                          # (a Float64 scalar must not reach a Float32 kernel)
            m === :constant ? (P .+= cT) : (P .+= cT .* m)
        end
        d.r[i] = r; d.Δ[i] = Δp + ci; c[i] = ci
    end
    d.n += 1
    return c
end
