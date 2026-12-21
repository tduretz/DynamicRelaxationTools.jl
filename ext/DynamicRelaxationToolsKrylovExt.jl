module DynamicRelaxationToolsKrylovExt

# Krylov.jl solvers on DRT fields: all components in one flat vector (Krylov.jl's vector type: the backend array of the
# first component), the operator and the preconditioner as LinearAlgebra.mul! on it. The copies between the flat
# vector and the fields cost about 1 % of an operator application on a GPU.

using DynamicRelaxationTools, LinearAlgebra
import Krylov
import DynamicRelaxationTools: krylov_fields, solve_krylov!, precondition!, residual_sign, comps, masks, apply_mask!,
                               tforeach

const METHODS = (:cg, :cr, :minres, :fgmres, :gmres)

struct KrylovFields{W,V,TU}
    method::Symbol
    ws::W           # Krylov.jl workspace
    b::V            # right-hand side (flat)
    x0::TU          # the initial guess (components, a copy)
    u::TU           # components: input of the operator and of the preconditioner
    w::TU           # components: output
    offs::Vector{Int}
    n::Int
end

function krylov_fields(method::Symbol, x; memory::Integer=30)
    method in METHODS || throw(ArgumentError("krylov_fields: method in $METHODS, got :$method"))
    xs = comps(x)
    lens = map(length, xs); n = sum(lens); offs = collect(cumsum((0, lens[1:end-1]...)))
    b = similar(xs[1], eltype(xs[1]), n)
    S = typeof(b)
    ws = method in (:fgmres, :gmres) ? Krylov.krylov_workspace(Val(method), n, n, S; memory) :
                                       Krylov.krylov_workspace(Val(method), n, n, S)
    fs() = map(c -> fill!(similar(c, eltype(c), size(c)), zero(eltype(c))), xs)
    return KrylovFields(method, ws, b, fs(), fs(), fs(), offs, n)
end

function unflatten!(fs::Tuple, v, ks::KrylovFields)
    foreach((c, o) -> copyto!(c, 1, v, o + 1, length(c)), fs, Tuple(ks.offs)); return fs
end
function flatten!(v, fs::Tuple, ks::KrylovFields)
    foreach((c, o) -> copyto!(v, o + 1, c, 1, length(c)), fs, Tuple(ks.offs)); return v
end
"Back to the user's structure (an array or a tuple)."
like(x::AbstractArray, t::Tuple) = t[1]
like(::Tuple, t::Tuple) = t

"A v = s (R(x₀ + v) - R(x₀)), evaluated on the user's fields x (restored to x₀ afterwards)."
struct ResidualOperator{K,F,X,RU,XS,RS,A,M,T}
    ks::K
    residual!::F
    x::X            # the user's unknowns and residual (array or tuple), as residual! takes them
    R::RU
    xs::XS          # their components
    Rs::RS
    args::A
    ms::M
    R0::RS          # R(x₀) (components)
    s::T
end
Base.size(A::ResidualOperator) = (A.ks.n, A.ks.n)
Base.size(A::ResidualOperator, d::Integer) = A.ks.n
Base.eltype(A::ResidualOperator) = eltype(A.ks.b)
function LinearAlgebra.mul!(out::AbstractVector, A::ResidualOperator, v::AbstractVector)
    ks = A.ks
    unflatten!(ks.u, v, ks)
    apply_mask!(ks.u, A.ms)
    tforeach((xc, x0, uc) -> (xc .= x0 .+ uc), A.xs, ks.x0, ks.u)
    A.residual!(A.R, A.x, A.args...)
    tforeach((wc, rc, r0) -> (wc .= A.s .* (rc .- r0)), ks.w, A.Rs, A.R0)
    tforeach((xc, x0) -> copyto!(xc, x0), A.xs, ks.x0)
    apply_mask!(ks.w, A.ms)
    return flatten!(out, ks.w, ks)
end

"z = M v: the DRT preconditioner on the fields."
struct PrecOperator{K,P,M,X}
    ks::K
    P::P
    mask::M
    x::X            # the user's unknowns (their structure, for precondition!)
end
Base.size(P::PrecOperator) = (P.ks.n, P.ks.n)
Base.size(P::PrecOperator, d::Integer) = P.ks.n
Base.eltype(P::PrecOperator) = eltype(P.ks.b)
function LinearAlgebra.mul!(out::AbstractVector, P::PrecOperator, v::AbstractVector)
    ks = P.ks
    unflatten!(ks.u, v, ks)
    precondition!(like(P.x, ks.w), P.P, like(P.x, ks.u); mask=P.mask)
    return flatten!(out, ks.w, ks)
end

function solve_krylov!(x, ks::KrylovFields, residual!::F, R, args::Vararg{Any,N}; P=nothing,
                       s=(P === nothing ? -1 : residual_sign(P)), mask=nothing, rtol=1e-6, atol=0, itmax::Integer=0,
                       verbose::Integer=0) where {F,N}
    xs, Rs = comps(x), comps(R)
    length(xs) == length(ks.u) || throw(ArgumentError("solve_krylov!: $(length(xs)) fields, the workspace has $(length(ks.u))"))
    map(length, xs) == map(length, ks.u) || throw(DimensionMismatch("solve_krylov!: the fields do not match the workspace"))
    ms = masks(mask, xs)
    T = eltype(ks.b)
    tforeach((a, b) -> copyto!(a, b), ks.x0, xs)
    residual!(R, x, args...)
    R0 = map(copy, Rs)
    tforeach((wc, rc) -> (wc .= -s .* rc), ks.w, Rs); apply_mask!(ks.w, ms); flatten!(ks.b, ks.w, ks)   # b = -s R(x₀)
    A = ResidualOperator(ks, residual!, x, R, xs, Rs, args, ms, R0, T(s))
    kw = (; rtol=T(rtol), atol=T(atol), itmax, verbose)
    if P === nothing
        Krylov.krylov_solve!(ks.ws, A, ks.b; kw...)
    elseif ks.method in (:fgmres, :gmres)
        Krylov.krylov_solve!(ks.ws, A, ks.b; N=PrecOperator(ks, P, mask, x), ldiv=false, kw...)   # right
    else
        Krylov.krylov_solve!(ks.ws, A, ks.b; M=PrecOperator(ks, P, mask, x), ldiv=false, kw...)   # left, SPD
    end
    δ = Krylov.solution(ks.ws); st = Krylov.statistics(ks.ws)
    unflatten!(ks.u, δ, ks); apply_mask!(ks.u, ms)
    tforeach((xc, x0, uc) -> (xc .= x0 .+ uc), xs, ks.x0, ks.u)
    return (; niter=st.niter, solved=st.solved, status=st.status)
end

end
