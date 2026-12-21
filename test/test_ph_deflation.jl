# Deflation of soft pressure modes in a Powell-Hestenes loop (PHDeflation): an augmented-Lagrangian iteration with
# exact or inexact velocity solves, on a saddle-point problem whose Schur complement has a soft mode (the uniform
# pressure, as with a free surface held by a stabilisation spring), with a given and with an estimated stiffness.

using JLArrays, LinearAlgebra, Random

"Saddle point (A u + Bᵀ p = f, B u = g) with S = B A⁻¹ Bᵀ: eigenvalue `soft` along `φ` (default the constant), ~1 else."
function ph_saddle(m; n=3m, soft=1e-2, φ=ones(m), seed=1)
    rng = Random.Xoshiro(seed)
    A = (Q = qr(randn(rng, n, n)).Q; Q * Diagonal(range(1, 4; length=n)) * Q')
    U = Matrix(qr(hcat(φ, randn(rng, m, m - 1))).Q)           # U[:, 1] ∥ φ
    s = vcat(soft, range(0.5, 2; length=m - 1))
    L = cholesky(Symmetric(A)).L
    V = Matrix(qr(randn(rng, n, m)).Q)                         # B = U √s Vᵀ Lᵀ: S = B A⁻¹ Bᵀ = U s Uᵀ
    B = U * Diagonal(sqrt.(s)) * V' * L'
    return (; A=Symmetric(A), B, f=randn(rng, n), g=randn(rng, m), sφ=soft * dot(φ, φ) / dot(U[:, 1], U[:, 1]) / dot(φ, φ))
end

"PH iterations to ‖p - p*‖ < tol ‖p*‖ (velocity solve with relative error `noise`); returns (iterations, error)."
function ph_saddle_solve(pb; γ=1.0, defl=nothing, tol=1e-10, itmax=2000, noise=0.0, AT=Array)
    (; A, B, f, g) = pb
    m, n = size(B)
    K  = [Matrix(A) B'; B zeros(m, m)]
    ps = (K \ vcat(f, g))[n+1:end]
    Aγ = cholesky(Symmetric(Matrix(A) + γ * B' * B))
    p  = zeros(m); rng = Random.Xoshiro(7)
    for it in 1:itmax
        u  = Aγ \ (f + γ * B' * g - B' * p)
        u .*= 1 .+ noise .* randn(rng, n)
        Rp = B * u - g                                         # (sign: P ← P + γ Rp converges)
        pd, Rd = AT(p), AT(Rp)
        pd .+= γ .* Rd
        defl === nothing || ph_deflate!(pd, Rd, γ, defl)
        p = Array(pd)
        e = norm(p - ps) / norm(ps)
        e < tol && return (it, e)
    end
    return (itmax, norm(p - ps) / norm(ps))
end

@testset "PH deflation of soft modes" begin
    pb = ph_saddle(40; soft=1e-2)                              # contraction along the constant: 1/(1 + γ s) ≈ 0.99
    plain = ph_saddle_solve(pb)
    exact = ph_saddle_solve(pb; defl=PHDeflation(; stiffness=1e-2))
    est   = ph_saddle_solve(pb; defl=PHDeflation())
    @test plain[1] > 1000                                      # the soft mode dominates
    @test exact[1] <= 60 && exact[2] < 1e-10                   # stiff modes only: 1/(1 + γ s) ≤ 2/3, ≈ 57 for 1e-10
    @test est[1] <= exact[1] + 5 && est[2] < 1e-10             # secant estimate of the stiffness
    @test ph_saddle_solve(pb; defl=PHDeflation(:constant; stiffness=1e-2))[1] == exact[1]
    # a stiffness off by 2: the mode contracts by |1 - s/ŝ| = 0.5, still faster than the stiff modes
    @test ph_saddle_solve(pb; defl=PHDeflation(; stiffness=2e-2))[1] <= 60
    # a mode given as an array (a soft mode that is not the constant), and two modes at once
    φ = [i <= 20 ? 1.0 : -1.0 for i in 1:40]
    pb2 = ph_saddle(40; soft=5e-3, φ)
    @test ph_saddle_solve(pb2)[1] > 1000
    @test ph_saddle_solve(pb2; defl=PHDeflation(φ))[1] <= 60
    @test ph_saddle_solve(pb2; defl=PHDeflation(φ, :constant))[1] <= 60   # (the constant is stiff here: no harm)
    # inexact velocity solves (relative noise 1e-6): the secant estimate still removes the soft mode
    @test ph_saddle_solve(pb; defl=PHDeflation(), tol=1e-6, noise=1e-6)[1] <
          ph_saddle_solve(pb; tol=1e-6, noise=1e-6)[1] / 10
    # weights (e.g. cell volumes): uniform weights change nothing
    @test ph_saddle_solve(pb; defl=PHDeflation(; weights=fill(2.0, 40)))[1] == est[1]
    # reset, arguments
    d = PHDeflation(); ph_saddle_solve(pb; defl=d, itmax=3)
    @test d.n == 3 && ph_deflation_reset!(d).n == 0
    @test_throws ArgumentError PHDeflation(; stiffness=-1.0)
    @test_throws DimensionMismatch PHDeflation(:constant, φ; stiffness=(1.0,))
    @test_throws ArgumentError PHDeflation(:level)
    @test_throws DimensionMismatch ph_deflate!(zeros(3), zeros(4), 1.0, PHDeflation())
    # GPU-style arrays (JLArrays): same iterations
    @test ph_saddle_solve(pb; defl=PHDeflation(), AT=JLArray)[1] == est[1]
    @test ph_saddle_solve(pb2; defl=PHDeflation(JLArray(φ)), AT=JLArray)[1] == ph_saddle_solve(pb2; defl=PHDeflation(φ))[1]
end
