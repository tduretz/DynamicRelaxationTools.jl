# Extreme eigenpairs of the symmetric tridiagonal Lanczos matrix T (diagonal α, off-diagonal β), on the host in
# Float64 and without allocation: eigenvalues by Sturm-sequence bisection, the eigenvector of the largest by inverse
# iteration (σI - T is positive definite for σ above the largest eigenvalue: LDLᵀ without pivoting is stable).

"Number of eigenvalues of T (n × n) smaller than x (Sturm sequence)."
function sturm_count(α, β, n, x)
    c, d = 0, 1.0
    for i in 1:n
        d = (α[i] - x) - (i == 1 ? 0.0 : β[i-1]^2 / d)
        d == 0 && (d = -eps(abs(x) + 1.0))
        d < 0 && (c += 1)
    end
    return c
end

"Gershgorin interval of T."
function tri_interval(α, β, n)
    lo, hi = Inf, -Inf
    for i in 1:n
        r = (i > 1 ? abs(β[i-1]) : 0.0) + (i < n ? abs(β[i]) : 0.0)
        lo, hi = min(lo, α[i] - r), max(hi, α[i] + r)
    end
    return lo, hi
end

"The j-th smallest eigenvalue of T by bisection (to machine precision)."
function tri_eigval(α, β, n, j)
    lo, hi = tri_interval(α, β, n)
    for _ in 1:200
        mid = (lo + hi) / 2
        (mid <= lo || mid >= hi) && break
        sturm_count(α, β, n, mid) >= j ? (hi = mid) : (lo = mid)
    end
    return (lo + hi) / 2
end

"""
Unit eigenvector z of the largest eigenvalue θ of T, by 3 steps of inverse iteration on σI - T, σ slightly above θ.
`dd`, `ll`: work vectors (length ≥ n).
"""
function tri_topvector!(z, dd, ll, α, β, n, θ)
    lo, hi = tri_interval(α, β, n)
    σ = θ + 1e-10 * max(abs(lo), abs(hi), eps())
    dd[1] = σ - α[1]                                     # LDLᵀ of σI - T
    for i in 2:n
        ll[i] = -β[i-1] / dd[i-1]
        dd[i] = (σ - α[i]) + ll[i] * β[i-1]
    end
    for i in 1:n; z[i] = 1.0; end
    for _ in 1:3
        for i in 2:n; z[i] -= ll[i] * z[i-1]; end          # L w = z
        z[n] /= dd[n]                                    # D Lᵀ y = w
        for i in n-1:-1:1; z[i] = z[i] / dd[i] - ll[i+1] * z[i+1]; end
        nz = 0.0
        for i in 1:n; nz += z[i]^2; end
        nz = sqrt(nz)
        for i in 1:n; z[i] /= nz; end
    end
    return z
end

"""
Has the top Ritz pair of T (j × j) converged, `β_j |z_j| ≤ rtol θ` (the residual ‖B u − θ u‖ of the Ritz vector)?
`w`: work vectors `z`, `dd`, `ll` (length ≥ j). Past this point the Lanczos vectors lose orthogonality: stop.
"""
function ritz_converged(w, α, β, j, rtol)
    θ = tri_eigval(α, β, j, j)
    z = tri_topvector!(w.z, w.dd, w.ll, α, β, j, θ)
    return abs(β[j] * z[j]) <= rtol * abs(θ)
end
