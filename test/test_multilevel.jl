# Multilevel preconditioners (BPX, V-cycle) from rediscretised levels: transfers (exact adjoints), symmetry and
# positivity, DR iterations against Jacobi (1D Poisson, 2D Stokes prototypes), masks, argument checks.

const MLT = DynamicRelaxationTools
mlflat(t) = vcat(vec.(Array.(t isa Tuple ? collect(t) : [t]))...)

"DR (AR-DR) solve to ‖R‖/‖R(0)‖ < tol with Jacobi or a multilevel preconditioner; returns the iterations."
function ml_dr_solve(res!, mk, n, kind; layout, tol=1e-8, itmax=100_000, nmin=4, smoother=:jacobi, star_center=nothing)
    R, x, args = mk(n)
    if kind === :jacobi
        pc = diagonal_preconditioner(res!, R, x, args...; base=:zero); P = pc.P; s = pc.s
        λ  = λmax_lanczos(res!, R, x, args...; D=pc.D, k=20, base=:zero, bound=:safe).λmax
    else
        levels = []; m = n
        while true
            Rl, xl, al = mk(m); push!(levels, (; R=Rl, x=xl, args=al))
            (m ÷ 2 < nmin || isodd(m)) && break
            m ÷= 2
        end
        P = MultilevelPreconditioner(res!, levels; layout, kind, smoother, star_center); s = P.s[]
        λ = λmax_multilevel!(P).λmax
    end
    dr = DRParams(; ardr=true, nrestart=5, s); set_λmax!(dr, λ)
    R0, v = zeros_like(R), zeros_like(x)
    res!(R, x, args...); n0 = norm(mlflat(R))
    for it in 1:itmax
        res!(R, x, args...)
        it % 10 == 0 && norm(mlflat(R)) / n0 < tol && return it
        update_dr_parameters!(dr, R, R0, v, P, it)
        dr_update!(x, v, R, P, dr)
    end
    return itmax
end
ml_stokes(n) = (s = setup_stokes2D(n; comp=false); s[3][1] .= [sin(3i / n) * cos(2j / n) for i in 1:n, j in 1:n]; s[1:3])

@testset "Multilevel preconditioners" begin
    @testset "transfers: restriction = prolongationᵀ / 2ᴺ" begin
        for (codes, nf) in (((1,), (15,)), ((2,), (16,)), ((3,), (16,)), ((4,), (17,)), ((1, 2), (15, 16)),
                            ((2, 1), (16, 15)), ((4, 3), (17, 8)), ((1, 2, 4), (7, 8, 9)), ((5,), (16,)),
                            ((1, 5), (15, 16)), ((5, 1), (16, 15)), ((1, 5, 5), (7, 8, 6)),
                            ((6,), (5,)), ((1, 6), (15, 3)), ((6, 2), (1, 16)), ((4, 6, 3), (9, 2, 8)))
            N  = length(nf); nc = ntuple(d -> MLT.coarse_length(codes[d], nf[d]), N)
            Nc = count(!=(6), codes)                                        # coarsened directions (:keep: not)
            c  = randn(nc...); f = randn(nf...); Pc = zeros(nf...); Rf = zeros(nc...)
            pb = ntuple(d -> zeros(ntuple(q -> q <= d ? nf[q] : nc[q], N)...), N - 1)
            rb = ntuple(d -> zeros(ntuple(q -> q <= d ? nc[q] : nf[q], N)...), N - 1)
            MLT.prolong_field!(Pc, c, pb, codes); MLT.restrict_field!(Rf, f, rb, codes)
            # tolerance from the norms: the inner products of random fields may cancel (a relative test then fails)
            @test dot(f, Pc) ≈ 2^Nc * dot(Rf, c) atol = 1e-12 * norm(f) * norm(Pc)
        end
        # linear functions are interpolated exactly in the interior (faces, nodes)
        c = collect(1.0:7.0); f = zeros(15); MLT.prolong_field!(f, c, (), (1,)); @test f[2:14] ≈ collect(1.0:0.5:7.0)
        c = collect(1.0:5.0); f = zeros(9);  MLT.prolong_field!(f, c, (), (4,)); @test f ≈ collect(1.0:0.5:5.0)
        @test_throws ArgumentError MLT.coarse_length(1, 16)
        @test_throws ArgumentError MLT.coarse_length(2, 15)
        @test_throws ArgumentError MLT.layout_code(:edge)
        c = [1.0, 2.0, 3.0]; f = zeros(6); MLT.prolong_field!(f, c, (), (5,)); @test f == [1, 1, 2, 2, 3, 3]
        # :keep: the direction is not coarsened (sizes kept, also 1), the transfers along it are the identity
        @test MLT.layout_code(:keep) == 6
        @test MLT.coarse_length(6, 1) == 1 && MLT.coarse_length(6, 2) == 2 && MLT.coarse_length(6, 7) == 7
        c = randn(4); f = zeros(4); MLT.prolong_field!(f, c, (), (6,)); @test f == c
        r = zeros(4); MLT.restrict_field!(r, c, (), (6,)); @test r == c
        c = randn(7, 3); f = zeros(15, 3); MLT.prolong_field!(f, c, (zeros(15, 3),), (1, 6))
        for j in 1:3                                                       # each column: the 1D prolongation
            g = zeros(15); MLT.prolong_field!(g, c[:, j], (), (1,)); @test f[:, j] ≈ g
        end
    end

    @testset "flux-preserving transfer: divergence-free coarse fields stay divergence-free" begin
        # coarse field: discrete curl of a vertex stream function ψ (0 on the boundary), interior faces of an nc × nc grid
        nc, nf = 8, 16; H, h = 1 / nc, 1 / nf
        ψ = zeros(nc + 1, nc + 1); ψ[2:nc, 2:nc] .= [sin(1.7i + j^2) for i in 2:nc, j in 2:nc]
        Vx = [(ψ[i+1, j+1] - ψ[i+1, j]) / H for i in 1:nc-1, j in 1:nc]       # ∂ψ/∂y
        Vy = [-(ψ[i+1, j+1] - ψ[i, j+1]) / H for i in 1:nc, j in 1:nc-1]      # -∂ψ/∂x
        div(vx, vy, n, Δ) = [((i < n ? vx[i, j] : 0.0) - (i > 1 ? vx[i-1, j] : 0.0) +
                              (j < n ? vy[i, j] : 0.0) - (j > 1 ? vy[i, j-1] : 0.0)) / Δ for i in 1:n, j in 1:n]
        @test maximum(abs, div(Vx, Vy, nc, H)) < 1e-12
        for (cx, cy, robust) in (((1, 5), (5, 1), true), ((1, 2), (2, 1), false))   # (:face, :cell_constant) / (:face, :cell)
            fx, fy = zeros(nf - 1, nf), zeros(nf, nf - 1)
            MLT.prolong_field!(fx, Vx, (zeros(nf - 1, nc),), cx); MLT.prolong_field!(fy, Vy, (zeros(nf, nc - 1),), cy)
            dv = maximum(abs, div(fx, fy, nf, h)) / maximum(abs, Vx)
            robust ? (@test dv < 1e-12) : (@test dv > 1e-2)
        end
        @test MLT.layout_code(:cell_constant) == 5
    end

    @testset "symmetric positive definite, sizes checked" begin
        lay = ((:face, :cell), (:cell, :face))
        for kind in (:bpx, :vcycle)
            levels = [(R, x, a) = ml_stokes(n) for n in (32, 16, 8)]
            M = MultilevelPreconditioner(residual_stokes2D!, [(; R=l[1], x=l[2], args=l[3]) for l in levels]; layout=lay, kind)
            @test M.s[] == -1                                               # R = b - A x
            x = map(c -> randn(size(c)), levels[1][2]); y = map(c -> randn(size(c)), levels[1][2])
            Mx, My = map(similar, x), map(similar, x)
            multilevel_apply!(Mx, M, x); multilevel_apply!(My, M, y)
            @test MLT.fdot(x, My) ≈ MLT.fdot(Mx, y) rtol = 1e-10
            @test MLT.fdot(x, Mx) > 0
            l = λmax_multilevel!(M; bound=:ritz)
            @test 0 < l.θ <= λmax_multilevel!(M; bound=:safe).λmax
        end
        bad = [(; R=l[1], x=l[2], args=l[3]) for l in (ml_stokes(32), ml_stokes(8))]
        @test_throws DimensionMismatch MultilevelPreconditioner(residual_stokes2D!, bad; layout=lay)
        @test_throws ArgumentError MultilevelPreconditioner(residual_stokes2D!, bad[1:1]; layout=lay)
        @test_throws ArgumentError MultilevelPreconditioner(residual_stokes2D!, bad; layout=lay, kind=:wcycle)
    end

    @testset "DR iterations: independent of the resolution" begin
        it = Dict((k, n) => ml_dr_solve(residual_poisson1D!, setup_poisson1D, n, k; layout=(:cell_dirichlet,))
                  for k in (:jacobi, :bpx, :vcycle), n in (128, 1024))
        @test it[(:jacobi, 1024)] > 4 * it[(:jacobi, 128)]                  # Jacobi: ∝ n
        @test it[(:bpx, 1024)] < 1.5 * it[(:bpx, 128)] && it[(:bpx, 1024)] < it[(:jacobi, 1024)] / 20
        @test it[(:vcycle, 1024)] < it[(:jacobi, 1024)] / 20
        lay = ((:face, :cell), (:cell, :face))
        it = Dict((k, n) => ml_dr_solve(residual_stokes2D!, ml_stokes, n, k; layout=lay) for k in (:jacobi, :bpx, :vcycle), n in (32, 128))
        @test it[(:jacobi, 128)] > 3 * it[(:jacobi, 32)]
        for k in (:bpx, :vcycle)
            @test it[(k, 128)] < 1.6 * it[(k, 32)] && it[(k, 128)] < it[(:jacobi, 128)] / 5
        end
    end

    @testset ":keep: a direction not coarsened (stack of 1D problems)" begin
        # m independent 1D problems side by side (columns), the column direction kept on every level
        function residual_columns!(R, u, k, b, Δx)
            n = size(u, 1)
            for j in axes(u, 2), i in 1:n
                uw = i == 1 ? -u[1, j] : u[i-1, j]; ue = i == n ? -u[n, j] : u[i+1, j]      # Dirichlet 0 (ghost = -u)
                R[i, j] = (k[i] * (u[i, j] - uw) - k[i+1] * (ue - u[i, j])) / Δx^2 - b[i, j]
            end
            return nothing
        end
        function setup_columns(n; m=3)
            xv = LinRange(-0.5, 0.5, n + 1)
            k  = @. 1 + 100 * ((1 + exp(-200 * (xv + 0.1)))^(-1) - (1 + exp(-200 * (xv - 0.1)))^(-1))
            return zeros(n, m), zeros(n, m), (k, [Float64(j) for i in 1:n, j in 1:m], 1 / n)
        end
        res_vec!(R, x, k, b, Δx) = residual_columns!(reshape(R, :, 1), reshape(x, :, 1), k, reshape(b, :, 1), Δx)
        setup_vec(n) = ((R, x, a) = setup_columns(n; m=1); (vec(R), vec(x), (a[1], vec(a[2]), a[3])))
        keep = ((:cell_dirichlet, :keep),)
        # one column, kept direction of size 1: the V-cycle of the plain 1D problem, iteration for iteration
        for n in (128, 1024)
            @test ml_dr_solve(residual_columns!, n -> setup_columns(n; m=1), n, :vcycle; layout=keep) ==
                  ml_dr_solve(res_vec!, setup_vec, n, :vcycle; layout=(:cell_dirichlet,))
        end
        # three columns: far fewer iterations than Jacobi, and the V-cycle needs as many as for one column
        jac = ml_dr_solve(residual_columns!, setup_columns, 1024, :jacobi; layout=keep)
        for kd in (:bpx, :vcycle)
            @test ml_dr_solve(residual_columns!, setup_columns, 1024, kd; layout=keep) < jac / 20
        end
        @test ml_dr_solve(residual_columns!, setup_columns, 1024, :vcycle; layout=keep) <=
              1.1 * ml_dr_solve(residual_columns!, n -> setup_columns(n; m=1), 1024, :vcycle; layout=keep)
        # λmax of M A: the repeated eigenvalues of the decoupled columns do not inflate the `:safe` bound. (Lanczos
        # stops once the top Ritz pair has converged; run on, the polluted last β gave 3.44 against 2.18.)
        mkM(m) = (lv = [(; R=l[1], x=l[2], args=l[3]) for l in (setup_columns(1024 ÷ 2^i; m) for i in 0:8)];
                  MultilevelPreconditioner(residual_columns!, lv; layout=keep, kind=:vcycle))
        l1, l3 = λmax_multilevel!(mkM(1)), λmax_multilevel!(mkM(3))
        @test l1.θ ≈ l3.θ rtol = 1e-3
        @test l3.λmax < 1.1 * l3.θ && l1.λmax < 1.1 * l1.θ
        @test l3.nsteps < 20
        @test λmax_multilevel!(mkM(3); rtol=0).nsteps > l3.nsteps           # rtol = 0: no convergence stop
        R, x, a = setup_columns(16); R8, x8, a8 = setup_columns(8)
        @test_throws DimensionMismatch MultilevelPreconditioner(residual_columns!,
            [(; R, x, args=a), (; R=R8[:, 1:2], x=x8[:, 1:2], args=a8)]; layout=keep)
    end

    @testset "star-patch smoother: SPD, robust in γ with the flux-preserving transfer" begin
        mk(n, γfact) = (s = setup_stokes2D(n; ηi=1e-3, γfact, comp=false);
                        s[3][1] .= [sin(3i / n) * cos(2j / n) for i in 1:n, j in 1:n]; s[1:3])
        flux = ((:face, :cell_constant), (:cell_constant, :face))
        levels = [(; R=l[1], x=l[2], args=l[3]) for l in (mk(n, 1e2) for n in (32, 16, 8))]
        for kind in (:bpx, :vcycle)
            M = MultilevelPreconditioner(residual_stokes2D!, levels; layout=flux, kind, smoother=:star)
            @test M.smoother === :star && M.work[1].sp isa StarPatches
            x = map(c -> randn(size(c)), levels[1].x); y = map(c -> randn(size(c)), levels[1].x)
            Mx, My = map(similar, x), map(similar, x)
            multilevel_apply!(Mx, M, x); multilevel_apply!(My, M, y)
            @test MLT.fdot(x, My) ≈ MLT.fdot(Mx, y) rtol = 1e-10
            @test MLT.fdot(x, Mx) > 0
        end
        # DR iterations, V-cycle: from γ/η̄ = 1e2 to 1e4, Jacobi smoothing degrades, star smoothing does not
        it = Dict((sm, γ) => ml_dr_solve(residual_stokes2D!, n -> mk(n, γ), 32, :vcycle; layout=flux, nmin=8,
                                          smoother=sm) for sm in (:jacobi, :star), γ in (1e2, 1e4))
        @test it[(:star, 1e4)] < 1.5 * it[(:star, 1e2)]
        @test it[(:jacobi, 1e4)] > 2 * it[(:jacobi, 1e2)]
        @test it[(:star, 1e4)] < it[(:jacobi, 1e4)] / 3
        @test_throws ArgumentError MultilevelPreconditioner(residual_stokes2D!, levels; layout=flux, smoother=:gauss)
    end

    @testset "Chebyshev smoothers (Jacobi, star): SPD V-cycle, robust in γ with star and the flux transfer" begin
        mk(n, γfact) = (s = setup_stokes2D(n; ηi=1e-3, γfact, comp=false);
                        s[3][1] .= [sin(3i / n) * cos(2j / n) for i in 1:n, j in 1:n]; s[1:3])
        flux = ((:face, :cell_constant), (:cell_constant, :face))
        levels = [(; R=l[1], x=l[2], args=l[3]) for l in (mk(n, 1e2) for n in (32, 16, 8))]
        for sm in (:chebyshev, :chebyshev_star)
            M = MultilevelPreconditioner(residual_stokes2D!, levels; layout=flux, kind=:vcycle, smoother=sm)
            x = map(c -> randn(size(c)), levels[1].x); y = map(c -> randn(size(c)), levels[1].x)
            Mx, My = map(similar, x), map(similar, x)
            multilevel_apply!(Mx, M, x); multilevel_apply!(My, M, y)
            @test MLT.fdot(x, My) ≈ MLT.fdot(Mx, y) rtol = 1e-10
            @test MLT.fdot(x, Mx) > 0
        end
        it = Dict((sm, γ) => ml_dr_solve(residual_stokes2D!, n -> mk(n, γ), 32, :vcycle; layout=flux, nmin=8,
                                          smoother=sm) for sm in (:star, :chebyshev_star), γ in (1e2, 1e4))
        @test it[(:chebyshev_star, 1e4)] < 1.5 * it[(:chebyshev_star, 1e2)]
        @test it[(:chebyshev_star, 1e4)] <= 1.1 * it[(:star, 1e4)]
        @test_throws ArgumentError MultilevelPreconditioner(residual_stokes2D!, levels; layout=flux, kind=:bpx,
                                                            smoother=:chebyshev_star)    # V-cycle only
    end

    @testset "3D: flux transfer with star and Chebyshev-star smoothing, robust in γ" begin
        mk3(n, γfact) = (s = setup_stokes3D(n; ηi=1e-3, γfact);
                         s[3][1] .= [sin(3i / n) * cos(2j / n) * cos(k / n) for i in 1:n, j in 1:n, k in 1:n]; s[1:3])
        flux3 = ((:face, :cell_constant, :cell_constant), (:cell_constant, :face, :cell_constant),
                 (:cell_constant, :cell_constant, :face))
        levels = [(; R=l[1], x=l[2], args=l[3]) for l in (mk3(n, 1e2) for n in (8, 4))]
        for sm in (:star, :chebyshev_star)
            M = MultilevelPreconditioner(residual_stokes3D!, levels; layout=flux3, kind=:vcycle, smoother=sm)
            @test M.work[1].sp isa StarPatches{:edge,3}
            x = map(c -> randn(size(c)), levels[1].x); y = map(c -> randn(size(c)), levels[1].x)
            Mx, My = map(similar, x), map(similar, x)
            multilevel_apply!(Mx, M, x); multilevel_apply!(My, M, y)
            @test MLT.fdot(x, My) ≈ MLT.fdot(Mx, y) rtol = 1e-10
            @test MLT.fdot(x, Mx) > 0
        end
        it = Dict((sm, γ) => ml_dr_solve(residual_stokes3D!, n -> mk3(n, γ), 16, :vcycle; layout=flux3, nmin=4,
                                          smoother=sm) for sm in (:jacobi, :star, :chebyshev_star), γ in (1e2, 1e4))
        for sm in (:star, :chebyshev_star)
            @test it[(sm, 1e4)] < 1.5 * it[(sm, 1e2)]
        end
        @test it[(:jacobi, 1e4)] > 2 * it[(:jacobi, 1e2)]
        # 12×12 vertex stars as the smoother (star_center = :vertex): SPD, robust in γ
        Mv = MultilevelPreconditioner(residual_stokes3D!, levels; layout=flux3, kind=:vcycle, smoother=:chebyshev_star,
                                      star_center=:vertex)
        @test Mv.work[1].sp isa StarPatches{:vertex,3} && Mv.work[2].sp isa StarPatches{:vertex,3}
        x = map(c -> randn(size(c)), levels[1].x); y = map(c -> randn(size(c)), levels[1].x)
        Mx, My = map(similar, x), map(similar, x)
        multilevel_apply!(Mx, Mv, x); multilevel_apply!(My, Mv, y)
        @test MLT.fdot(x, My) ≈ MLT.fdot(Mx, y) rtol = 1e-10
        @test MLT.fdot(x, Mx) > 0
        itv = Dict(γ => ml_dr_solve(residual_stokes3D!, n -> mk3(n, γ), 16, :vcycle; layout=flux3, nmin=4,
                                    smoother=:chebyshev_star, star_center=:vertex) for γ in (1e2, 1e4))
        @test itv[1e4] < 1.5 * itv[1e2]
        @test_throws ArgumentError MultilevelPreconditioner(residual_stokes3D!, levels; layout=flux3, kind=:vcycle,
                                                            smoother=:jacobi, star_center=:vertex)   # star smoothers only
    end

    @testset "masks, λ-based damping refused" begin
        # field 1: 5-point Laplacian on nodes with a fixed frame (masked, 17 -> 9 nodes); field 2: 3-point on interior points (15 -> 7)
        mk(n) = begin
            x = (rand(n, n), rand(n - 2)); R = (zeros(n, n), zeros(n - 2))
            m = (Float64.([1 < i < n && 1 < j < n for i in 1:n, j in 1:n]), nothing)
            (R, x, (1 / (n + 1),), m)
        end
        lv = [begin R, x, a, m = mk(n); (; R, x, args=a, mask=m) end for n in (17, 9)]
        M  = MultilevelPreconditioner(residual_two_fields!, lv; layout=((:node, :node), (:face,)), kind=:vcycle)
        R, x, a, m = mk(17); residual_two_fields!(R, x, a...)
        z = map(similar, x); multilevel_apply!(z, M, R)
        @test all(iszero, z[1][m[1] .== 0]) && any(!iszero, z[1][m[1] .== 1])
        xb = copy(x[1]); v = zeros_like(x); p = DRParams(; ardr=true, s=M.s[]); set_λmax!(p, λmax_multilevel!(M).λmax)
        dr_update!(x, v, R, M, p; mask=m)
        @test x[1][m[1] .== 0] == xb[m[1] .== 0]
        @test_throws ArgumentError update_dr_parameters!(DRParams(; nout=1, s=M.s[]), R, zeros_like(R), v, M, 1)
        # BPX with masks that are not nested across levels (a fixed coarse entry under free fine ones): still symmetric
        lv3 = [begin R, x, a, m = mk(n); (; R, x, args=a, mask=m) end for n in (17, 9, 5)]
        lv3[2].mask[1][4, 5] = 0; lv3[2].mask[1][6, 3] = 0
        for kind in (:bpx, :vcycle)
            M3 = MultilevelPreconditioner(residual_two_fields!, lv3; layout=((:node, :node), (:face,)), kind)
            m1 = lv3[1].mask[1]
            u = (randn(17, 17) .* m1, randn(15)); w = (randn(17, 17) .* m1, randn(15))
            Mu, Mw = map(similar, u), map(similar, u)
            multilevel_apply!(Mu, M3, u); multilevel_apply!(Mw, M3, w)
            @test MLT.fdot(u, Mw) ≈ MLT.fdot(Mu, w) rtol = 1e-10
        end
    end

    @testset "Chebyshev smoothing starts afresh (no state carried between applications)" begin
        flux = ((:face, :cell_constant), (:cell_constant, :face))
        levels = [(; R=l[1], x=l[2], args=l[3]) for l in (ml_stokes(n) for n in (16, 8, 4))]
        for sm in (:chebyshev, :chebyshev_star)
            M = MultilevelPreconditioner(residual_stokes2D!, levels; layout=flux, kind=:vcycle, smoother=sm)
            r = map(c -> randn(size(c)), levels[1].R); z1, z2 = map(similar, r), map(similar, r)
            multilevel_apply!(z1, M, r)
            foreach(w -> foreach(d -> fill!(d, NaN), w.d), M.work)          # e.g. left by a diverged earlier cycle
            multilevel_apply!(z2, M, r)
            @test all(c -> all(isfinite, c), z2) && all(map(==, z1, z2))
        end
    end
end

@testset "threaded CPU loops (launch!) = serial loops" begin
    # arrays above CPU_THREAD_MIN: threaded when Julia runs with several threads, serial otherwise (same results)
    n = (40, 36, 24); @test prod(n) >= MLT.CPU_THREAD_MIN
    u, d, z = randn(n...), randn(n...), randn(n...); m = Float64.(rand(n...) .> 0.2)
    u1, d1 = copy(u), copy(d); u2, d2 = copy(u), copy(d)
    MLT.launch!(MLT.dr_update_ml_at!, d1, u1, z, m, 0.3, 0.9, -1.0)
    for I in CartesianIndices(d2); MLT.dr_update_ml_at!(I, d2, u2, z, m, 0.3, 0.9, -1.0); end
    @test u1 == u2 && d1 == d2
    v = view(zeros(n .+ 2), 2:n[1]+1, 2:n[2]+1, 2:n[3]+1)            # a view (unknowns inside ghost-padded arrays)
    MLT.launch!(MLT.restore_at!, v, z); @test v == z
    MLT.launch!(MLT.zero_at!, v); @test all(iszero, v)
    # switched off: serial (no task allocated), same results; the previous setting is returned and restored
    @test cpu_threads!() === true
    @test cpu_threads!(false) === true && cpu_threads!() === false
    u3, d3 = copy(u), copy(d)
    upd(d, u, z, m) = MLT.launch!(MLT.dr_update_ml_at!, d, u, z, m, 0.3, 0.9, -1.0)
    upd(copy(d), copy(u), z, m); @test (@allocated upd(d3, u3, z, m)) == 0
    @test u3 == u2 && d3 == d2
    @test cpu_threads!(true) === false && cpu_threads!() === true
    @info "threaded CPU loops tested with $(Threads.nthreads()) thread(s)"
end
