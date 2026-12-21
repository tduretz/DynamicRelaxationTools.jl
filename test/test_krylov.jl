# Krylov methods of Krylov.jl on DRT residuals (package extension): masks and Dirichlet values, the DRT preconditioners,
# tuple fields (2D Stokes), against AR-DR, and on device arrays (JLArrays, Float32).
# Uses setup_poisson2D / residual_poisson2D! of test_gpu_jlarrays.jl (included before).
using Krylov

"Levels n, (n+1)/2, ... of the masked 2D Poisson problem, and its multilevel preconditioner."
function poisson2D_levels(AT, T, n; kind=:vcycle, nmin=5)
    lv = []; q = n
    while q >= nmin
        R, u, a, m = setup_poisson2D(AT, T, q); push!(lv, (; R, x=u, args=a, mask=m)); q = (q + 1) ÷ 2
    end
    return MultilevelPreconditioner(residual_poisson2D!, lv; layout=((:node, :node),), kind)
end

@testset "Krylov methods (Krylov.jl extension)" begin
    n = 33
    @testset "2D Poisson, masked: $method, $pc" for method in (:cg, :cr, :minres, :fgmres, :gmres),
                                                    pc in (:none, :jacobi, :vcycle)
        R, u, args, m = setup_poisson2D(Array, Float64, n)
        u0 = copy(u)
        P = pc === :none ? nothing :
            pc === :jacobi ? diagonal_preconditioner(residual_poisson2D!, R, u, args...; mask=m) :
                             poisson2D_levels(Array, Float64, n)
        residual_poisson2D!(R, u, args...); r0 = norm(R .* m)
        ks = krylov_fields(method, u)
        # (preconditioned CR of Krylov.jl breaks down near rtol = 1e-8 here: round-off in its curvature recurrence)
        rt = method === :cr ? 1e-6 : 1e-10
        st = solve_krylov!(u, ks, residual_poisson2D!, R, args...; P, s=1, mask=m, rtol=rt, itmax=2000)
        @test st.solved
        residual_poisson2D!(R, u, args...)
        @test norm(R .* m) < 1e3 * rt * r0                                 # the true residual
        @test u[m .== 0] == u0[m .== 0]                                    # Dirichlet values untouched
    end
    @testset "preconditioners reduce the CG iterations; residual_sign" begin
        it = Dict(map((:none, :jacobi, :bpx, :vcycle)) do pc
            R, u, args, m = setup_poisson2D(Array, Float64, 65)
            P = pc === :none ? nothing :
                pc === :jacobi ? diagonal_preconditioner(residual_poisson2D!, R, u, args...; mask=m) :
                                 poisson2D_levels(Array, Float64, 65; kind=pc)
            pc in (:jacobi, :vcycle) && @test residual_sign(P) == 1
            st = solve_krylov!(u, krylov_fields(:cg, u), residual_poisson2D!, R, args...; P, s=1, mask=m, rtol=1e-8)
            pc => st.niter
        end)
        @test it[:vcycle] < it[:bpx] < it[:none]
        @test it[:jacobi] < it[:none]
        @test it[:vcycle] < 20
        @test_throws ArgumentError residual_sign(:foo)
        @test_throws ArgumentError krylov_fields(:bicgstab, zeros(3))
    end
    @testset "2D Stokes (tuple fields): CG + V-cycle, fewer iterations than AR-DR + V-cycle" begin
        lay = ((:face, :cell), (:cell, :face))
        lv = []; for q in (64, 32, 16, 8); (Rl, xl, al) = ml_stokes(q); push!(lv, (; R=Rl, x=xl, args=al)); end
        P = MultilevelPreconditioner(residual_stokes2D!, lv; layout=lay, kind=:vcycle)
        R, x, args = ml_stokes(64)
        residual_stokes2D!(R, x, args...); r0 = norm(MLT.fdot(R, R))
        st = solve_krylov!(x, krylov_fields(:cg, x), residual_stokes2D!, R, args...; P, rtol=1e-8)
        residual_stokes2D!(R, x, args...)
        @test sqrt(MLT.fdot(R, R)) < 1e-6 * sqrt(r0)
        @test st.niter < ml_dr_solve(residual_stokes2D!, ml_stokes, 64, :vcycle; layout=lay, tol=1e-8)
    end
    @testset "device arrays (JLArrays), $T" for T in (Float32, Float64)
        out = map((Array, JLArray)) do AT
            R, u, args, m = setup_poisson2D(AT, T, n)
            P = poisson2D_levels(AT, T, n)
            st = solve_krylov!(u, krylov_fields(:cg, u), residual_poisson2D!, R, args...; P, mask=m, rtol=1e-5)
            residual_poisson2D!(R, u, args...)
            (; u=Array(u), r=norm(Array(R) .* Array(m)), st.niter)
        end
        @test out[2].niter == out[1].niter
        @test out[2].u ≈ out[1].u rtol = (T == Float32 ? 1e-4 : 1e-10)
    end
end
