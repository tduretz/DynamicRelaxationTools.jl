# Mixed-precision defect correction: Float64 state and residual, Float32 corrections (CPU arrays and JLArrays), with
# Krylov (CG) and AR-DR inner solves; beyond the Float32 round-off floor; an approximate low-precision operator.
# Uses setup_poisson2D / residual_poisson2D! (test_gpu_jlarrays.jl) and poisson2D_levels (test_krylov.jl).

"Float64 state of the masked 2D Poisson problem, and the Float32 correction problem (backend AT, coefficient × kfac)."
function dc_problem(AT, n; kfac=1.0)
    R, u, args, m = setup_poisson2D(Array, Float64, n)
    Rl, ul, al, ml = setup_poisson2D(AT, Float32, n)
    al = (al[1] .* Float32(kfac), al[2])
    fill!(ul, 0)
    return (; R, u, args, m, Rl, ul, al, ml)
end
masked_rel(R, m, r0) = norm(R .* m) / r0

@testset "Mixed-precision defect correction" begin
    n = 33
    @testset "Float32 alone stalls; Float32 corrections reach Float64 accuracy" begin
        # Float32 only: CG + V-cycle as tight as it goes, the residual measured in Float64
        R, u, args, m = setup_poisson2D(Array, Float64, n); residual_poisson2D!(R, u, args...); r0 = norm(R .* m)
        R32, u32, a32, m32 = setup_poisson2D(Array, Float32, n)
        solve_krylov!(u32, krylov_fields(:cg, u32), residual_poisson2D!, R32, a32...; P=poisson2D_levels(Array, Float32, n),
                      mask=m32, rtol=1e-12, itmax=500)
        residual_poisson2D!(R, Float64.(u32), args...)
        floor32 = masked_rel(R, m, r0)
        @test floor32 > 1e-8
        # defect correction: Float32 CG + V-cycle corrections to rtol 0.1
        p = dc_problem(Array, n)
        dc = DefectCorrection(p.ul)
        st = defect_correction!(p.u, residual_poisson2D!, p.R, p.args, dc, residual_poisson2D!, p.al...;
                                inner=krylov_fields(:cg, p.ul), P=poisson2D_levels(Array, Float32, n), mask=p.m,
                                mask_lo=p.ml, rtol=0.1, tol=1e-11)
        @test st.rel < 1e-11
        @test st.rel < floor32 / 1000
        @test st.nsteps < 20                                                # ~ one decade per step
        @test eltype(p.u) == Float64
    end
    @testset "AR-DR inner solves" begin
        p = dc_problem(Array, n)
        P = poisson2D_levels(Array, Float32, n)
        dr = DRParams(Float32; ardr=true, s=P.s[]); set_λmax!(dr, λmax_multilevel!(P).λmax)
        st = defect_correction!(p.u, residual_poisson2D!, p.R, p.args, DefectCorrection(p.ul), residual_poisson2D!,
                                p.al...; inner=dr, P, mask=p.m, mask_lo=p.ml, rtol=0.1, tol=1e-11)
        @test st.rel < 1e-11
        s1 = dc_step!(p.u, DefectCorrection(p.ul), (residual_poisson2D!(p.R, p.u, p.args...); p.R), residual_poisson2D!,
                      p.al...; inner=dr, P, mask=p.m, mask_lo=p.ml, rtol=0.1)
        @test s1.niter > 0
    end
    @testset "approximate low-precision operator (coefficient × 1.3): converges, more steps" begin
        steps = map((1.0, 1.3)) do kfac
            p = dc_problem(Array, n; kfac)
            defect_correction!(p.u, residual_poisson2D!, p.R, p.args, DefectCorrection(p.ul), residual_poisson2D!,
                               p.al...; inner=krylov_fields(:cg, p.ul), P=poisson2D_levels(Array, Float32, n), mask=p.m,
                               mask_lo=p.ml, rtol=0.1, tol=1e-10)
        end
        @test steps[2].rel < 1e-10
        @test steps[2].nsteps > steps[1].nsteps
    end
    @testset "between hook; Dirichlet values unchanged" begin
        p = dc_problem(Array, n); u0 = copy(p.u); calls = Ref(0)
        defect_correction!(p.u, residual_poisson2D!, p.R, p.args, DefectCorrection(p.ul), residual_poisson2D!, p.al...;
                           inner=krylov_fields(:cg, p.ul), P=poisson2D_levels(Array, Float32, n), mask=p.m,
                           mask_lo=p.ml, rtol=0.1, tol=1e-8, between=(u, k) -> (calls[] += 1))
        @test calls[] > 0
        @test p.u[p.m .== 0] == u0[p.m .== 0]
    end
    @testset "corrections on device arrays (JLArrays, Float32)" begin
        p = dc_problem(JLArray, n)
        st = defect_correction!(p.u, residual_poisson2D!, p.R, p.args, DefectCorrection(p.ul), residual_poisson2D!,
                                p.al...; inner=krylov_fields(:cg, p.ul), P=poisson2D_levels(JLArray, Float32, n),
                                mask=p.m, mask_lo=p.ml, rtol=0.1, tol=1e-11)
        @test st.rel < 1e-11
    end
end
