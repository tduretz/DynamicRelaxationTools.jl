# Test environment: test/Project.toml. Run: julia --project -e 'using Pkg; Pkg.test()'
using DynamicRelaxationTools, Test, LinearAlgebra, OffsetArrays
include("fd_prototypes.jl")          # residuals of the DR prototypes (GMD 2026), dense reference Jacobian

@testset "DynamicRelaxationTools" begin
    include("test_stencils.jl")      # 3-point and 5-point Laplacians, analytical eigenvalues
    include("test_fem_patch.jl")     # 2 × 2 Q1 and Q2 patches, assembled reference
    include("test_allocations.jl")   # in-place functions: no allocation, type-stable
    include("test_fsai.jl")          # FSAI preconditioner: closed form, λmax of G A Gᵀ, DR solves, masks
    include("test_multilevel.jl")    # multilevel preconditioners (BPX, V-cycle): transfers, SPD, scaling, masks
    include("test_prototypes.jl")    # DR prototypes, GMD 2026 (1D Poisson, 2D Stokes)
    include("test_gpu_jlarrays.jl")  # GPU code paths (JLArrays), Float32 and Float64
    include("test_patches.jl")       # vertex patches: dense block solves, λmax of M⁻¹A, DR solves, weak inclusion
    include("test_patches3d.jl")     # edge patches (3D): dense block solves, λmax of M⁻¹A, DR solves, weak inclusion
    include("test_patches_vertex3d.jl")  # vertex stars (3D, 12×12): same checks, fewer iterations than edges
    include("test_relaxation.jl")    # DR iteration parameters: λ-based damping, AR-DR (CPU, JLArrays)
    include("test_powell_hestenes.jl")  # Powell-Hestenes: inexact inner solves, penalty parameter
    include("test_nonlinear.jl")     # relaxation of nonlinear quantities
    include("test_extrapolation.jl")    # initial guesses across time steps (Lagrange extrapolation, SHARP test)
    include("test_stopping.jl")      # stopping criteria: relative, absolute (RMS, scaled), error estimate
    include("test_scales.jl")        # fields in different units: h per field, scaled Gershgorin, round-off measure
    include("test_krylov.jl")        # Krylov.jl methods on DRT residuals and preconditioners (extension; after the JLArrays tests)
    include("test_ph_deflation.jl")      # deflation of soft pressure modes in PH loops (after the JLArrays tests)
    include("test_defect_correction.jl")   # mixed-precision defect correction (Float64 state, Float32 inner solves)
end
