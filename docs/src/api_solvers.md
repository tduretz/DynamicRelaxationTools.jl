# API: Krylov solvers and mixed precision

Outer solvers built on the DRT residuals and preconditioners: Krylov.jl methods through a package extension, and a
mixed-precision defect-correction driver (state and residual in high precision, corrections in low precision).

## Krylov methods (Krylov.jl extension)

Available once `Krylov` is loaded (`import Krylov`).

```@docs
krylov_fields
solve_krylov!
precondition!
residual_sign
```

## Mixed-precision defect correction

```@docs
DefectCorrection
dc_step!
defect_correction!
residual_to_lo!
add_correction!
```
