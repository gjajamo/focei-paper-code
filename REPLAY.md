# Reproduce the FOCEI benchmarks

The code here accompanies *Automatic Differentiation for First-Order Conditional Estimation with Interaction in Population PK and PK/PD Models*. The main analyses use 100 simulated Friberg–Karlsson subjects and 32 subjects from the public warfarin teaching data. The warfarin model fixes maximum inhibition at 1 and uses additive-only PD error. Both models use combined PK error.

From the repository root, with Julia 1.10.4:

```sh
julia --project=benchmarks -e 'using Pkg; Pkg.instantiate()'
```

Every run uses eight Julia threads and one BLAS thread. To run Implicit AD on all ten starts:

```sh
julia -t 8 --project=benchmarks benchmarks/friberg_karlsson/fit.jl outputs/fk_implicit FULL_IMPLICIT_DIRECTIONAL_JVP

# Save the public CSV linked below as data/warfarin_dat.csv first.
julia -t 8 --project=benchmarks benchmarks/warfarin/fit.jl outputs/warfarin_implicit FULL_IMPLICIT_DIRECTIONAL_JVP data/warfarin_dat.csv
```

[Download the University of Auckland warfarin CSV](https://holford.fmhs.auckland.ac.nz/research/nlmixr/warfarin/warfarin_dat.csv). No NONMEM installation is needed for these runs.

Use a new output directory per run. To run another method, replace the method argument:

| Method | Friberg–Karlsson | Warfarin |
| --- | --- | --- |
| Implicit AD | `FULL_IMPLICIT_DIRECTIONAL_JVP` | `FULL_IMPLICIT_DIRECTIONAL_JVP` |
| 1-Step AD | `ONE_STEP_NEWTON` | `FULL_UNROLL_1NEWTON` |
| Full AD | `ALMQUIST_FORWARD` | `ALMQUIST_FORWARD` |
| Sensitivity ODE | `ALMQUIST_SENSITIVITY_ODE` | `ALMQUIST_SENSITIVITY_ODE` |
| Finite differences | `FD` | `FD` |

Append `--check` to validate inputs and evaluate the numerical checks without fitting. To fit selected Friberg–Karlsson starts, append their IDs (for example, `0,3`). Full finite-difference fits can take hours. A Friberg–Karlsson run returns a nonzero status if any fit fails the strict numerical checks; it still writes the available results. The CSVs include final estimates, final OFVs from the common evaluator, and elapsed optimization time in seconds. For warfarin, use the `objective_ad_eval` column for the common OFV. Compute differences from the smallest common OFV across the five methods for that dataset.

## Regenerate the simulated data and supplementary figure

The Friberg–Karlsson data, generating values, and ten starts are in [benchmarks/friberg_karlsson/data](benchmarks/friberg_karlsson/data). The fit uses the supplied CSV. To regenerate it in a new location:

```sh
julia --project=benchmarks benchmarks/friberg_karlsson/simulate.jl outputs/friberg_karlsson.csv
```

Supplementary Figure S1 uses a separate 51-subject simulation. To regenerate it and print Table S1's values from the paired archived fits (20 starts at each EBE limit of 4–10):

```sh
python -m pip install matplotlib
python benchmarks/ebe_iterations/plot.py --output Figure_S1.pdf
```

[benchmarks/ebe_iterations](benchmarks/ebe_iterations) contains the paired OFVs, elapsed times, and starting vectors. These OFVs use the same EBE iteration limit as the corresponding fit; they are not rescored with a larger limit.

The optional [NONMEM comparator inputs](benchmarks/nonmem/README.md) include the matched control streams and warfarin data-conversion command. They are not needed for the Julia replay.
