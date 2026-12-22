using LinearAlgebra

length(ARGS) in (3,4) || error("Usage: fit.jl OUTPUT_DIR METHOD WARFARIN_CSV [--check]")
const OUT, METHOD, INPUT_DATA = ARGS[1:3]
const CHECK = length(ARGS)==4
CHECK && ARGS[4]!="--check" && error("Expected --check")
const START_BANK = joinpath(@__DIR__, "warfarin_starts.csv")
@assert METHOD in ("FULL_IMPLICIT_DIRECTIONAL_JVP", "FULL_UNROLL_1NEWTON", "ALMQUIST_FORWARD", "ALMQUIST_SENSITIVITY_ODE", "FD")
isfile(INPUT_DATA) || error("Warfarin dataset not found: $INPUT_DATA")
BLAS.set_num_threads(1)
@assert Threads.nthreads() == 8 && BLAS.get_num_threads() == 1
for k in collect(keys(ENV))
    if startswith(k, "WARFARIN_JULIA_") || startswith(k, "WARFARIN_BENCHMARK_") ||
       startswith(k, "FOCEI_AD_")
        delete!(ENV, k)
    end
end
ENV["FOCEI_AD_PREALLOC"] = "1"
ENV["FOCEI_AD_TRACE"] = "0"
ENV["WARFARIN_JULIA_DATA"] = INPUT_DATA
ENV["WARFARIN_JULIA_STARTS_CSV"] = START_BANK
ENV["WARFARIN_JULIA_OUTDIR"] = OUT
ENV["WARFARIN_JULIA_N_SUBJ"] = "32"
ENV["WARFARIN_JULIA_N_STARTS"] = "10"
ENV["WARFARIN_JULIA_MAXITER_OUTER"] = "150"
ENV["WARFARIN_JULIA_MAXITER_ETA"] = "30"
ENV["WARFARIN_JULIA_DT"] = "0.25"
ENV["WARFARIN_JULIA_LOGDET_MODE"] = "raw"
ENV["WARFARIN_JULIA_RESIDUAL_MODEL"] = "combined"
ENV["WARFARIN_JULIA_REPRESENTATIONS"] = "ode"
ENV["WARFARIN_JULIA_METHODS"] = METHOD
ENV["WARFARIN_JULIA_FD_PREALLOC"] = "1"

include("src/warfarin_multistart_methods.jl")
include("src/warfarin_profile_comparators.jl")
include("src/almquist_warfarin_sensitivity_ode.jl")

function check_pilot()
    lo, hi = theta_bounds()
    @assert ETA_DIM == 5 && length(lo) == length(hi) == length(PARAM_NAMES) == 14
    @assert all(!occursin("EMAX", s) for s in PARAM_NAMES)
    @assert PARAM_NAMES[10:14] == ["logOM_KA", "logOM_CL", "logOM_V", "logOM_C50", "logOM_KE0"]
    @assert "logSIGMA_PROP_PD" ∉ PARAM_NAMES
    source = readlines(ENV["WARFARIN_JULIA_STARTS_CSV"])
    cols = split(first(source), ',')
    ix = [only(findall(==(k), cols)) for k in PARAM_NAMES]
    starts = read_start_bank_csv(ENV["WARFARIN_JULIA_STARTS_CSV"], lo, hi; n_starts=10)
    for (i, line) in enumerate(source[2:end])
        raw = split(line, ',')
        @assert parse(Int, raw[2]) == i - 1 && starts[i, :] == parse.(Float64, raw[ix])
    end
    @assert size(starts) == (10, 14)
    subjects = parse_warfarin_csv(ENV["WARFARIN_JULIA_DATA"])[1:32]
    @assert sum(length(s.pk_obs) for s in subjects) == 251
    @assert sum(length(s.pd_obs) for s in subjects) == 232
    s = first(sub for sub in subjects if !isempty(sub.pk_obs) && !isempty(sub.pd_obs))
    x = starts[1, :]
    e = [0.03, -0.05, 0.07, -0.15, 0.04]
    ka, cl, v, e0, c50, ke0 = exp.(x[1:6] .+ [e[1:3]; 0.0; e[4:5]])
    pk = [pk_conc_oral_1c(t, s.dose_mg, ka, cl, v) for t in s.pk_times]
    ce = ce_ode(s.pd_times, s.dose_mg, ka, cl, v, ke0; dt_max=.25)
    expected_pd = e0 .* (c50 + 1e-12) ./ (c50 .+ ce .+ 1e-12)
    @assert isapprox(predict_pd(s, x, e, :ode), expected_pd; atol=1e-10, rtol=1e-12)
    @assert predict_pk(s, x, e) == pk
    ap, ad, pp = exp.(x[7:9])
    vp, vd = ap^2 .+ (pp .* pk).^2, fill(ad^2, length(expected_pd))
    om = exp.(x[10:14]) .+ 1e-12
    expected_h = .5 * (sum(log.(vp) .+ (s.pk_obs .- pk).^2 ./ vp) +
        sum(log.(vd) .+ (s.pd_obs .- expected_pd).^2 ./ vd) +
        sum(abs2, e ./ om)) + sum(log, om)
    @assert isapprox(h_i(s, x, e, :ode), expected_h; atol=1e-10, rtol=1e-12)
    @assert isapprox(fd_conditional(WarfFDBuffers(s), s, x, e, :ode, .25), expected_h;
                    atol=1e-10, rtol=1e-12)
    @assert size(focei_curvature(s, x, e, :ode)) == (5, 5)
    etas, _, _ = solve_all_etas([s], x, :ode; dt=.25, maxiter=30)
    ehat = only(etas)
    val, directional = full_implicit_directional_jvp_subject_value_grad(s, x, ehat, :ode)
    refval, full = almquist_forward_subject_value_grad(s, x, ehat, :ode)
    @assert isfinite(val) && val == refval && all(isfinite, directional)
    @assert isapprox(directional, full; atol=1e-8, rtol=1e-9)
    # Evaluate the hand-coded sensitivity equations at the same EBE.
    z=vcat(x,ehat)
    h,g,H,G,_,_=warf_components(s,x,ehat)
    joint(u)=h_i(s,u[1:14],u[15:19],:ode)
    @assert isapprox(h,joint(z);atol=1e-9,rtol=1e-9)
    @assert isapprox(g,ForwardDiff.gradient(joint,z);atol=1e-8,rtol=1e-8)
    @assert isapprox(H[15:19,:],ForwardDiff.hessian(joint,z)[15:19,:];atol=1e-7,rtol=1e-8)
    @assert isapprox(G,focei_curvature(s,x,ehat,:ode);atol=1e-8,rtol=1e-8)
    odeval, odegrad = almquist_sensitivity_ode_subject_value_grad(s,x,ehat,:ode)
    @assert isapprox(odeval,val;atol=1e-8,rtol=1e-9)
    @assert isapprox(odegrad,directional;atol=1e-7,rtol=1e-8)
    if METHOD == "FD"
        w=WarfFDBuffers(s)
        @assert fd_score_eta(s,x,ehat,:ode;w) ≈ fd_score_eta(s,x,ehat,:ode;w=nothing)
        @assert focei_curvature_fd(s,x,ehat,:ode;w) ≈ focei_curvature_fd(s,x,ehat,:ode;w=nothing)
        @assert fd_exact_hessian_eta(s,x,ehat,:ode;w) ≈ fd_exact_hessian_eta(s,x,ehat,:ode;w=nothing)
    end
    println("Validated exact Emax=1, no E0 ETA, five random effects, 14 population coordinates, ",
            "additive-only PD, conditional objective, AD and sensitivity ODE, and ten projected starts.")
    flush(stdout)
end

check_pilot()
CHECK && exit()
ispath(OUT) && error("Output path already exists: $OUT")
mkpath(OUT)
main()
