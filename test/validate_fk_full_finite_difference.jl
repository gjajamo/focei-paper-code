using Test
using DelimitedFiles
ENV["FK_SKIP_MAIN"] = "true"
ENV["FK_DESIGN"] = "targeted_pkpd_51subjects"
ENV["FK_N_SUBJECTS"] = "51"
ENV["FK_EBE_TOL"] = "6e-6"
include(joinpath(@__DIR__, "..", "scripts", "run_friberg_karlsson_multistart.jl"))

outdir = get(ENV, "FK_FD_VALIDATION_DIR", joinpath(@__DIR__, "..", "outputs", "FribergKarlssonFOCEI", "full_fd_validation"))
mkpath(outdir)
theta = true_theta()
subjects = simulate_population(MersenneTwister(20260822), theta; nsubjects=51)
rows = NamedTuple[]
if get(ENV, "FK_FD_SMOKE_ONLY", "false") != "true"
@testset "FD score / exact Hessian / FOCEI curvature" begin
    quadratic = e -> sum(abs2, e) / 2 + sum(e)
    e = collect(range(-0.3, 0.3; length=Q))
    g, H, _ = fk_fd_score_hessian(quadratic, e)
    @test g ≈ e .+ 1 rtol=1e-8
    @test H ≈ Matrix{Float64}(I, Q, Q) atol=1e-7
    for subject_id in (1, 18, 35), perturbation in (false, true)
        x = copy(theta)
        perturbation && (x .+= 0.03 .* sin.(1:P))
        eta = 0.1 .* cos.(1:Q)
        f = e -> h_i(subjects[subject_id], x, e)
        gad, Had = ForwardDiff.gradient(f, eta), ForwardDiff.hessian(f, eta)
        gfd, Hfd, _ = fk_fd_score_hessian(f, eta)
        Gfd = fk_fd_focei_curvature(subjects[subject_id], x, eta)
        Gad = focei_curvature(subjects[subject_id], x, eta)
        ge = norm(gfd - gad) / max(1.0, norm(gad))
        he = norm(Hfd - Had) / max(1.0, norm(Had))
        Ge = norm(Gfd - Gad) / max(1.0, norm(Gad))
        @test ge < 1e-6
        @test he < 1e-5
        @test Ge < 1e-6
        push!(rows, (subject_id=subject_id, perturbed=perturbation, score_relative_error=ge, hessian_relative_error=he, curvature_relative_error=Ge))
        println(last(rows))
    end
end
@testset "FD scoring EBE modes versus independently solved exact-AD Newton modes" begin
    for subject_id in (1, 18, 35)
        subject = subjects[subject_id]
        eta, score = fk_fd_solve_mode(subject, theta; maxiter=50, tol=6e-6)
        f = e -> h_i(subject, theta, e)
        actual_score = norm(ForwardDiff.gradient(f, eta))
        # Independent exact-Hessian solve with identical safeguards, from zero.
        reference = zeros(Q)
        for _ in 1:50
            gad = ForwardDiff.gradient(f, reference)
            norm(gad) < 6e-6 && break
            direction = fk_fd_working_curvature_step(ForwardDiff.hessian(f, reference), gad)
            f0 = Float64(f(reference))
            alpha, accepted = 1.0, false
            for _ in 1:16
                trial = reference .- alpha .* direction
                ftrial = Float64(f(trial))
                if isfinite(ftrial) && ftrial <= f0 - 1e-4 * alpha * dot(gad, direction)
                    reference, accepted = trial, true
                    break
                end
                alpha *= 0.5
            end
            accepted || break
        end
        println("mode subject=$subject_id FD_score=$score AD_score=$actual_score joint_difference=$(abs(f(eta)-f(reference)))")
        @test actual_score < 2e-5
        @test abs(f(eta) - f(reference)) < 1e-6
    end
end
@testset "Full FD population gradient, two step sizes" begin
    test_subjects = subjects[[1, 18, 35]]
    ENV["FK_MAXITER_ETA"] = "50"
    v1, g1, _, _ = fk_fd_full_value_grad(test_subjects, theta; step=1e-4)
    v2, g2, _, _ = fk_fd_full_value_grad(test_subjects, theta; step=5e-5)
    etas, _, _ = fk_fd_solve_all_modes(test_subjects, theta)
    vad, gad = fk_gradient_from_modes("FULL_IMPLICIT_DIRECTIONAL_JVP", test_subjects, theta, etas)
    error_grad = norm(g1 - gad) / max(1.0, norm(gad))
    step_error = norm(g1 - g2) / max(1.0, norm(g1))
    println("outer value_difference=$(abs(v1-vad)) gradient_relative_error=$error_grad step_relative_error=$step_error")
    @test abs(v1 - v2) < 1e-10
    @test abs(v1 - vad) < 1e-5
    @test error_grad < 1e-3
    @test step_error < 1e-3
end
writedlm(joinpath(outdir, "derivative_checks.csv"),
         vcat(reshape(string.(collect(keys(rows[1]))), 1, :), reduce(vcat, [reshape(collect(values(row)), 1, :) for row in rows])), ',')
end
@testset "FD outer optimizer, trace, and endpoint schema" begin
    ENV["FK_MAXITER_ETA"] = "10"
    ENV["FK_OUTER_TRACE_PATH"] = joinpath(outdir, "smoke_outer_trace.csv")
    lo, hi = fk_bounds()
    row = fk_optimize_one("FD", subjects[[1]], theta, lo, hi; maxiter=1)
    @test row.failed isa Bool
    @test !row.failed
    @test isfinite(row.canonical_value)
    @test row.wall_sec > 0
    output = joinpath(outdir, "smoke_endpoint.csv")
    fk_write_rows(output, [merge(row, (start_id=0,))])
    lines = readlines(output)
    @test length(split(lines[1], ',')) == length(split(lines[2], ',')) == 33
    @test length(readlines(ENV["FK_OUTER_TRACE_PATH"])) >= 2
    delete!(ENV, "FK_OUTER_TRACE_PATH")
end
println("FK_FULL_FD_VALIDATION_PASS")
