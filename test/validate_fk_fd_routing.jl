#!/usr/bin/env julia
# Fast dispatch/output regression tests; no population ODE experiment is run.
using Test
ENV["FK_SKIP_MAIN"] = "true"
include(joinpath(@__DIR__, "..", "scripts", "run_friberg_karlsson_multistart.jl"))

@testset "Pure-FD numerical stencil" begin
    eta = collect(range(-0.3, 0.3; length=Q))
    f = e -> sum(abs2, e) / 2 + sum(e)
    g, H, _ = fk_fd_score_hessian(f, eta)
    @test g ≈ eta .+ 1 rtol=1e-8
    @test H ≈ Matrix{Float64}(I, Q, Q) atol=1e-7
end

# Specialize on integer placeholders so the production FKSubject methods are
# untouched. Any attempt to enter the old AD-profiled value path is an error.
fk_mode_value(subjects::Vector{Int}, theta) = error("FD entered the AD EBE path")
const FD_ROUTING_TARGET = true_theta()
const FD_ROUTING_CALLS = Ref(0)
function fk_fd_full_value_grad(subjects::Vector{Int}, theta::Vector{Float64}; step::Float64=1e-4)
    FD_ROUTING_CALLS[] += 1
    d = theta .- FD_ROUTING_TARGET
    return sum(abs2, d) / 2, d, 0.0, length(subjects)
end
function fk_fd_full_mode_value(subjects::Vector{Int}, theta::Vector{Float64})
    d = theta .- FD_ROUTING_TARGET
    return sum(abs2, d) / 2, 0.0, length(subjects), [zeros(Q) for _ in subjects]
end

@testset "FD dispatch, compatibility alias, trace and CSV schema" begin
    theta = FD_ROUTING_TARGET .+ 0.01
    @test fk_value_grad("FD", [1], theta) == fk_value_grad("FD_FULL", [1], theta)
    @test FD_ROUTING_CALLS[] == 2
    outdir = mktempdir()
    ENV["FK_OUTER_TRACE_PATH"] = joinpath(outdir, "trace.csv")
    lo, hi = fk_bounds()
    row = fk_optimize_one("FD", [1], theta, lo, hi; maxiter=2)
    @test row.failed === false
    @test row.canonical_value < 1e-12
    @test row.wall_sec > 0
    @test length(readlines(ENV["FK_OUTER_TRACE_PATH"])) >= 2
    output = joinpath(outdir, "endpoint.csv")
    fk_write_rows(output, [merge(row, (start_id=0,))])
    lines = readlines(output)
    @test length(split(lines[1], ',')) == length(split(lines[2], ',')) == 33
    @test split(lines[2], ',')[13] == "false"
    delete!(ENV, "FK_OUTER_TRACE_PATH")
end
println("FK_FD_ROUTING_VALIDATION_PASS")
