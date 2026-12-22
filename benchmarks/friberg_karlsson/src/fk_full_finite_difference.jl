# Fully numerical FK derivatives. This file deliberately has no AD calls.
# Population coordinates are log parameters; random effects are log deviations.
fk_fd_eta_step() = parse(Float64, get(ENV, "FK_FD_ETA_STEP", "1e-3"))
fk_fd_prediction_step() = parse(Float64, get(ENV, "FK_FD_PREDICTION_STEP", "1e-4"))

function fk_fd_score(f, eta; step::Float64=fk_fd_eta_step())
    step > 0 || error("FD score step must be positive")
    g = zeros(length(eta))
    for j in eachindex(eta)
        h = step * max(1.0, abs(eta[j]))
        ep, em = copy(eta), copy(eta)
        ep[j] += h; em[j] -= h
        coarse = (Float64(f(ep)) - Float64(f(em))) / (2h)
        ep[j] = eta[j] + h / 2; em[j] = eta[j] - h / 2
        fine = (Float64(f(ep)) - Float64(f(em))) / h
        g[j] = (4fine - coarse) / 3
    end
    return g
end

function fk_fd_score_hessian(f, eta; step::Float64=fk_fd_eta_step())
    step > 0 || error("FD Hessian step must be positive")
    q = length(eta)
    f0 = Float64(f(eta))
    function stencil(scale)
        steps = scale .* step .* max.(1.0, abs.(eta))
        g, H = zeros(q), zeros(q, q)
        for j in 1:q
            ep, em = copy(eta), copy(eta)
            ep[j] += steps[j]; em[j] -= steps[j]
            fp, fm = Float64(f(ep)), Float64(f(em))
            g[j] = (fp - fm) / (2steps[j])
            H[j, j] = (fp - 2 * f0 + fm) / steps[j]^2
        end
        for j in 1:q, k in (j + 1):q
            epp, epm, emp, emm = copy(eta), copy(eta), copy(eta), copy(eta)
            epp[j] += steps[j]; epp[k] += steps[k]
            epm[j] += steps[j]; epm[k] -= steps[k]
            emp[j] -= steps[j]; emp[k] += steps[k]
            emm[j] -= steps[j]; emm[k] -= steps[k]
            value = (Float64(f(epp)) - Float64(f(epm)) - Float64(f(emp)) + Float64(f(emm))) / (4steps[j]*steps[k])
            H[j, k] = H[k, j] = value
        end
        return g, H
    end
    gc, Hc = stencil(1.0)
    gf, Hf = stencil(0.5)
    return (4gf .- gc) ./ 3, (4Hf .- Hc) ./ 3, f0
end

function fk_fd_working_curvature_step(G, g)
    # The FD FOCEI working curvature is positive definite after inclusion of
    # the Omega^{-1} prior term. The small safeguard below protects against
    # finite-difference roundoff without changing the intended scoring update.
    A = Symmetric((G + transpose(G)) / 2)
    eigenvalues = eigvals(A)
    target = max(1e-8, 1e-3 * maximum(abs.(eigenvalues)))
    shift = max(0.0, target - minimum(eigenvalues))
    step = cholesky(Symmetric(Matrix(A) + shift * I)) \ g
    all(isfinite, step) || error("Nonfinite FD scoring direction")
    size_step = norm(step)
    size_step > 3.0 && (step .*= 3.0 / size_step)
    return step
end

function fk_fd_solve_mode(subj, theta; maxiter::Int=50, tol::Float64=6e-6)
    eta = zeros(Q)
    f = e -> h_i(subj, theta, e)
    for _ in 1:maxiter
        # Match the practical FOCEI EBE workflow used by the AD methods:
        # solve the exact conditional score equation with a line-searched
        # FOCEI expected/working-curvature (G) step. All ingredients here
        # remain numerical finite differences; the exact FD Hessian above is
        # retained for validation and optional investigations.
        f0 = Float64(f(eta))
        g = fk_fd_score(f, eta)
        G = fk_fd_focei_curvature(subj, theta, eta)
        isfinite(f0) && all(isfinite, g) && all(isfinite, G) || error("Nonfinite FD inner derivatives")
        norm(g) < tol && break
        direction = fk_fd_working_curvature_step(G, g)
        dot(g, direction) > 0 || break
        accepted = false
        alpha = 1.0
        for _ in 1:16
            trial = eta .- alpha .* direction
            if FK_EBE_GUARD[] && !(fk_rk4_pk_stability_number(theta,trial) < FK_RK4_PK_LIMIT)
                alpha *= 0.5
                continue
            end
            ftrial = Float64(f(trial))
            if isfinite(ftrial)
                armijo = ftrial <= f0 - 1e-4 * alpha * dot(g, direction)
                # Near a root the predicted decrease is below value roundoff;
                # require an independently computed FD score improvement.
                roundoff = 64eps(Float64) * max(1.0, abs(f0))
                small_decrease = abs(alpha * dot(g, direction)) <= roundoff
                score_improved = !armijo && small_decrease && ftrial <= f0 + roundoff &&
                                 norm(fk_fd_score(f, trial)) < norm(g)
                if armijo || score_improved
                    eta = trial
                    accepted = true
                    break
                end
            end
            alpha *= 0.5
        end
        accepted || break
    end
    return eta, norm(fk_fd_score(f, eta))
end

function fk_fd_solve_all_modes(subjects, theta;
        maxiter::Int=parse(Int, get(ENV, "FK_MAXITER_ETA", "50")),
        tol::Float64=parse(Float64, get(ENV, "FK_EBE_TOL", "6e-6")))
    if FK_FD_PREALLOC
        w = FKFDPopulationBuffers(subjects)
        score,n = fk_fd_buffered_modes!(w, subjects, theta; maxiter, tol)
        return [copy(b.eta) for b in w.subjects], score, n
    end
    etas = Vector{Vector{Float64}}(undef, length(subjects))
    scores = zeros(length(subjects))
    @threads for i in eachindex(subjects)
        etas[i], scores[i] = fk_fd_solve_mode(subjects[i], theta; maxiter=maxiter, tol=tol)
    end
    return etas, maximum(scores), count(<(tol), scores)
end

function fk_fd_focei_curvature(subj, theta, eta; step::Float64=fk_fd_prediction_step())
    step > 0 || error("FD prediction step must be positive")
    pred = predict_subject(subj, theta, eta)
    J = zeros(length(pred), Q)
    for j in 1:Q
        h = step * max(1.0, abs(eta[j]))
        ep, em = copy(eta), copy(eta)
        ep[j] += h; em[j] -= h
        J[:, j] = (predict_subject(subj, theta, ep) .- predict_subject(subj, theta, em)) ./ (2h)
    end
    v, dV = zeros(length(pred)), zeros(length(pred), Q)
    for i in eachindex(pred)
        add, prop = subj.endpoint[i] == 1 ? (exp(theta[17]), exp(theta[18])) : (exp(theta[19]), exp(theta[20]))
        v[i] = variance(pred[i], add, prop)
        dV[i, :] = 2prop^2 * pred[i] .* J[i, :]
    end
    G = transpose(J) * Diagonal(inv.(v)) * J + 0.5 .* transpose(dV) * Diagonal(inv.(v .* v)) * dV
    for j in 1:Q
        G[j, j] += exp(-2theta[9 + j])
    end
    return G
end

function fk_fd_full_mode_value(subjects, theta)
    if FK_FD_PREALLOC
        w = FKFDPopulationBuffers(subjects)
        value,score,n = fk_fd_buffered_mode_value!(w, subjects, theta)
        return value,score,n,[copy(b.eta) for b in w.subjects]
    end
    etas, max_score, nconv = fk_fd_solve_all_modes(subjects, theta)
    values = zeros(length(subjects))
    @threads for i in eachindex(subjects)
        values[i] = 2 * (h_i(subjects[i], theta, etas[i]) + 0.5 * logdet_spd(fk_fd_focei_curvature(subjects[i], theta, etas[i])))
    end
    return sum(values), max_score, nconv, etas
end

function fk_fd_full_value_grad(subjects, theta;
        step::Float64=parse(Float64, get(ENV, "FK_FD_POPULATION_STEP", "1e-4")))
    step > 0 || error("FD population step must be positive")
    FK_FD_PREALLOC && return fk_fd_buffered_value_grad(subjects,theta; step)
    lo, hi = fk_bounds()
    value, max_score, nconv, _ = fk_fd_full_mode_value(subjects, theta)
    grad = zeros(P)
    for j in 1:P
        h = step * max(1.0, abs(theta[j]))
        xp, xm = copy(theta), copy(theta)
        xp[j] = min(hi[j], theta[j] + h)
        xm[j] = max(lo[j], theta[j] - h)
        fp = fk_fd_full_mode_value(subjects, xp)[1]
        fm = fk_fd_full_mode_value(subjects, xm)[1]
        grad[j] = (fp - fm) / (xp[j] - xm[j])
    end
    return value, grad, max_score, nconv
end

include(joinpath(@__DIR__,"fk_fd_preallocated.jl"))
