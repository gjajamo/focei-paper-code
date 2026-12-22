# Buffer reuse only: same fully numerical objective, Richardson score,
# central-difference prediction and population derivatives, and G-based
# scoring/line search. Each threaded subject owns its scratch storage.
const FK_FD_PREALLOC = get(ENV,"FK_FD_PREALLOC","0")=="1"

struct FKFDSubjectBuffers
    x::Vector{Float64}
    rk::NTuple{5,Vector{Float64}}
    pred::Vector{Float64}
    pred0::Vector{Float64}
    predplus::Vector{Float64}
    eta::Vector{Float64}
    trial::Vector{Float64}
    plus::Vector{Float64}
    minus::Vector{Float64}
    g::Vector{Float64}
    gtrial::Vector{Float64}
    J::Matrix{Float64}
    v::Vector{Float64}
    dV::Matrix{Float64}
end

function FKFDSubjectBuffers(n::Int)
    return FKFDSubjectBuffers(zeros(8),ntuple(_->zeros(8),5),zeros(n),zeros(n),zeros(n),
        zeros(Q),zeros(Q),zeros(Q),zeros(Q),zeros(Q),zeros(Q),zeros(n,Q),zeros(n),zeros(n,Q))
end

struct FKFDPopulationBuffers
    subjects::Vector{FKFDSubjectBuffers}
    scores::Vector{Float64}
    vals::Vector{Float64}
    xp::Vector{Float64}
    xm::Vector{Float64}
end
FKFDPopulationBuffers(s) = FKFDPopulationBuffers([FKFDSubjectBuffers(length(i.times)) for i in s],
    zeros(length(s)),zeros(length(s)),zeros(P),zeros(P))

function fk_fd_predict!(pred, b, subj, theta, eta)
    pars=individual_parameters(theta,eta)
    x=fill!(b.x,0.0)
    x[1]=subj.dose
    tnow=0.0
    for index in subj.order
        target=subj.times[index]
        interval=target-tnow
        nstep=max(1,ceil(Int,interval/DT_MAX))
        h=interval/nstep
        for _ in 1:nstep
            rk4_step!(x,h,pars,b.rk...)
        end
        tnow=target
        pred[index]=subj.endpoint[index]==1 ? x[2]/pars.v1 : x[8]+pars.circ0
    end
    return pred
end

function fk_fd_h_buffered(b,subj,theta,eta)
    pred=fk_fd_predict!(b.pred,b,subj,theta,eta)
    sap,spp=exp(theta[17]),exp(theta[18])
    saa,spa=exp(theta[19]),exp(theta[20])
    z=0.0
    for j in eachindex(pred)
        add,prop=subj.endpoint[j]==1 ? (sap,spp) : (saa,spa)
        v=variance(pred[j],add,prop)
        r=subj.y[j]-pred[j]
        z+=0.5*(log(2*pi*v)+r^2/v)
    end
    for j in 1:Q
        omega=exp(theta[9+j])
        z+=log(omega)+0.5*(eta[j]/omega)^2
    end
    return z
end

function fk_fd_score_buffered!(g,b,f,eta;step::Float64=fk_fd_eta_step())
    step>0 || error("FD score step must be positive")
    ep=copyto!(b.plus,eta)
    em=copyto!(b.minus,eta)
    for j in eachindex(eta)
        h=step*max(1.0,abs(eta[j]))
        ep[j]=eta[j]+h; em[j]=eta[j]-h
        coarse=(Float64(f(ep))-Float64(f(em)))/(2h)
        ep[j]=eta[j]+h/2; em[j]=eta[j]-h/2
        fine=(Float64(f(ep))-Float64(f(em)))/h
        g[j]=(4fine-coarse)/3
        ep[j]=eta[j]; em[j]=eta[j]
    end
    return g
end

function fk_fd_curvature_buffered(b,subj,theta,eta;step::Float64=fk_fd_prediction_step())
    step>0 || error("FD prediction step must be positive")
    pred=fk_fd_predict!(b.pred0,b,subj,theta,eta)
    ep=copyto!(b.plus,eta)
    em=copyto!(b.minus,eta)
    J,v,dV=b.J,b.v,b.dV
    for j in 1:Q
        h=step*max(1.0,abs(eta[j]))
        ep[j]=eta[j]+h; em[j]=eta[j]-h
        pp=fk_fd_predict!(b.predplus,b,subj,theta,ep)
        pm=fk_fd_predict!(b.pred,b,subj,theta,em)
        for i in eachindex(pred)
            J[i,j]=(pp[i]-pm[i])/(2h)
        end
        ep[j]=eta[j]; em[j]=eta[j]
    end
    sap,spp=exp(theta[17]),exp(theta[18])
    saa,spa=exp(theta[19]),exp(theta[20])
    for i in eachindex(pred)
        add,prop=subj.endpoint[i]==1 ? (sap,spp) : (saa,spa)
        v[i]=variance(pred[i],add,prop)
        for j in 1:Q
            dV[i,j]=2prop^2*pred[i]*J[i,j]
        end
    end
    # Keep the original matrix arithmetic and factorization calls.
    G=transpose(J)*Diagonal(inv.(v))*J+0.5 .* transpose(dV)*Diagonal(inv.(v .* v))*dV
    for j in 1:Q
        G[j,j]+=exp(-2theta[9+j])
    end
    return G
end

function fk_fd_mode_buffered!(b,subj,theta;maxiter::Int,tol::Float64)
    eta=fill!(b.eta,0.0)    # same cold start, including each perturbed vector
    FK_EBE_GUARD[] && !(fk_rk4_pk_stability_number(theta,eta) < FK_RK4_PK_LIMIT) &&
        error("Initial PK rates outside RK4 stability range for subject $(subj.id)")
    f=e->fk_fd_h_buffered(b,subj,theta,e)
    for _ in 1:maxiter
        f0=Float64(f(eta))
        g=fk_fd_score_buffered!(b.g,b,f,eta)
        G=fk_fd_curvature_buffered(b,subj,theta,eta)
        isfinite(f0) && all(isfinite,g) && all(isfinite,G) || error("Nonfinite FD inner derivatives")
        norm(g)<tol && break
        direction=fk_fd_working_curvature_step(G,g)
        dot(g,direction)>0 || break
        accepted=false
        alpha=1.0
        for _ in 1:16
            trial=(b.trial .= eta .- alpha .* direction)
            if FK_EBE_GUARD[] && !(fk_rk4_pk_stability_number(theta,trial) < FK_RK4_PK_LIMIT)
                alpha *= 0.5
                continue
            end
            ftrial=Float64(f(trial))
            if isfinite(ftrial)
                armijo=ftrial<=f0-1e-4*alpha*dot(g,direction)
                roundoff=64eps(Float64)*max(1.0,abs(f0))
                small_decrease=abs(alpha*dot(g,direction))<=roundoff
                score_improved=!armijo && small_decrease && ftrial<=f0+roundoff &&
                    norm(fk_fd_score_buffered!(b.gtrial,b,f,trial))<norm(g)
                if armijo || score_improved
                    copyto!(eta,trial)
                    accepted=true
                    break
                end
            end
            alpha*=0.5
        end
        accepted || break
    end
    return norm(fk_fd_score_buffered!(b.g,b,f,eta))
end

function fk_fd_buffered_modes!(w,subjects,theta;
        maxiter::Int=parse(Int,get(ENV,"FK_MAXITER_ETA","50")),
        tol::Float64=parse(Float64,get(ENV,"FK_EBE_TOL","6e-6")))
    @threads for i in eachindex(subjects)
        w.scores[i]=fk_fd_mode_buffered!(w.subjects[i],subjects[i],theta;maxiter,tol)
    end
    return maximum(w.scores),count(<(tol),w.scores)
end

function fk_fd_buffered_mode_value!(w,subjects,theta)
    score,n=fk_fd_buffered_modes!(w,subjects,theta)
    @threads for i in eachindex(subjects)
        b=w.subjects[i]
        s=subjects[i]
        w.vals[i]=2*(fk_fd_h_buffered(b,s,theta,b.eta)+
            0.5*logdet_spd(fk_fd_curvature_buffered(b,s,theta,b.eta)))
    end
    return sum(w.vals),score,n
end

function fk_fd_buffered_value_grad(subjects,theta;step::Float64)
    lo,hi=fk_bounds()
    w=FKFDPopulationBuffers(subjects)
    v,score,n=fk_fd_buffered_mode_value!(w,subjects,theta)
    grad=zeros(P)
    xp=copyto!(w.xp,theta)
    xm=copyto!(w.xm,theta)
    for j in 1:P
        h=step*max(1.0,abs(theta[j]))
        xp[j]=min(hi[j],theta[j]+h)
        xm[j]=max(lo[j],theta[j]-h)
        fp=fk_fd_buffered_mode_value!(w,subjects,xp)[1]
        fm=fk_fd_buffered_mode_value!(w,subjects,xm)[1]
        grad[j]=(fp-fm)/(xp[j]-xm[j])
        xp[j]=theta[j]; xm[j]=theta[j]
    end
    return v,grad,score,n
end
