const WARF_FD_PREALLOC = Ref(get(ENV,"WARFARIN_JULIA_FD_PREALLOC","0") == "1")

struct WarfFDBuffers
    pk::Vector{Float64}
    pd::Vector{Float64}
    pkplus::Vector{Float64}
    pdplus::Vector{Float64}
    vpk::Vector{Float64}
    vpd::Vector{Float64}
    logs::Vector{Float64}
    plus::Vector{Float64}
    minus::Vector{Float64}
    trial::Vector{Float64}
    score::Vector{Float64}
    trialscore::Vector{Float64}
    coarse::Vector{Float64}
    hp::Vector{Float64}
    hm::Vector{Float64}
    Jpk::Matrix{Float64}
    Jpd::Matrix{Float64}
    VJpk::Matrix{Float64}
    VJpd::Matrix{Float64}
    H::Matrix{Float64}
end
function WarfFDBuffers(s::SubjectData)
    a,b=length(s.pk_obs),length(s.pd_obs)
    q=ETA_DIM
    WarfFDBuffers(zeros(a),zeros(b),zeros(a),zeros(b),zeros(a),zeros(b),
        ntuple(_->zeros(q),9)...,zeros(a,q),zeros(b,q),zeros(a,q),zeros(b,q),zeros(q,q))
end
fd_workspace(subj)=WARF_FD_PREALLOC[] ? WarfFDBuffers(subj) : nothing
fd_trial(w,eta,step,alpha)=w===nothing ? eta .- alpha .* step : (w.trial .= eta .- alpha .* step)
fd_keep_trial(w,eta,trial)=w===nothing ? trial : copyto!(eta,trial)

function warf_fd_predict!(pk,pd,s,x,e,rep,dt)
    ka,cl,v=exp(x[1]+e[1]),exp(x[2]+e[2]),exp(x[3]+e[3])
    dose=Float64(s.dose_mg)
    for i in eachindex(pk)
        pk[i]=pk_conc_oral_1c(s.pk_times[i],dose,ka,cl,v)
    end
    e0,c50,ke0=exp(x[4]),exp(x[5]+e[4]),exp(x[6]+e[5])
    if rep==:ode
        ce=0.0
        current_t=0.0
        rhs(tt,cc)=ke0*(pk_conc_oral_1c(tt,dose,ka,cl,v)-cc)
        for (i,target) in enumerate(s.pd_times)
            interval=max(target-current_t,0.0)
            if interval>0
                n=max(1,ceil(Int,interval/dt))
                h=interval/n
                for _ in 1:n
                    half_h=h/2
                    k1=rhs(current_t,ce)
                    k2=rhs(current_t+half_h,ce+half_h*k1)
                    k3=rhs(current_t+half_h,ce+half_h*k2)
                    k4=rhs(current_t+h,ce+h*k3)
                    ce=ce+(h/6)*(k1+2*k2+2*k3+k4)
                    current_t+=h
                end
            end
            pd[i]=e0*(one(ce)-ce/(c50+ce+1.0e-12))
        end
    elseif rep==:closed_form
        for i in eachindex(pd)
            c=ce_closed_form(s.pd_times[i],dose,ka,cl,v,ke0)
            pd[i]=e0*(one(c)-c/(c50+c+1.0e-12))
        end
    else
        error("unknown representation: $rep")
    end
    return nothing
end

fd_conditional(::Nothing,s,x,e,rep,dt)=h_i(s,x,e,rep;dt)
function fd_conditional(w::WarfFDBuffers,s,x,e,rep,dt)
    warf_fd_predict!(w.pk,w.pd,s,x,e,rep,dt)
    total=0.0
    combined=warfarin_combined_error()
    ap,ad=exp(x[7]),exp(x[8])
    pp,pr=combined ? (exp(x[9]),0.) : (0.,0.)
    for (y,pred) in zip(s.pk_obs,w.pk)
        v=warfarin_variance(pred,ap,pp)
        total+=0.5*log(v)+0.5*(y-pred)^2/v
    end
    for (y,pred) in zip(s.pd_obs,w.pd)
        v=warfarin_variance(pred,ad,pr)
        total+=0.5*log(v)+0.5*(y-pred)^2/v
    end
    start=combined ? 10 : 9
    for j in eachindex(e)
        w.logs[j]=log(exp(x[start+j-1])+1.0e-12)
    end
    total+=sum(w.logs)
    for j in eachindex(e)
        total+=0.5*(e[j]/(exp(x[start+j-1])+1.0e-12))^2
    end
    return total
end

function fd_buffered_central!(g,w,s,x,e,rep,dt,h)
    ep,em=copyto!(w.plus,e),copyto!(w.minus,e)
    for j in eachindex(e)
        hj=fd_rel_step(h,e[j])
        ep[j]+=hj; em[j]-=hj
        g[j]=(fd_conditional(w,s,x,ep,rep,dt)-fd_conditional(w,s,x,em,rep,dt))/(2.0*hj)
        ep[j]=em[j]=e[j]
    end
    return g
end
function fd_buffered_score!(g,w,s,x,e,rep,dt,h)
    fd_buffered_central!(w.coarse,w,s,x,e,rep,dt,h)
    fd_buffered_central!(g,w,s,x,e,rep,dt,0.5*h)
    g .= (4.0 .* g .- w.coarse) ./ 3.0
    return g
end
function fd_buffered_curvature(w,s,x,e,rep,dt,h)
    q=length(e)
    combined=warfarin_combined_error()
    ap,ad=exp(x[7]),exp(x[8])
    pp,pr=combined ? (exp(x[9]),0.) : (0.,0.)
    ep,em=copyto!(w.plus,e),copyto!(w.minus,e)
    for j in 1:q
        hj=fd_rel_step(h,e[j])
        ep[j]+=hj; em[j]-=hj
        warf_fd_predict!(w.pkplus,w.pdplus,s,x,ep,rep,dt)
        warf_fd_predict!(w.pk,w.pd,s,x,em,rep,dt)
        for (jp,vj,p,m,a,b) in ((w.Jpk,w.VJpk,w.pkplus,w.pk,ap,pp),(w.Jpd,w.VJpd,w.pdplus,w.pd,ad,pr))
            for i in eachindex(p)
                jp[i,j]=(p[i]-m[i])/(2.0*hj)
                vj[i,j]=(warfarin_variance(p[i],a,b)-warfarin_variance(m[i],a,b))/(2.0*hj)
            end
        end
        ep[j]=em[j]=e[j]
    end
    warf_fd_predict!(w.pk,w.pd,s,x,e,rep,dt)
    w.vpk .= warfarin_variance.(w.pk,ap,pp)
    w.vpd .= warfarin_variance.(w.pd,ad,pr)
    Jpk,Jpd,VJpk,VJpd,vpk,vpd=w.Jpk,w.Jpd,w.VJpk,w.VJpd,w.vpk,w.vpd
    G=transpose(Jpk)*Diagonal(inv.(vpk))*Jpk+transpose(Jpd)*Diagonal(inv.(vpd))*Jpd+
      0.5 .* transpose(VJpk)*Diagonal(inv.(vpk .* vpk))*VJpk+
      0.5 .* transpose(VJpd)*Diagonal(inv.(vpd .* vpd))*VJpd
    start=combined ? 10 : 9
    for j in 1:q
        om=exp(x[start+j-1])
        G[j,j]+=1.0/(om*om)
    end
    return G
end
function fd_buffered_hessian(w,s,x,e,rep,dt,h,hh)
    # The Hessian perturbations must not alias the score stencil scratch.
    ep,em=copyto!(w.hp,e),copyto!(w.hm,e)
    for j in eachindex(e)
        hj=fd_rel_step(hh,e[j])
        ep[j]+=hj; em[j]-=hj
        gplus=fd_buffered_score!(w.trialscore,w,s,x,ep,rep,dt,h)
        gminus=fd_buffered_score!(w.trial,w,s,x,em,rep,dt,h)
        for i in eachindex(e)
            w.H[i,j]=(gplus[i]-gminus[i])/(2.0*hj)
        end
        ep[j]=em[j]=e[j]
    end
    return 0.5 .* (w.H .+ transpose(w.H))
end
