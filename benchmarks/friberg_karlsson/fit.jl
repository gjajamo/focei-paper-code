length(ARGS) in (2,3) || error("Usage: fit.jl OUTPUT_DIR METHOD [START_IDS|--check]")
include("common.jl")
const OUT=ARGS[1]
const METHOD=ARGS[2]
const CHECK=length(ARGS)==3 && ARGS[3]=="--check"
const STARTS=length(ARGS)==3 && !CHECK ? parse.(Int,split(ARGS[3],',')) : collect(0:9)
@assert !isempty(STARTS) && all(id->0<=id<=9, STARTS) && allunique(STARTS)
@assert Threads.nthreads()==8 && BLAS.get_num_threads()==1 && FK_EBE_GUARD[]
@assert ENV["FOCEI_AD_PREALLOC"]=="1" && ENV["FOCEI_AD_TRACE"]=="0"
@assert ENV["FK_MAXITER_ETA"]=="50" && ENV["FK_EBE_TOL"]=="6e-6"
@assert ENV["FK_ONE_STEP_RESIDUAL_CORRECTION"]=="true"
@assert METHOD!="FD" || FK_FD_PREALLOC
@assert open(io->bytes2hex(sha256(io)),DATA)==strip(read(joinpath(DATA_DIR,"fk_dataset.sha256"),String))
subjects=load_fk_data()
bank,h=readdlm(joinpath(DATA_DIR,"friberg_karlsson_starts_julia.csv"),',',Float64;header=true)
@assert size(bank)==(10,P+1) && bank[:,1]==collect(0:9)
lo,hi=fk_bounds()
@assert all(lo' .<= bank[:,2:end] .<= hi')
x0=Vector{Float64}(bank[1,2:end])
v,g,_,_=fk_value_grad(METHOD,subjects[1:2],x0)
@assert isfinite(v) && all(isfinite,g)
if METHOD=="FD"
    et,s0,n0=fk_fd_solve_all_modes(subjects[1:2],x0)
    w=FKFDPopulationBuffers(subjects[1:2])
    vb,s1,n1=fk_fd_buffered_mode_value!(w,subjects[1:2],x0)
    vu=sum(2*(h_i(s,x0,e)+0.5*logdet_spd(fk_fd_focei_curvature(s,x0,e))) for (s,e) in zip(subjects[1:2],et))
    @assert (vb,s1,n1)==(vu,s0,n0) && all(b.eta==e for (b,e) in zip(w.subjects,et))
end
println("Checked the input data, 10 starting vectors, and $METHOD on two subjects.")
CHECK && exit()
ispath(OUT) && error("Output path already exists: $OUT")
mkpath(joinpath(OUT,"traces"))
rows=NamedTuple[]
fail=Int[]
open(joinpath(OUT,"endpoint_checks.csv"),"w") do io
    println(io,"start_id,native_ofv,common_ofv,common_ebe_count,common_max_score,optimizer_converged,elapsed_seconds,failed")
    flush(io)
    for id in STARTS
        println("Starting fit $id")
        ENV["FK_OUTER_TRACE_PATH"]=joinpath(OUT,"traces",@sprintf("start_%02d.csv",id))
        try
            r=fk_optimize_one(METHOD,subjects,Vector{Float64}(bank[id+1,2:end]),lo,hi;maxiter=OUTER_CAP)
            push!(rows,merge(r,(start_id=id,)))
            fk_write_rows(joinpath(OUT,"friberg_karlsson_multistart.csv"),rows)
            v,score,n,_=fk_mode_value(subjects,r.theta)
            bad=r.failed || !isfinite(v) || n!=length(subjects)
            bad && push!(fail,id)
            println(io,join((id,r.canonical_value,v,n,score,r.optimizer_converged,r.wall_sec,bad),','));flush(io)
            println(@sprintf("Start %d: common OFV %.8f, elapsed %.2f s, %d/100 EBEs met tolerance",id,v,r.wall_sec,n))
        catch err
            push!(fail,id)
            @error "FK fit or verification error" id exception=(err,catch_backtrace())
            flush(stderr)
        end
    end
end
println("Saved $(length(rows))/$(length(STARTS)) fits. Starts failing checks: $(join(fail,','))")
isempty(fail) || exit(2)
