using DelimitedFiles, LinearAlgebra, Statistics, Printf, Random, SHA
ENV["FK_SKIP_MAIN"] = "true"
ENV["FK_DESIGN"] = "targeted_pkpd_51subjects" # Select the sampling grid, not the cohort size.
ENV["FK_MAXITER_ETA"] = "50"
ENV["FK_EBE_TOL"] = "6e-6"
ENV["FK_EBE_GUARD"] = "1"
ENV["FK_ONE_STEP_RESIDUAL_CORRECTION"] = "true"
ENV["FK_FD_PREALLOC"] = "1"
ENV["FOCEI_AD_PREALLOC"] = "1"
ENV["FOCEI_AD_TRACE"] = "0"
BLAS.set_num_threads(1)
include(joinpath(@__DIR__, "scripts", "run_friberg_karlsson_multistart.jl"))

const DATA_DIR = joinpath(@__DIR__, "data")
const DATA = joinpath(DATA_DIR, "friberg_karlsson.csv")
const FK_PARAMS = ("logCL","logQ","logV1","logV2","logKA","logMTT","logCIRC0","logGAMMA","logALPHA",
    "logOM_CL","logOM_Q","logOM_V1","logOM_V2","logOM_MTT","logOM_CIRC0","logOM_ALPHA",
    "logSIGMA_ADD_PK","logSIGMA_PROP_PK","logSIGMA_ADD_ANC","logSIGMA_PROP_ANC")
const EBE_CAP = 50
const OUTER_CAP = 150

function load_fk_data(path=DATA)
    subjects=FKSubject[]
    open(path) do io
        @assert readline(io)=="@ID,TIME,DV,AMT,EVID,MDV,CMT,DVID"
        for id in 1:100
            row=split(readline(io),',')
            @assert parse(Int,row[1])==id && row[5:8]==["1","1","1","0"]
            @assert parse(Float64,row[2])==0.0 && parse(Float64,row[3])==0.0
            dose=parse(Float64,row[4])
            @assert dose==subject_dose(id)
            times=Float64[]; y=Float64[]; endpoints=Int[]
            for _ in 1:(length(PK_TIMES)+length(ANC_TIMES))
                row=split(readline(io),',')
                @assert parse(Int,row[1])==id && row[5:6]==["0","0"]
                k=parse(Int,row[8])
                @assert k in (1,2) && row[7]==(k==1 ? "2" : "8")
                push!(times,parse(Float64,row[2])); push!(y,parse(Float64,row[3]))
                push!(endpoints,k)
            end
            @assert times[endpoints.==1]==PK_TIMES && times[endpoints.==2]==ANC_TIMES
            @assert issorted(times) && all(isfinite,y)
            # Recover the original model's PK-then-ANC storage order. The
            # integration order stays time sorted, as in the archived fits.
            reorder=sortperm(endpoints;alg=MergeSort)
            push!(subjects,FKSubject(id,dose,times[reorder],endpoints[reorder],y[reorder],invperm(reorder)))
        end
        @assert eof(io)
    end
    return subjects
end
