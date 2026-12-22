using Random, SHA
length(ARGS)==1 || error("Usage: simulate.jl OUTPUT_CSV")
include("common.jl")

# Use the recorded full-precision generating values.
truth = log.(vec(readdlm(joinpath(DATA_DIR, "simulation_truth.csv"), ',', Any; skipstart=1)[:,2]))
rng = MersenneTwister(20260822)
omega = exp.(truth[10:16])
residual_sd = exp.(truth[17:20])
times = vcat(PK_TIMES, ANC_TIMES)
endpoint = vcat(fill(1,length(PK_TIMES)), fill(2,length(ANC_TIMES)))
order = sortperm(times)
target = abspath(ARGS[1])
ispath(target) && error("Output path already exists: $target")
mkpath(dirname(target))

# The reference CSV uses LF line endings and retains negative observations.
open(target, "w") do io
    println(io, "@ID,TIME,DV,AMT,EVID,MDV,CMT,DVID")
    for id in 1:100
        dose = subject_dose(id)
        eta = omega .* randn(rng,Q)
        subject = FKSubject(id,dose,times,endpoint,zeros(length(times)),order)
        predicted = predict_subject(subject,truth,eta)
        noise = [randn(rng) for _ in predicted]
        println(io, join((id,0,0,dose,1,1,1,0),','))
        for j in order
            k = endpoint[j]
            add, prop = residual_sd[(2k-1):2k]
            observed = predicted[j] + sqrt(variance(predicted[j],add,prop))*noise[j]
            println(io, join((id,times[j],observed,0,0,0,k==1 ? 2 : 8,k),','))
        end
    end
end
digest = open(io -> bytes2hex(sha256(io)),target)
println("SHA-256: ", digest)
if digest != strip(read(joinpath(DATA_DIR,"fk_dataset.sha256"),String))
    error("Generated CSV differs from the reference checksum. Use the bundled dataset for the benchmark.")
end
