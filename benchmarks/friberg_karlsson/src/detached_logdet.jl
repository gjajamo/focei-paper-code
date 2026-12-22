# Holmes et al., NeuralNLME (October 2026), Sec. 3.2: hold the
# inverse-curvature weight fixed for each first-derivative sweep.
# This rule supplies a ForwardDiff JVP, not a reverse-mode implementation.
const FOCEI_DETACHED_TRACE = get(ENV, "FOCEI_AD_TRACE", "0") == "1"

trace_logdet(original, A) = original(A)

function trace_logdet(original, A::AbstractMatrix{ForwardDiff.Dual{Tag,V,N}}) where {Tag,V<:AbstractFloat,N}
    primal = ForwardDiff.value.(A)
    value = original(primal) # identical value/domain check to the production criterion
    S = Symmetric((primal + transpose(primal)) / 2)
    F = cholesky(S; check=true)
    weight = inv(F)
    # Contract the incoming tangent(s) of G against G^-1. There is no AD
    # derivative through either factorization, and no q×q×p tensor.
    tangent = zero(ForwardDiff.Partials{N,V})
    for j in axes(A,2), i in axes(A,1)
        # Symmetrize the weight explicitly, matching the primal logdet rule.
        tangent += ((weight[i,j] + weight[j,i]) / 2) * ForwardDiff.partials(A[i,j])
    end
    return ForwardDiff.Dual{Tag}(value, tangent)
end

# Higher derivatives of logdet are not needed here. A dual-of-dual input
# deliberately falls back to the original implementation for such callers.
