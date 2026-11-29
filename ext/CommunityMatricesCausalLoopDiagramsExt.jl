module CommunityMatricesCausalLoopDiagramsExt

using CausalLoopDiagrams: AbstractCausalLoopDiagram, CausalLoopDiagram, Polarity,
                          POSITIVE, NEGATIVE, NO_EFFECT, INDETERMINATE,
                          add_factor!, add_link!, factor_names, polarity_matrix
using CommunityMatrices: CommunityMatrices, InteractionMatrix, MatrixMetadata, SignedDigraph,
                         SignPattern, nspecies, taxa, signed_digraph, unknown_links

function CommunityMatrices.sign_diagram(sd::SignedDigraph; atol::Real = 1e-12)
    factors = Symbol.(taxa(sd))
    cld = CausalLoopDiagram()
    for f in factors
        add_factor!(cld, f)
    end
    n = nspecies(sd)
    unk = unknown_links(sd)
    for j in 1:n, i in 1:n
        if unk[i, j]
            add_link!(cld, factors[j], factors[i], INDETERMINATE)
        elseif sd.S[i, j] > 0
            add_link!(cld, factors[j], factors[i], POSITIVE)
        elseif sd.S[i, j] < 0
            add_link!(cld, factors[j], factors[i], NEGATIVE)
        end
    end
    return cld
end

function CommunityMatrices.sign_diagram(x::InteractionMatrix; atol::Real = 1e-12)
    return CommunityMatrices.sign_diagram(signed_digraph(x; atol = atol))
end

function CommunityMatrices.sign_diagram(sp::SignPattern)
    return CommunityMatrices.sign_diagram(SignedDigraph(sp))
end

function CommunityMatrices.SignedDigraph(cld::AbstractCausalLoopDiagram;
                                         meta::Union{Nothing,MatrixMetadata} = nothing)
    P = polarity_matrix(cld)
    n = size(P, 1)
    S = zeros(Int8, n, n)
    unk = falses(n, n)
    for source in 1:n, target in 1:n
        p = P[source, target]
        if p == POSITIVE
            S[target, source] = Int8(1)
        elseif p == NEGATIVE
            S[target, source] = Int8(-1)
        elseif p != NO_EFFECT
            unk[target, source] = true
        end
    end
    m = if meta === nothing
        MatrixMetadata(; taxa = string.(factor_names(cld)),
                         derivation = "from CausalLoopDiagrams.CausalLoopDiagram")
    else
        meta
    end
    return SignedDigraph(S; unknown = unk, meta = m)
end

end
