using CausalLoopDiagrams: CausalLoopDiagram, Polarity, POSITIVE, NEGATIVE, NO_EFFECT, INDETERMINATE,
                          causal_loop_diagram, factor_names, has_link, link_polarity, polarity_matrix,
                          nfactors, nlinks

@testset "CommunityMatricesCausalLoopDiagramsExt: lossless sign functor" begin
    # 1. SignedDigraph with +, -, 0, unknown (INDETERMINATE), and an isolated species
    S = Int8[-1 -1  0  0;
              1  0  0  0;
              0  1 -1  0;
              0  0  0  0]
    unk = falses(4, 4)
    unk[1, 3] = true   # sp3 -> sp1 unknown
    unk[3, 3] = true   # sp3 -> sp3 unknown (overrides S[3,3] = -1 to 0)
    meta = MatrixMetadata(taxa = ["Basal", "Herb", "Pred", "Iso"], derivation = "hand-built web")
    sd = SignedDigraph(S; unknown = unk, meta = meta)
    @test sd.S[3, 3] == 0

    cld = sign_diagram(sd)
    @test cld isa CausalLoopDiagram
    @test factor_names(cld) == [:Basal, :Herb, :Pred, :Iso]
    @test nfactors(cld) == 4
    # Orientation check: entry (i, j) is effect of j (source) on i (target)
    @test link_polarity(cld, :Basal, :Basal) == NEGATIVE
    @test link_polarity(cld, :Herb, :Basal) == NEGATIVE
    @test link_polarity(cld, :Basal, :Herb) == POSITIVE
    @test link_polarity(cld, :Herb, :Pred) == POSITIVE
    @test link_polarity(cld, :Pred, :Basal) == INDETERMINATE
    @test link_polarity(cld, :Pred, :Pred) == INDETERMINATE
    @test !has_link(cld, :Herb, :Herb)
    @test !has_link(cld, :Iso, :Basal) && !has_link(cld, :Basal, :Iso)

    # 2. Lossless inverse: CausalLoopDiagram -> SignedDigraph
    sd_back = SignedDigraph(cld)
    @test sd_back.S == sd.S
    @test unknown_links(sd_back) == unknown_links(sd)
    @test taxa(sd_back) == taxa(sd)

    # 3. Full 3-way lossless round-trip: SignedDigraph <-> SignPattern <-> CausalLoopDiagram
    sp1 = SignPattern(sd)
    cld_from_sp = sign_diagram(sp1)
    @test polarity_matrix(cld_from_sp) == polarity_matrix(cld)
    @test factor_names(cld_from_sp) == factor_names(cld)

    sp_from_cld = SignPattern(cld; self_regulation = :as_drawn, collapse = false)
    @test sp_from_cld.S == sp1.S
    @test sp_from_cld.unknown == sp1.unknown
    @test sp_from_cld.labels == sp1.labels

    sd_cycle = SignedDigraph(sp_from_cld)
    @test sd_cycle.S == sd.S
    @test unknown_links(sd_cycle) == unknown_links(sd)
    @test taxa(sd_cycle) == taxa(sd)

    # 4. Parallel conflicting links in a CLD combine to INDETERMINATE -> unknown in SignedDigraph
    cld_par = causal_loop_diagram([(:A, :B) => POSITIVE,
                                   (:A, :B) => NEGATIVE,
                                   (:B, :A) => NEGATIVE,
                                   (:A, :A) => NO_EFFECT];
                                  factors = [:A, :B])
    sd_par = SignedDigraph(cld_par)
    @test taxa(sd_par) == ["A", "B"]
    @test unknown_links(sd_par)[2, 1] && sd_par.S[2, 1] == 0
    @test sd_par.S[1, 2] == -1 && !unknown_links(sd_par)[1, 2]
    @test sd_par.S[1, 1] == 0 && !unknown_links(sd_par)[1, 1]

    # 5. InteractionMatrix subtypes -> sign_diagram
    a = AlphaMatrix([-1.0 -0.5; 0.4 -0.2], [1.0, 0.1]; meta = MatrixMetadata(taxa = ["Prey", "Pred"]))
    J = jacobian(a)
    cm = per_capita(J)
    for x in (a, J, cm)
        d = sign_diagram(x; atol = 1e-12)
        @test factor_names(d) == [:Prey, :Pred]
        @test link_polarity(d, :Prey, :Prey) == NEGATIVE
        @test link_polarity(d, :Pred, :Prey) == NEGATIVE
        @test link_polarity(d, :Prey, :Pred) == POSITIVE
        @test link_polarity(d, :Pred, :Pred) == NEGATIVE
    end

    # FluxMatrix with reciprocal predation -> INDETERMINATE link in sign_diagram
    fm = FluxMatrix([0.0 0.0 0.0; 1.2 0.0 0.4; 0.7 0.5 0.0], [2.0, 1.0, 0.8];
                    meta = MatrixMetadata(taxa = ["Res", "C1", "C2"]))
    d_fm = sign_diagram(fm)
    @test factor_names(d_fm) == [:Res, :C1, :C2]
    @test link_polarity(d_fm, :Res, :C1) == POSITIVE
    @test link_polarity(d_fm, :C1, :Res) == NEGATIVE
    @test link_polarity(d_fm, :C1, :C2) == INDETERMINATE
    @test link_polarity(d_fm, :C2, :C1) == INDETERMINATE

    # atol thresholding on Jacobian
    J_eps = Jacobian([-1.0 1e-14; 0.5 -1e-15], [1.0, 1.0]; meta = MatrixMetadata(taxa = ["u", "v"]))
    d_eps = sign_diagram(J_eps; atol = 1e-12)
    @test !has_link(d_eps, :v, :u)
    @test !has_link(d_eps, :v, :v)
    @test link_polarity(d_eps, :u, :v) == POSITIVE
    @test link_polarity(d_eps, :u, :u) == NEGATIVE
end
