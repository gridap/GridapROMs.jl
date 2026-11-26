function RBSteady.LSPGProjection(red::TransientHyperReduction,s,trian,test)
  basis = projection(get_reduction(red),s)
  interp = Interpolation(red,basis,trian,test)
  return HRProjection(red,basis,interp)
end

# A KroneckerReduction-based LSPG runs through `SpaceTimeParamOperator`: the
# whole time history is one space-time unknown, solved as a single (space-
# time) system -- *not* time-marched -- so the per-order weight Gridap's
# ODE solvers would apply online (e.g. ThetaMethod's ws=(θ*dt,1)) is always
# trivially 1 here (confirmed in `SpaceTimeParamOperator`'s constructor) and
# needs no attention. What *does* still matter per order is the discrete
# stencil that couples adjacent time levels (e.g. ThetaMethod's (θ,1-θ) for
# the stiffness order, (1/dt,-1/dt) for the mass order) -- `get_time_combination(red)`
# -- which must enter the *time* factor of the column-only projection below,
# exactly as it does for ordinary (row+column) Galerkin HR

function RBSteady.LSPGProjection(red::TransientHyperReduction,s,trian,trial,test)
  basis = projection(get_reduction(red),s)
  proj_basis = project(basis,trial,get_time_combination(red))
  interp = Interpolation(red,basis,trian,trial,test)
  return HRProjection(red,proj_basis,interp)
end

function RBSteady.LSPGProjection(red::TransientNoHyperReduction,s,trian,test)
  msg = """
    hypred_strategy=:none (exact, full online reassembly) is incompatible with
    LSPG: it relies on there being no fixed set of empirical modes to pair
    offline, which is the opposite of what the LSPG cross-contraction here
    needs. Use :deim, :sopt or :rbf instead.
  """
  @notimplemented msg
end

function RBSteady.LSPGProjection(red::TransientNoHyperReduction,s,trian,trial,test)
  msg = """
    hypred_strategy=:none (exact, full online reassembly) is incompatible with
    LSPG: it relies on there being no fixed set of empirical modes to pair
    offline, which is the opposite of what the LSPG cross-contraction here
    needs. Use :deim, :sopt or :rbf instead.
  """
  @notimplemented msg
end

function RBSteady.LSPGProjection(red::TransientAffineHyperReduction,s,trian,test)
  basis = projection(get_reduction(red),s)
  interp = Interpolation(red,basis,s)
  return HRProjection(red,basis,interp)
end

function RBSteady.LSPGProjection(red::TransientAffineHyperReduction,s,trian,trial,test)
  basis = projection(get_reduction(red),s)
  interp = Interpolation(red,basis,s)
  return HRProjection(red,basis,interp)
end

function RBSteady.LSPGProjection(red::TransientRBFHyperReduction,s,trian,test)
  basis = projection(get_reduction(red),s)
  interp = Interpolation(red,basis,s)
  return HRProjection(red,basis,interp)
end

function RBSteady.LSPGProjection(red::TransientRBFHyperReduction,s,trian,trial,test)
  basis = projection(get_reduction(red),s)
  proj_basis = project(basis,trial)
  interp = Interpolation(red,basis,s)
  return HRProjection(red,proj_basis,interp)
end

# offline: flatten the K time-derivative orders' per-domain APhi's into a
# single (k,trian)-keyed AffineContribution, so the (unchanged) RBSteady
# cross-pairing machinery (pair_spaces/lspg_jj_entries/lspg_jr_entries) can
# treat every (order,domain) combination exactly like RBSteady treats domains
# alone -- needed because the same Triangulation can appear in several orders
# (e.g. both the stiffness and the mass term integrate over the same Ω)

function RBSteady.lspg_space!(cache,red,op::ODEParamOperator,red_trial,red_test)
  trians = get_domains_jac(op)
  K = length(cache)
  keys = Tuple((k,trian) for k in 1:K for trian in trians[k])
  contribution(keys) do (k,trian)
    jac = RBSteady._jacobian_for_trian!(cache[k],op,trian)
    RBSteady.reduced_lspg_form(red[k],jac,trian,red_trial,red_test)
  end
end

function RBSteady.reduced_weak_form(
  solver::RBSolver{<:Any,<:Any,<:TransientLSPGReduction},
  op::ODEParamOperator,
  red_trial::RBSpace,
  red_test::RBSpace,
  s::AbstractSnapshots
  )

  lspg_test = RBSteady.lspg_space(solver,op,red_trial,red_test,s)
  red_jac = RBSteady.lspg_jacobian(solver,op,red_trial,lspg_test,s)
  red_res = RBSteady.lspg_residual(solver,op,red_trial,red_test,lspg_test,s)
  return red_jac,red_res
end

# compat

get_basis_space(r::RBSpace) = get_basis_space(get_reduced_subspace(r))
get_basis_time(r::RBSpace) = get_basis_time(get_reduced_subspace(r))

Base.eltype(::Type{<:TransientProjection{A,B}}) where {A,B} = promote_type(eltype(A),eltype(B))

# LSPG needs a plain, flat `(n,r,m)`-shaped APhi (n = *full* space-time row
# count, matching how `SpaceTimeParamOperator` treats the whole time history
# as one space-time unknown) to feed into the (unchanged) RBSteady
# `lspg_cross` kernels. Ordinary (row+column) Galerkin HR always ends up with
# such a flat `ReducedAlgebraicProjection` regardless of whether the basis
# started out Kronecker-factored, by projecting both the row (test) and
# column (trial) spaces; LSPG only projects the column (trial) space, on
# *both* the space and time factors (reusing the existing row+column time
# kernel with an identity "test" time basis to skip the row reduction, so the
# discrete stencil/`combine` weighting is still applied), then materializes
# the kron product of the two column-projected factors

function RBSteady.project(a::KroneckerProjection,trial::RBSpace,combine::TimeCombination)
  proj_basis_space = galerkin_projection(get_recast_basis(get_projection_space(a)),get_basis_space(trial))
  Ta = get_basis_time(a)
  Nt = size(Ta,1)
  Id = Matrix{eltype(Ta)}(I,Nt,Nt)
  proj_basis_time = galerkin_projection(Id,Ta,get_basis_time(trial),combine)

  n,rj_space,ns = size(proj_basis_space)
  _,rj_time,nt = size(proj_basis_time)
  TS = promote_type(eltype(proj_basis_space),eltype(proj_basis_time))
  out = zeros(TS,n*Nt,rj_space*rj_time,ns*nt)
  @inbounds for it in 1:nt, is in 1:ns
    ist = (it-1)*ns+is
    for jt in 1:rj_time
      cols = (jt-1)*rj_space+1:jt*rj_space
      @views out[:,cols,ist] .= kron(proj_basis_time[:,jt,it],proj_basis_space[:,:,is])
    end
  end
  ReducedProjection(out)
end

function RBSteady.galerkin_projection(
  a::KroneckerProjection,
  proj_right::KroneckerProjection,
  combine
  )

  proj_basis_space = galerkin_projection(
    get_recast_basis(get_projection_space(a)),
    get_basis_space(proj_right)
  )

  proj_basis_time = galerkin_projection(
    get_basis_time(a),
    get_basis_time(proj_right),
    combine
  )

  N = num_fe_dofs(a)
  ns = num_reduced_dofs_space(a)
  nt = num_reduced_dofs_time(a)
  n = num_reduced_dofs(a)
  nright = num_reduced_dofs(proj_right)

  T = projection_eltype(proj_right)
  S = projection_eltype(a)
  TS = promote_type(T,S)
  proj_basis = zeros(TS,N,nright,n)
  @inbounds @views for it = 1:nt, is = 1:ns
    ist = (it-1)*ns+is
    cache = proj_basis[:,:,ist]
    kron!(cache,proj_basis_time[:,:,it],proj_basis_space[:,:,is])
  end

  return ReducedProjection(proj_basis)
end

function RBSteady.galerkin_projection(
  a::SequentialProjection,
  proj_right::SequentialProjection,
  combine
  )

  p_space = space_contractions(a,proj_right)

  a_time = get_core_time(a)
  pr_time = get_core_time(proj_right)
  p_time = contraction(a_time,pr_time,combine)

  p = sequential_product(p_space...,p_time)
  proj_cores = dropdims(p;dims=(1,2,3)) # N x n_a x n_trial
  proj_cores = permutedims(proj_cores,(1,3,2)) # N x n_trial x n_a

  return ReducedProjection(proj_cores)
end