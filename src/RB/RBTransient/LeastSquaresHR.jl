function RBSteady.LSPGProjection(red::TransientHyperReduction,s,trian,test)
  basis = projection(get_reduction(red),s)
  interp = Interpolation(red,basis,trian,test)
  return HRProjection(red,basis,interp)
end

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

# flatten the time-derivatives into a single (k,trian)-keyed AffineContribution,
# so that we may use the steady procedure essentially ad-hoc
function RBSteady.lspg_space!(cache,red,op::ODEParamOperator,red_trial,red_test)
  trians = get_domains_jac(op)
  keys = Tuple((k,trian) for k in eachindex(cache) for trian in trians[k])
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

function RBSteady.project(a::KroneckerProjection,trial::RBSpace,combine::TimeCombination)
  bt = get_basis_time(a)
  Nt = num_times(a)
  T = eltype(bt)
  Id = T.(I(Nt))

  proj_basis_space = galerkin_projection(get_recast_basis(get_projection_space(a)),get_basis_space(trial))
  proj_basis_time = galerkin_projection(Id,bt,get_basis_time(trial),combine)

  n,rj_space,ns = size(proj_basis_space)
  _,rj_time,nt = size(proj_basis_time)
  TS = promote_type(eltype(proj_basis_space),eltype(proj_basis_time))
  proj_basis = zeros(TS,n*Nt,rj_space*rj_time,ns*nt)
  @inbounds @views for it in 1:nt, is in 1:ns
    ist = (it-1)*ns+is
    for jt in 1:rj_time
      cols = (jt-1)*rj_space+1:jt*rj_space
      cache = proj_basis[:,cols,ist]
      kron!(cache,proj_basis_time[:,jt,it],proj_basis_space[:,:,is])
    end
  end
  ReducedProjection(proj_basis)
end

function RBSteady.project(a::SequentialProjection,trial::RBSpace,combine::TimeCombination)
  #TODO
end