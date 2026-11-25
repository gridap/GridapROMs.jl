function RBSteady.reduced_spaces(red::TransientPetrovGalerkinReduction,feop::ParamOperator,s::AbstractSnapshots)
  @abstractmethod
end

function RBSteady.reduced_basis(red::TransientPetrovGalerkinReduction,feop::ParamOperator,s::AbstractSnapshots)
  reduced_basis(get_reduction(red),feop,s)
end

function RBSteady.reduced_spaces(red::TransientLSPGReduction,feop::ParamOperator,s::AbstractSnapshots)
  J = compute_jacobian(feop,s)
  trial_basis = reduced_basis(red,feop,s)
  test_basis = lspg(trial_basis,J)
  reduced_trial = reduced_subspace(get_trial(feop),trial_basis)
  reduced_test = reduced_subspace(get_test(feop),test_basis)
  return reduced_trial,reduced_test
end

function RBSteady.reduced_spaces(red::TransientTDPGReduction,feop::ParamOperator,s::AbstractSnapshots)
  trial_basis = reduced_basis(red,feop,s)
  us0 = get_initial_param_data(s)
  test_basis = discrete_time_derivative(trial_basis,red.strategy.combination,us0)
  reduced_trial = reduced_subspace(get_trial(feop),trial_basis)
  reduced_test = reduced_subspace(get_test(feop),test_basis)
  return reduced_trial,reduced_test
end

function ODEs.time_derivative(r::RBSpace)
  fet = time_derivative(get_fe_space(r))
  rb = get_reduced_subspace(r)
  reduced_subspace(fet,rb)
end

function discrete_time_derivative(r::RBSpace,args...)
  fet = time_derivative(get_fe_space(r))
  rbt = discrete_time_derivative(get_subspace(r),args...)
  reduced_subspace(fet,rbt)
end

for (f,f!) in zip((:space_project,:space_inv_project),(:project_space!,:inv_project_space!))
  @eval begin
    function $f(r::RBSpace,x::AbstractVector)
      $f(get_reduced_subspace(r),x)
    end

    function $f!(y,r::RBSpace,x::AbstractVector)
      $f!(y,get_reduced_subspace(r),x)
    end
  end
end

function space_project(r::RBSpace,a::RBParamVector)
  project_space!(a.data,r,a.fe_data)
  return a.data
end

function space_inv_project(r::RBSpace,a::RBParamVector)
  inv_project_space!(a.fe_data,r,a.data)
  return a.fe_data
end

function RBSteady.lspg(a::TransientProjection,J::AbstractMatrix)
  X = get_norm_matrix(a)
  P = lspg_prec(X)
  PJas,PJat = space_time_supremizers(P,J,a)
  proj_space = GenericProjection(PJas,get_dof_map(a))
  return TransientProjection(proj_space,PJat)
end

function RBSteady.lspg(a::BlockProjection,J::AbstractMatrix)
  Jblocks = blocks(J)
  array = map(Iterators.product(axes(Jblocks)...)) do (i,j)
    X = get_norm_matrix(a[i])
    P = lspg_prec(X)
    PJaijs,PJaijt = space_time_supremizers(P,Jblocks[i,j],a[j])
    proj_space = GenericProjection(PJaijs,get_dof_map(a[i]))
    TransientProjection(proj_space,PJaijt)
  end
  BlockProjection(array)
end

function RBSteady.compute_jacobian(feop::ODEParamOperator{LinearParamODE},s::AbstractSnapshots)
  r = get_realisation(s)
  x = get_param_data(s)
  order = get_order(feop)
  us = ntuple(_ -> x,Val(order+1))
  ws = ntuple(_ -> 1,Val(order+1))
  jacobian(feop,r,us,ws)
end

function space_time_supremizers(P,J,a::TransientProjection)
  Φs = get_basis_space(a)
  Φt = get_basis_time(a)
  Φ = kron(vec(Φt),Φs) # Nh x Nt*n
  PJa = supremizers(P,J,Φ) # Nh x Nt*n
  reductions = fill(Reduction(1e-12),2) # we want to make this exact
  tucker(reductions,PJa)
end