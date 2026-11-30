function RBSteady.reduced_spaces(red::TransientTDPGReduction,feop::ParamOperator,s::AbstractSnapshots)
  trial_basis = reduced_basis(red,feop,s)
  test_basis = discrete_time_derivative(trial_basis,red.strategy.combination;orthogonalise=true)
  reduced_trial = reduced_subspace(get_trial(feop),trial_basis)
  reduced_test = reduced_subspace(get_test(feop),test_basis)
  return reduced_trial,reduced_test
end

function ODEs.time_derivative(r::RBSpace)
  fet = time_derivative(get_fe_space(r))
  rb = get_reduced_subspace(r)
  reduced_subspace(fet,rb)
end

function discrete_time_derivative(r::RBSpace,args...;kwargs...)
  fet = time_derivative(get_fe_space(r))
  rbt = discrete_time_derivative(get_subspace(r),args...;kwargs...)
  reduced_subspace(fet,rbt)
end

get_basis_space(r::RBSpace) = get_basis_space(get_reduced_subspace(r))
get_basis_time(r::RBSpace) = get_basis_time(get_reduced_subspace(r))

num_fe_dofs_space(r::RBSpace) = num_free_dofs_space(get_fe_space(r))
num_reduced_dofs_space(r::RBSpace) = num_reduced_dofs_space(get_reduced_subspace(r))
ParamDataStructures.num_times(r::RBSpace) = num_times(get_reduced_subspace(r))
num_reduced_dofs_time(r::RBSpace) = num_reduced_dofs_time(get_reduced_subspace(r))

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