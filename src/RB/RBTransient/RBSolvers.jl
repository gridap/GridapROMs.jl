function RBSteady.RBSolver(
  fesolver::ODESolver,
  reduction::Reduction;
  nparams_res=20,
  nparams_jacs=ntuple(_ -> 20,get_time_order(fesolver)+1),
  verbose=true,
  hypred_strategy=:deim,
  kwargs...
  )

  c = TimeCombination(fesolver)
  res_hypred_strategy = hypred_strategy==:time_affine ? :deim : hypred_strategy
  residual_reduction = TransientHyperReduction(c,reduction;nparams=nparams_res,hypred_strategy=res_hypred_strategy,kwargs...)
  jacobian_reduction = ntuple(
    i -> TransientHyperReduction(
      CombinationOrder{i}(c),reduction;
      nparams=nparams_jacs[i],hypred_strategy,kwargs...
    ),
    Val(get_time_order(fesolver)+1)
  )
  RBSolver(fesolver,reduction,residual_reduction,jacobian_reduction;tracker=RBPerformanceTracker(;verbose))
end

function RBSteady.RBSolver(
  fesolver::GeneralizedAlpha2,
  reduction::Reduction;
  nparams_res=20,
  nparams_jacs=ntuple(_ -> 20,get_time_order(fesolver)+1),
  verbose=true,
  hypred_strategy=:deim,
  kwargs...
  )

  c = TimeCombination(fesolver)
  res_hypred_strategy = hypred_strategy==:time_affine ? :deim : hypred_strategy
  r′ = TransientPetrovGalerkinReduction(reduction,PetrovTimeDerivative(CombinationOrder{1}(c)))
  residual_reduction = TransientHyperReduction(c,r′;nparams=nparams_res,hypred_strategy=res_hypred_strategy,kwargs...)
  jacobian_reduction = ntuple(
    i -> TransientHyperReduction(
      CombinationOrder{i}(c),r′;
      nparams=nparams_jacs[i],hypred_strategy,kwargs...
    ),
    Val(get_time_order(fesolver)+1)
  )
  RBSolver(fesolver,r′,residual_reduction,jacobian_reduction;tracker=RBPerformanceTracker(;verbose))
end

# a TransientPetrovGalerkinReduction only wraps a LocalReduction in its `reduction`
# field, so it doesn't match the `Union{LocalReduction,SupremizerReduction{...}}`
# dispatch in RBSteady that picks a LocalRBSolver; without this, a GenAlpha2
# (second-order) + LocalReduction combination silently falls through to a
# GlobalRBSolver, which never localizes to a cluster before projecting
function RBSteady.RBSolver(
  fesolver,
  state_reduction::TransientPetrovGalerkinReduction{<:Any,<:Any,<:Any,<:LocalReduction},
  residual_reduction,
  jacobian_reduction;
  kwargs...
  )

  LocalRBSolver(fesolver,state_reduction,residual_reduction,jacobian_reduction;kwargs...)
end

const TransientRBSolver{A<:ODESolver,B,C,D,E} = RBSolver{A,B,C,D,E}

ParamODEs.TimeCombination(s::TransientRBSolver) = TimeCombination(get_fe_solver(s))
ParamODEs.TimeCombination(s::TransientRBSolver{<:ODESolver,B,<:TimeMarchingReduction}) where B = TimeMarchingCombination(get_fe_solver(s))

RBSteady.get_reduced_solver(::ODESolver) = @abstractmethod
RBSteady.get_reduced_solver(s::ThetaMethod) = ThetaMethod(get_reduced_solver(s.sysslvr),s.dt,s.θ)
RBSteady.get_reduced_solver(s::GeneralizedAlpha1) = GeneralizedAlpha1(get_reduced_solver(s.sysslvr),s.dt,s.αf,s.αm,s.γ)
RBSteady.get_reduced_solver(s::GeneralizedAlpha2) = GeneralizedAlpha2(get_reduced_solver(s.sysslvr),s.dt,s.αf,s.αm,s.γ,s.β)

RBSteady.num_jac_params(s::TransientRBSolver) = maximum(map(num_params,s.jacobian_reduction))

function RBSteady.solution_snapshots(
  fesolver::ODESolver,
  op::ODEParamOperator,
  r::TransientRealisation,
  args...
  )

  i = get_dof_map(op)
  sol = solve(fesolver,op,r,args...)
  values = collect(sol)
  initial_values = initial_conditions(sol)
  snaps = Snapshots(values,initial_values,i,r)
  return snaps
end

function Algebra.solve(
  solver::GlobalRBSolver,
  op::NonlinearOperator,
  r::TransientRealisation,
  us0::Tuple{Vararg{RBParamVector}}
  )

  trial = get_trial(op)(r)
  x̂ = zero_free_values(trial)

  fesolver = SpaceTimeSolver(solver,us0)
  nlop = parameterise(op,r)
  syscache = allocate_systemcache(nlop,x̂)

  solve!(x̂,fesolver,nlop,syscache)
  inv_project!(x̂,trial)

  return ODERBParamVector(x̂,us0)
end

function Algebra.solve(
  solver::GlobalRBSolver,
  op::NonlinearOperator,
  r::TransientRealisation,
  us0::Tuple{Vararg{AbstractVector}}
  )

  trial = get_trial(op)
  us0′ = ()
  for u0 in us0
    u0 = _setup(trial,u0)
    û0 = space_project(trial,u0)
    us0′ = (us0′...,RBParamVector(û0,u0))
  end
  if length(us0′) < get_order(op) + 1
    fesolver = get_fe_solver(solver)
    us0′ = add_initial_conditions(fesolver,op,r,us0′)
  end
  solve(solver,op,r,us0′)
end

function Algebra.solve(
  solver::GlobalRBSolver,
  op::NonlinearOperator,
  r::TransientRealisation,
  uhs0::Tuple{Vararg{Function}}
  )

  params = get_params(r)
  us0 = map(uh0 -> get_free_dof_values(uh0(params)),uhs0)
  solve(solver,op,r,us0)
end

function Algebra.solve(
  solver::GlobalRBSolver,
  op::NonlinearOperator,
  r::TransientRealisation,
  u0::Any
  )

  solve(solver,op,r,(u0,))
end

# local solver

function RBSteady.to_realisation(r::TransientRealisation,μ)
  ploc = RBSteady.to_realisation(get_params(r),μ)
  all_times = [get_initial_time(r),get_times(r)...]
  TransientRealisation(ploc,all_times)
end

function RBSteady.to_param_array(r::TransientRealisation,x)
  _permutelastdims(param_cat(x);nparams=num_params(r))
end

# utils 

get_time_order(::ODESolver) = @abstractmethod
get_time_order(::ThetaMethod) = 1
get_time_order(::GeneralizedAlpha1) = 1
get_time_order(::GeneralizedAlpha2) = 2

function _setup(U,u0)
  u0
end

function _setup(U::MultiFieldRBSpace,u0::ConsecutiveParamVector)
  offsets = _get_offsets(U.space)
  map(1:num_fields(U)) do i
    get_param_entry(u0,offsets[i]+1:offsets[i+1])
  end |> mortar
end

function _get_offsets(U::MultiFieldFESpace)
  o = (0,)
  for Ui in U
    o = (o...,o[end]+num_free_dofs(Ui))
  end
  o
end

_permutelastdims(x::AbstractParamVector;kwargs...) = @notimplemented

function _permutelastdims(x::ConsecutiveParamVector;nparams::Int)
  ntimes = Int(param_length(x)/nparams)
  data = get_all_data(x)
  data′ = similar(data)
  @inbounds for ip in 1:nparams
    ipt = (ip-1)*ntimes+1:ip*ntimes
    ipt′ = ip:nparams:nparams*ntimes
    @views data′[:,ipt′] .= data[:,ipt]
  end
  ConsecutiveParamArray(data′) 
end

function _permutelastdims(x::BlockParamVector;kwargs...)
  map(y -> _permutelastdims(y;kwargs...),blocks(x)) |> mortar 
end

function _permutelastdims(x::RBParamVector;kwargs...)
  fe_data′ = _permutelastdims(x.fe_data;kwargs...)
  RBParamVector(x.data,fe_data′)
end