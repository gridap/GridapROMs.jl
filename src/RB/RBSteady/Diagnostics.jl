"""
    struct DiagnosticsContribution{A,B,C}
      fecache::A
      coeff::B
      hypred::C
    end

Diagnostic counterpart of [`HRParamArray`](@ref). Unlike `HRParamArray`, which
accumulates hyper-reduced contributions across triangulations into a single
reduced-dimension array, `DiagnosticsContribution` keeps one per-triangulation entry
in `hypred::C`, where `C` is either an `ArrayContribution` (steady) or a
`ArrayContributionTuple` (transient Jacobians). Each entry stores the
reconstruction of the HR operator contribution from that triangulation,
expanded back to a high-dimensional (FE or RB) space so that it can be
directly compared with full-order snapshots.
"""
struct DiagnosticsContribution{A,B,C}
  fecache::A
  coeff::B
  hypred::C
end

function allocate_dcontribution(a::AffineContribution,r::AbstractRealisation)
  fecache = allocate_coefficient(a,r)
  coeff = allocate_coefficient(a,r)
  hypred = contribution(get_domains(a)) do trian
    allocate_hyper_reduction(a[trian],r)
  end
  DiagnosticsContribution(fecache,coeff,hypred)
end

function allocate_diagnostic_residual(
  op::RBOperator,
  r::Realisation,
  u::AbstractVector,
  paramcache
  )

  rhs = get_rhs(op)
  allocate_dcontribution(rhs,r)
end

function allocate_diagnostic_residual(
  op::RBOperator{O,A,<:NoHRContribution},
  r::Realisation,
  u::AbstractVector,
  paramcache
  ) where {O,A}

  rhs = get_rhs(op)
  b0 = allocate_residual(op.op,r,u,paramcache)
  b = contribution(get_domains(rhs)) do trian
    similar(b0)
  end
  b̂ = allocate_dcontribution(rhs,r)
  DiagnosticsContribution(b,b̂.coeff,b̂.hypred)
end

function allocate_diagnostic_residual(nlop::GenericParamNonlinearOperator,u)
  allocate_diagnostic_residual(nlop.op,nlop.μ,u,nlop.paramcache)
end

function allocate_diagnostic_jacobian(
  op::RBOperator,
  r::Realisation,
  u::AbstractVector,
  paramcache
  )

  lhs = get_lhs(op)
  allocate_dcontribution(lhs,r)
end

function allocate_diagnostic_jacobian(
  op::RBOperator{O,<:NoHRContribution,B},
  r::Realisation,
  u::AbstractVector,
  paramcache
  ) where {O,B}

  lhs = get_lhs(op)
  A0 = allocate_jacobian(op.op,r,u,paramcache)
  A = contribution(get_domains(lhs)) do trian
    similar(A0)
  end
  Â = allocate_dcontribution(lhs,r)
  DiagnosticsContribution(A,Â.coeff,Â.hypred)
end

function allocate_diagnostic_jacobian(nlop::GenericParamNonlinearOperator,u)
  allocate_diagnostic_jacobian(nlop.op,nlop.μ,u,nlop.paramcache)
end

function diagnostic_residual!(
  b::DiagnosticsContribution,
  op::ROMOperator,
  r::Realisation,
  u::AbstractVector,
  paramcache
  )

  uh = EvaluationFunction(paramcache.trial,u)
  test = get_test(op)
  v = get_fe_basis(test)

  trian_res = get_domains_res(op)
  rhs = get_rhs(op)
  res = get_res(op)
  dc = res(r,uh,v)

  for strian in trian_res
    b_strian = b.fecache[strian]
    rhs_strian = get_interpolation(rhs[strian])
    vecdata = collect_cell_hr_vector(test,dc,strian,rhs_strian)
    assemble_hr_array_add!(b_strian,vecdata...)
  end

  diagnostic_interpolate!(b,rhs)
end

function diagnostic_residual!(
  b::DiagnosticsContribution,
  op::RBOperator{O,A,<:NoHRContribution},
  r::Realisation,
  u::AbstractVector,
  paramcache
  ) where {O,A}

  uh = EvaluationFunction(paramcache.trial,u)
  test = get_test(op)
  v = get_fe_basis(test)

  rhs = get_rhs(op)
  res = get_res(op)
  dc = res(r,uh,v)
  assem = get_param_assembler(op,r)

  for strian in get_domains(rhs)
    vecdata = collect_cell_vector_for_trian(test,dc,strian)
    assemble_vector_add!(b.fecache[strian],assem,vecdata)
    galerkin_projection!(b.coeff[strian],test,b.fecache[strian])
  end

  diagnostic_interpolate!(b,rhs)
end

function diagnostic_residual!(
  b::DiagnosticsContribution,
  op::RBOperator{O,A,<:AffineHRContribution},
  r::Realisation,
  u::AbstractVector,
  paramcache
  ) where {O,A}

  diagnostic_interpolate!(b,op.rhs)
end

function diagnostic_residual!(
  b::DiagnosticsContribution,
  op::RBOperator{O,A,<:RBFContribution},
  r::Realisation,
  u::AbstractVector,
  paramcache
  ) where {O,A}

  diagnostic_interpolate!(b,op.rhs,r)
end

function diagnostic_residual!(b,nlop::GenericParamNonlinearOperator,u)
  diagnostic_residual!(b,nlop.op,nlop.μ,u,nlop.paramcache)
end

function diagnostic_residual(nlop::NonlinearParamOperator,u)
  b = allocate_diagnostic_residual(nlop,u)
  diagnostic_residual!(b,nlop,u)
  b
end

function diagnostic_jacobian!(
  A::DiagnosticsContribution,
  op::ROMOperator,
  r::Realisation,
  u::AbstractVector,
  paramcache
  )

  uh = EvaluationFunction(paramcache.trial,u)
  trial = get_trial(op)
  du = get_trial_fe_basis(trial)
  test = get_test(op)
  v = get_fe_basis(test)

  trian_jac = get_domains_jac(op)
  lhs = get_lhs(op)
  jac = get_jac(op)
  dc = jac(r,uh,du,v)

  for strian in trian_jac
    A_strian = A.fecache[strian]
    lhs_strian = get_interpolation(lhs[strian])
    matdata = collect_cell_hr_matrix(trial,test,dc,strian,lhs_strian)
    assemble_hr_array_add!(A_strian,matdata...)
  end

  diagnostic_interpolate!(A,lhs)
end

function diagnostic_jacobian!(
  A::DiagnosticsContribution,
  op::RBOperator{O,<:NoHRContribution,B},
  r::Realisation,
  u::AbstractVector,
  paramcache
  ) where {O,B}

  uh = EvaluationFunction(paramcache.trial,u)
  trial = get_trial(op)
  du = get_trial_fe_basis(trial)
  test = get_test(op)
  v = get_fe_basis(test)

  lhs = get_lhs(op)
  jac = get_jac(op)
  dc = jac(r,uh,du,v)
  assem = get_param_assembler(op,r)

  for strian in get_domains(lhs)
    matdata = collect_cell_matrix_for_trian(trial,test,dc,strian)
    assemble_matrix_add!(A.fecache[strian],assem,matdata)
    galerkin_projection!(A.coeff[strian],test,A.fecache[strian],trial)
  end

  diagnostic_interpolate!(A,lhs)
end

function diagnostic_jacobian!(
  A::DiagnosticsContribution,
  op::RBOperator{O,<:AffineHRContribution,B},
  r::Realisation,
  u::AbstractVector,
  paramcache
  ) where {O,B}

  diagnostic_interpolate!(A,op.lhs)
end

function diagnostic_jacobian!(
  A::DiagnosticsContribution,
  op::RBOperator{O,<:RBFContribution,B},
  r::Realisation,
  u::AbstractVector,
  paramcache
  ) where {O,B}

  diagnostic_interpolate!(A,op.lhs,r)
end

function diagnostic_jacobian!(A,nlop::GenericParamNonlinearOperator,u)
  diagnostic_jacobian!(A,nlop.op,nlop.μ,u,nlop.paramcache)
end

function diagnostic_jacobian(nlop::NonlinearParamOperator,u)
  A = allocate_diagnostic_jacobian(nlop,u)
  diagnostic_jacobian!(A,nlop,u)
  A
end

function diagnostic_interpolate!(
  b::DiagnosticsContribution,
  a::AffineContribution
  )

  for (ât,ft,ct,ht) in zip(
    get_contributions(a),
    get_contributions(b.fecache),
    get_contributions(b.coeff),
    get_contributions(b.hypred)
    )

    interpolate!(ht,ct,ât,ft)
  end
end

function diagnostic_interpolate!(
  b::DiagnosticsContribution,
  a::AffineContribution,
  r::AbstractRealisation
  )

  for (ât,ct,ht) in zip(
    get_contributions(a),
    get_contributions(b.coeff),
    get_contributions(b.hypred)
    )

    interpolate!(ht,ct,ât,r)
  end
end

"""
    struct RBDiagnostics
      offline::Dict{String,Any}
      online::Dict{String,Any}
    end

Container for ROM diagnostics, each phase stored as a `Dict{String,Any}`.

Every dict always contains a `"tols"` key mapping to a `Vector{Float64}` of
tolerances sorted in decreasing order.  All other keys map to a `Vector` of
the same length, with one entry per tolerance.

**Offline** (structural) keys are derived by flattening the `offline_diagnostics`
named tuple:
- `"state dim"`, `"state factor"` — basis size and compression factor
- `"rhs dim"` — `Vector{Tuple}`, one `K`-tuple per tolerance (one integer per
  triangulation)
- `"lhs dim"` — same for the Jacobian contributions

**Online** keys:
- `"projection_error"` — `Vector{Float64}`
- `"hr_error_res"` — `Vector{Tuple}`, one `K`-tuple per tolerance
- `"hr_error_jac"` — `Vector{Tuple}`, one `K`-tuple per tolerance
"""
struct RBDiagnostics
  offline::Dict{String,Any}
  online::Dict{String,Any}
end

"""
    rom_diagnostics(dir,rbsolver,feop,args...;label=ONLINE_LABEL,kwargs...)
        -> RBDiagnostics

Scans every immediate sub-directory of `dir` whose name parses as a `Float64`
tolerance, loads the corresponding RB operator, and computes both offline
(structural) and online (accuracy) diagnostics using the snapshots stored in
`dir` under `label`.

Returns an [`RBDiagnostics`](@ref) object whose `offline` and `online` fields
are `Dict{String,Any}` sorted by decreasing tolerance (coarsest model first),
with all scalar fields flattened into named `Vector` entries.
"""
function rom_diagnostics(
  dir::String,
  rbsolver::RBSolver,
  feop::ParamOperator,
  args...;
  label=ONLINE_LABEL,
  kwargs...
  )

  s,jac,res = load_problem_snapshots(dir,rbsolver,feop,args...;label,kwargs...)

  offline_entries = NamedTuple[]
  online_entries = NamedTuple[]

  for name in sort(readdir(dir))
    subdir = joinpath(dir,name)
    isdir(subdir) || continue
    tol = tryparse(Float64,name)
    isnothing(tol) && continue

    rbop = try
      load_operator(subdir,feop)
    catch e
      @warn "Could not load operator from $subdir: $e"
      continue
    end

    push!(offline_entries,(tol=tol,diagnostics=offline_diagnostics(rbop)))

    proj_err = projection_error(rbsolver,rbop,s)
    err_res,err_jac = hr_error(rbsolver,rbop,res,jac,s)
    push!(online_entries,(tol=tol,diagnostics=(
      projection_error=proj_err,
      hr_error_res=err_res,
      hr_error_jac=err_jac,
    )))
  end

  sort!(offline_entries,by=e->e.tol,rev=true)
  sort!(online_entries,by=e->e.tol,rev=true)
  RBDiagnostics(_to_dict(offline_entries),_to_dict(online_entries))
end

function offline_diagnostics(op::ROMOperator)
  (
    state=projection_diagnostics(get_trial(op)),
    rhs=hr_diagnostics(get_rhs(op)),
    lhs=hr_diagnostics(get_lhs(op)),
  )
end

"""
    projection_diagnostics(r::RBSpace) -> NamedTuple

Returns `(dim=n,factor=Nₕ/n)` for the trial/test reduction.
"""
function projection_diagnostics(r::RBSpace)
  N,n = _projection_dims(get_reduced_subspace(r))
  (dim=n,factor=N./n)
end

function _projection_dims(a::Projection)
  (num_fe_dofs(a),num_reduced_dofs(a))
end

function _projection_dims(a::LocalProjection)
  N = num_fe_dofs(first(local_vals(a)))
  n = maximum(map(num_reduced_dofs,local_vals(a)))
  (N,n)
end

function _projection_dims(a::BlockProjection)
  N = zeros(Int,size(a))
  n = zeros(Int,size(a))
  for i in eachindex(a)
    Ni,ni = _projection_dims(a[i])
    N[i] = Ni
    n[i] = ni
  end
  (N,n)
end

"""
    hr_diagnostics(a::HRProjection) -> NamedTuple

Returns `(dim=n,)` for a single HR projection.
"""
function hr_diagnostics(a::HRProjection)
  n = num_reduced_dofs(a)
  (dim=n,)
end

function hr_diagnostics(a::LocalHRProjection)
  map(hr_diagnostics,local_vals(a))
end

function hr_diagnostics(a::BlockHRProjection)
  map(hr_diagnostics,a.array)
end

function hr_diagnostics(c::AffineContribution)
  Tuple(hr_diagnostics(v) for v in get_contributions(c))
end

hr_diagnostics(b::Bundle) = Bundle(hr_diagnostics(b.linear),hr_diagnostics(b.nonlinear))

"""
    projection_error(solver,op,s) -> Number

Average relative error committed by projecting the solution snapshots `s` onto
the RB trial space of `op`.
"""
function projection_error(
  solver::RBSolver,
  op::ROMOperator,
  s::AbstractSnapshots
  )

  c = CompressionStyle(get_state_reduction(solver))
  projection_error(c,op,s)
end

function projection_error(
  ::GlobalCompression,
  op::ROMOperator,
  s::AbstractSnapshots
  )

  μ = get_realisation(s)
  trial = get_trial(op)(μ)
  x = get_param_data(s)
  x̂ = project(trial,x)
  x̂ = inv_project(trial,x̂)
  i = get_dof_map(trial)
  ŝ = Snapshots(x̂,i,μ)
  compute_relative_error(trial,s,ŝ)
end

function projection_error(
  ::LocalCompression,
  op::ROMOperator,
  s::AbstractSnapshots
  )

  trial = get_trial(op)
  k, = get_clusters(trial)
  cs = cluster(s,k)

  map(cs) do s  
    μ = get_realisation(s)
    opμ = get_local(op,first(μ))
    projection_error(GlobalCompression(),opμ,s)
  end |> mean 
end

"""
    hr_error(solver,op,res,jac,μ) -> (Tuple,Tuple)

Compute per-triangulation hyper-reduction errors for residuals and Jacobians.

For each triangulation in the HR contributions:
- **Residuals**: the HR reconstruction `Ψ·Φrb·coeff` (in FE space) is compared
  with the full-order snapshot vector using the Euclidean norm.
- **Jacobians**: the HR reconstruction `Φrb·coeff` (in RB space) is compared
  with the Galerkin projection of the FOM Jacobian onto the RB subspace using
  the Frobenius norm; this equals the full-space Frobenius error when the RB
  bases are orthonormal.

Returns `(hr_error_res,hr_error_jac)` where each is a `Tuple` with one
`Float64` per triangulation (mean relative error over parameters).
"""
function hr_error(solver::RBSolver,op::ROMOperator,res,jac,s)
  c = CompressionStyle(get_state_reduction(solver))
  hr_error(c,solver,op,res,jac,s)
end

function hr_error(solver::RBSolver,op::RBOperator{O,A,<:Bundle},res,jac,s) where {O,A}
  res_lin,res_nlin = res
  jac_lin,jac_nlin = jac
  op_lin = get_linear_part(op)
  op_nlin = get_nonlinear_part(op)
  (err_res_lin,err_jac_lin) = hr_error(solver,op_lin,res_lin,jac_lin,s)
  (err_res_nlin,err_jac_nlin) = hr_error(solver,op_nlin,res_nlin,jac_nlin,s)
  return (err_res_lin,err_res_nlin),(err_jac_lin,err_jac_nlin)
end

function hr_error(::GlobalCompression,::RBSolver,op::ROMOperator,res,jac,s)
  μ = get_realisation(s)
  u = get_param_data(s)
  err_res = hr_error_res(op,res,μ,u)
  err_jac = hr_error_jac(op,jac,μ,u)
  return err_res,err_jac
end

function hr_error(::GlobalCompression,::RBSolver,op::ROMOperator{<:LinearParamEq},res,jac,s)
  μ = get_realisation(s)
  u = get_param_data(s) |> similar
  fill!(u,zero(eltype2(u)))
  err_res = hr_error_res(op,res,μ,u)
  err_jac = hr_error_jac(op,jac,μ,u)
  return err_res,err_jac
end

function hr_error(::LocalCompression,solver::RBSolver,op::ROMOperator,res,jac,s)
  μ = get_realisation(s)
  err_res,err_jac = map(enumerate(get_params(μ))) do (i,μi)
    opi = get_local(op,μi)
    si = select_snapshots(s,i)
    resi = select_snapshots(res,i)
    jaci = select_snapshots(jac,i)
    hr_error(GlobalCompression(),solver,opi,resi,jaci,si)
  end |> tuple_of_arrays
  return _mean(err_res),_mean(err_jac)
end

function hr_error_res(
  op::ROMOperator,
  res::ArrayContribution,
  μ::AbstractRealisation,
  u
  )

  test = get_test(op)
  rhs = get_rhs(op)
  nlop = parameterise(op,μ)
  red_res = diagnostic_residual(nlop,u)  

  err = ()
  for (res_t,a_t,fecache_t,hypred_t) in zip(
    get_contributions(res),
    get_contributions(rhs),
    get_contributions(red_res.fecache),
    get_contributions(red_res.hypred)
    )

    err = (err...,hr_error_res(test,res_t,a_t,fecache_t,hypred_t))
  end 
  
  return err
end

function hr_error_jac(
  op::ROMOperator,
  jac::ArrayContribution,
  μ::AbstractRealisation,
  u
  )

  test  = get_test(op)
  trial = get_trial(op)
  lhs = get_lhs(op)
  nlop = parameterise(op,μ)
  red_jac = diagnostic_jacobian(nlop,u)

  err = ()
  for (jac_t,a_t,fecache_t,hypred_t) in zip(
    get_contributions(jac),
    get_contributions(lhs),
    get_contributions(red_jac.fecache),
    get_contributions(red_jac.hypred)
    )

    err = (err...,hr_error_jac(trial,test,jac_t,a_t,fecache_t,hypred_t))
  end

  return err
end

function hr_error_res(test,res,a,fecache,hypred)
  check_interpolation(res,a,fecache)
  b̂ = get_basis(galerkin_projection(test,res))
  hrb̂ = get_all_data(hypred)
  compute_relative_error(b̂,hrb̂)
end

function hr_error_jac(trial,test,jac,a,fecache,hypred)
  check_interpolation(jac,a,fecache)
  Â = galerkin_projection(test,jac,trial)
  Â = get_basis(Â)
  hrÂ = get_all_data(hypred)
  compute_relative_error(Â,hrÂ)
end

function hr_error_res(
  test,
  res::BlockSnapshots,
  a::BlockHRProjection,
  fecache,
  hypred
  )

  error = zeros(size(res))
  for i in eachindex(res)
    error[i] = hr_error_res(test[i],res[i],a[i],_get(fecache,i),_get(hypred,i))
  end
  error
end

function hr_error_jac(
  trial,
  test,
  jac::BlockSnapshots,
  a::BlockHRProjection,
  fecache,
  hypred
  )
  
  error = zeros(size(jac))
  for i in axes(jac,1), j in axes(jac,2)
    error[i,j] = hr_error_jac(trial[j],test[i],jac[i,j],a[i,j],_get(fecache,i,j),_get(hypred,i,j))
  end
  error
end

function load_snapshots(dir,rbsolver,feop,args...;label="",kwargs...)
  try
    load_snapshots(dir;label)
  catch
    s = solution_snapshots(rbsolver,feop,args...;kwargs...)
    save(dir,s;label)
    s
  end
end

"""
    load_problem_snapshots(dir,rbsolver,feop,args...;nparams=:all,label=ONLINE_LABEL,kwargs...)
      -> (AbstractSnapshots,ArrayContribution,ArrayContribution)

Loads the solution snapshots (cached to `dir`) and computes the residual/Jacobian
`Contribution`s used for diagnostics on the fly (via [`residual_contribution`](@ref)/
[`jacobian_contribution`](@ref)), at the subset of parameters used to train the
residual/Jacobian hyper-reduction
"""
function load_problem_snapshots(
  dir,rbsolver,feop,args...;
  nparams=:all,label=ONLINE_LABEL,kwargs...
  )

  s = load_snapshots(dir,rbsolver,feop,args...;label,kwargs...)
  s = nparams == :all ? s : select_snapshots(s,1:nparams)
  try
    rbsolver = set_params(rbsolver;nparams=num_params(s))
  catch
    s = select_snapshots(s,1:1)
  end
  jac = jacobian_contribution(rbsolver,feop,s)
  res = residual_contribution(rbsolver,feop,s)
  return s,jac,res
end

"""
    residual_contribution(solver::RBSolver,op::ParamOperator,s::AbstractSnapshots) -> Contribution

Residual snapshots of `op` used for hyper-reduction, evaluated at the snapshots `s`,
one per residual triangulation
"""
function residual_contribution(solver::RBSolver,op::ParamOperator,s::AbstractSnapshots)
  sres = select_snapshots(s,res_params(solver))
  us_res = get_param_data(sres)
  r_res = get_realisation(sres)
  us = islinear(op) ? fill!(similar(us_res),zero(eltype(us_res))) : us_res

  trians = get_domains_res(op)
  resdata = _prepare_residual(op,r_res,us)
  contribution(trians) do trian
    _residual_for_trian!(resdata,op,trian)
  end
end

function residual_contribution(solver::RBSolver,op::LinearNonlinearParamOperator,s::AbstractSnapshots)
  sres = select_snapshots(s,res_params(solver))
  us_res = get_param_data(sres)
  r_res = get_realisation(sres)

  op_lin = get_linear_part(op)
  op_nlin = get_nonlinear_part(op)
  data_lin,data_nlin = _prepare_residual(op,r_res,us_res)

  trians_lin = get_domains_res(op_lin)
  trians_nlin = get_domains_res(op_nlin)
  res_lin = contribution(trians_lin) do trian
    _residual_for_trian!(data_lin,op_lin,trian)
  end
  res_nlin = contribution(trians_nlin) do trian
    _residual_for_trian!(data_nlin,op_nlin,trian)
  end
  Bundle(res_lin,res_nlin)
end

"""
    jacobian_contribution(solver::RBSolver,op::ParamOperator,s::AbstractSnapshots) -> Contribution

Jacobian snapshots of `op` used for hyper-reduction, evaluated at the snapshots `s`,
one per Jacobian triangulation
"""
function jacobian_contribution(solver::RBSolver,op::ParamOperator,s::AbstractSnapshots)
  sjac = select_snapshots(s,jac_params(solver))
  us_jac = get_param_data(sjac)
  r_jac = get_realisation(sjac)

  trians = get_domains_jac(op)
  jacdata = _prepare_jacobian(op,r_jac,us_jac)
  contribution(trians) do trian
    _jacobian_for_trian!(jacdata,op,trian)
  end
end

function jacobian_contribution(solver::RBSolver,op::LinearNonlinearParamOperator,s::AbstractSnapshots)
  sjac = select_snapshots(s,jac_params(solver))
  us_jac = get_param_data(sjac)
  r_jac = get_realisation(sjac)

  op_lin = get_linear_part(op)
  op_nlin = get_nonlinear_part(op)
  data_lin,data_nlin = _prepare_jacobian(op,r_jac,us_jac)

  trians_lin = get_domains_jac(op_lin)
  trians_nlin = get_domains_jac(op_nlin)
  jac_lin = contribution(trians_lin) do trian
    _jacobian_for_trian!(data_lin,op_lin,trian)
  end
  jac_nlin = contribution(trians_nlin) do trian
    _jacobian_for_trian!(data_nlin,op_nlin,trian)
  end
  Bundle(jac_lin,jac_nlin)
end

# utils

function check_interpolation(snaps,a::HRProjection,fecache)
  check_interpolation(snaps,get_interpolation(a),fecache)
end

function check_interpolation(snaps,interp::GreedyInterpolation,fecache)
  msg = "fecache mismatch at interpolation points"
  sdofs = get_at_domain(snaps,interp)
  @check isapprox(get_all_data(fecache),get_all_data(sdofs);rtol=1e-8) msg
  return true
end

function check_interpolation(snaps,interp::Interpolation,fecache)
  return true
end

function set_params(red::PODReduction;nparams::Int)
  PODReduction(red.red_style,red.norm_style,nparams)
end

function set_params(red::TTSVDReduction;nparams::Int)
  TTSVDReduction(red.red_style,red.norm_style,nparams)
end

function set_params(red::LocalReduction;kwargs...)
  LocalReduction(set_params(red.reduction;kwargs...),red.ncentroids)
end

function set_params(red::SupremizerReduction;kwargs...)
  SupremizerReduction(set_params(red.reduction;kwargs...),red.coupling,red.supr_tol)
end

function set_params(red::PetrovGalerkinReduction;kwargs...)
  PetrovGalerkinReduction(set_params(red.reduction;kwargs...),red.strategy)
end

function set_params(red::TrivialHyperReduction;nparams::Int)
  nparams == 1 && return red
  @notimplemented "Cannot set parameters for TrivialHyperReduction"
end

function set_params(red::DEIMHyperReduction;kwargs...)
  DEIMHyperReduction(set_params(red.reduction;kwargs...))
end

function set_params(red::SOPTHyperReduction;kwargs...)
  SOPTHyperReduction(set_params(red.reduction;kwargs...))
end

function set_params(red::RBFHyperReduction;kwargs...)
  RBFHyperReduction(set_params(red.reduction;kwargs...),red.strategy)
end

function set_params(rbsolver;kwargs...)
  fesolver = get_fe_solver(rbsolver)
  state_reduction = set_params(get_state_reduction(rbsolver);kwargs...)
  residual_reduction = set_params(get_residual_reduction(rbsolver);kwargs...)
  jacobian_reduction = set_params(get_jacobian_reduction(rbsolver);kwargs...)
  RBSolver(fesolver,state_reduction,residual_reduction,jacobian_reduction)
end

_get(x,i...) = x[i...]
_get(x::BlockParamArray,i...) = x.data[i...]

function _to_dict(a::AbstractVector{<:NamedTuple})
  d = Dict{String,Any}()
  isempty(a) && return d
  d["tols"] = map(x -> x.tol,a)
  _unpack!(d,"",map(x -> x.diagnostics,a))
  return d
end

_mean(vals::AbstractVector{<:Number}) = mean(vals)

function _mean(vals::AbstractVector{<:Tuple})
  N = length(first(vals))
  ntuple(i -> _mean(map(v -> v[i],vals)),Val{N}())
end

function _mean(vals::AbstractVector{<:AbstractArray})
  v0 = first(vals)
  map(i -> _mean(map(v -> v[i],vals)),eachindex(v0))
end

function _unpack!(d::Dict,prefix::String,vals::AbstractVector)
  isempty(vals) && return
  d[prefix] = vals
end

function _unpack!(d::Dict,prefix::String,vals::AbstractVector{<:NamedTuple})
  isempty(vals) && return
  for k in keys(first(vals))
    _unpack!(d,_key(prefix,string(k)),map(v -> v[k],vals))
  end
end

function _unpack!(d::Dict,prefix::String,vals::AbstractVector{<:Tuple{Vararg{NamedTuple}}})
  isempty(vals) && return
  v0 = first(vals)
  if isempty(v0)
    d[prefix] = vals
    return
  end
  for k in keys(first(v0))
    _unpack!(d,_key(prefix,string(k)),map(v -> Tuple(vt[k] for vt in v),vals))
  end
end

_key(prefix,key) = isempty(prefix) ? key : "$prefix $key"