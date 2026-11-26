function EmptyLSPGProjection(red::Reduction,s,trian,test::RBSpace)
  proj_basis = EmptyReducedProjection(test)
  interp = EmptyInterpolation(proj_basis)
  return HRProjection(red,proj_basis,interp)
end

function EmptyLSPGProjection(red::Reduction,s,trian,test::MultiFieldRBSpace)
  array = map(1:num_fields(test)) do I
    EmptyLSPGProjection(red,s,trian,test[i])
  end
  BlockHRProjection(array)
end

function EmptyLSPGProjection(red::Reduction,s,trian,trial::RBSpace,test::RBSpace)
  proj_basis = EmptyReducedProjection(trial,test)
  interp = EmptyInterpolation(proj_basis)
  return HRProjection(red,proj_basis,interp)
end

function EmptyLSPGProjection(red::Reduction,s,trian,trial::MultiFieldRBSpace,test::MultiFieldRBSpace)
  array = map(Iterators.product(1:num_fields(test),1:num_fields(trial))) do (i,j)
    EmptyLSPGProjection(red,s,trian,trial[j],test[i])
  end
  BlockHRProjection(array)
end

function LSPGProjection(red::Reduction,s,trian,test)
  basis = projection(get_reduction(red),s)
  interp = Interpolation(red,basis,trian,test)
  return HRProjection(red,basis,interp)
end

function LSPGProjection(red::Reduction,s,trian,trial,test)
  basis = projection(get_reduction(red),s)
  proj_basis = project(basis,trial)
  interp = Interpolation(red,basis,trian,trial,test)
  return HRProjection(red,proj_basis,interp)
end

function LSPGProjection(red::NoHyperReduction,s,trian,test)
  msg = """
    hypred_strategy=:none (exact, full online reassembly) is incompatible with
    LSPG: it relies on there being no fixed set of empirical modes to pair
    offline, which is the opposite of what the LSPG cross-contraction here
    needs. Use :deim, :sopt or :rbf instead.
  """
  @notimplemented msg
end

function LSPGProjection(red::NoHyperReduction,s,trian,trial,test)
  msg = """
    hypred_strategy=:none (exact, full online reassembly) is incompatible with
    LSPG: it relies on there being no fixed set of empirical modes to pair
    offline, which is the opposite of what the LSPG cross-contraction here
    needs. Use :deim, :sopt or :rbf instead.
  """
  @notimplemented msg
end

function LSPGProjection(red::AffineHyperReduction,s,trian,test)
  basis = projection(get_reduction(red),s)
  interp = Interpolation(red,basis,s)
  return HRProjection(red,basis,interp)
end

function LSPGProjection(red::AffineHyperReduction,s,trian,trial,test)
  basis = projection(get_reduction(red),s)
  interp = Interpolation(red,basis,s)
  return HRProjection(red,basis,interp)
end

function LSPGProjection(red::RBFHyperReduction,s,trian,test)
  basis = projection(get_reduction(red),s)
  interp = Interpolation(red,basis,s)
  return HRProjection(red,basis,interp)
end

function LSPGProjection(red::RBFHyperReduction,s,trian,trial,test)
  basis = projection(get_reduction(red),s)
  proj_basis = project(basis,trial)
  interp = Interpolation(red,basis,s)
  return HRProjection(red,proj_basis,interp)
end

function reduced_lspg_form(red::Reduction,s,trian,args...)
  isempty(s) && return EmptyLSPGProjection(red,s,trian,args...)
  LSPGProjection(red,s,trian,args...)
end

function lspg_space!(cache,red,op::ParamOperator,red_trial,red_test)
  contribution(get_domains_jac(op)) do trian
    jac = _jacobian_for_trian!(cache,op,trian)
    reduced_lspg_form(red,jac,trian,red_trial,red_test)
  end
end

function lspg_space(
  solver::RBSolver,
  op::ParamOperator,
  red_trial::RBSpace,
  red_test::RBSpace,
  s::AbstractSnapshots
  )

  jac_red = get_jacobian_reduction(solver)
  t = @timed begin
    jacdata = _prepare_jacobian(solver,op,s)
    red_jac = lspg_space!(jacdata,jac_red,op,red_trial,red_test)
  end
  set_jacobian_tracker!(solver,t)
  return red_jac
end

"""
    struct LSPGReducedProjection{P} <: Projection
      parent::P
      terms::Contribution
      offsets::Vector{Int}
    end

Offline-precomputed cross structure pairing an (unchanged) empirical
compression `parent` (an ordinary, un-paired per-domain `GenericHRProjection`/
`BlockHRProjection` Jacobian compression, kept around solely to compute its
own hyper-reduction coefficients online) against every other contribution
sharing its physical row space. `offsets` locates each trial field's reduced
dofs in the final, flat, `offsets[end]`-sized reduced quantity. Used in two
places, with `parent` of the *same* type in both (only `terms`'s entries
differ):

- jacobian-jacobian pairing ([`LSPGMatProjection`](@ref)): `terms` maps a
  domain `t` to a `Vector` of `(i,j,j′,M)` tuples (see [`lspg_jj_entries`](@ref)).
"""
struct LSPGReducedProjection{P} <: Projection
  parent::P
  terms::Contribution
  offsets::Vector{Int}
end

get_basis(a::LSPGReducedProjection) = a
CellData.get_domains(a::LSPGReducedProjection) = get_domains(a.terms)
Base.getindex(a::LSPGReducedProjection,t...) = a.terms[t...]
projection_eltype(a::LSPGReducedProjection) = projection_eltype(a.parent)
allocate_coefficient(a::LSPGReducedProjection) = allocate_coefficient(a.parent)
allocate_coefficient(a::LSPGReducedProjection,r::AbstractRealisation) = allocate_coefficient(a.parent,r)

const LSPGReducedMatProjection = LSPGReducedProjection{<:GenericHRProjection{<:HyperReduction,<:ReducedMatProjection}}
const BlockLSPGReducedMatProjection = LSPGReducedProjection{<:BlockHRProjection{<:HyperReduction,<:ReducedMatProjection}}
const AbstractLSPGReducedMatProjection = Union{LSPGReducedMatProjection,BlockLSPGReducedMatProjection}

const LSPGMatProjection = GenericHRProjection{<:HyperReduction,<:LSPGReducedProjection,<:Interpolation}

const LSPGMatContribution = AffineContribution{<:LSPGMatProjection}

projection_eltype(a::LSPGMatProjection) = projection_eltype(get_basis(a))
allocate_coefficient(a::LSPGMatProjection) = allocate_coefficient(get_basis(a))
allocate_coefficient(a::LSPGMatProjection,r::AbstractRealisation) = allocate_coefficient(get_basis(a),r)

function allocate_hyper_reduction(a::LSPGMatProjection)
  T = projection_eltype(a)
  R = last(get_basis(a).offsets)
  zeros(T,R,R)
end

function allocate_hyper_reduction(a::LSPGMatProjection,r::AbstractRealisation)
  parameterise(allocate_hyper_reduction(a),num_params(r))
end

"""
    pair_spaces(red_test::AffineContribution,trian,trial::RBSpace) -> HRProjection

Pairs the (unchanged) per-`trian` empirical Jacobian compression against every
other domain's (symmetry lets us restrict to `trian' ⩾ trian`), keeping the
original style/interpolation, swapping only the basis for the cross structure
described in [`LSPGReducedProjection`](@ref)
"""
function pair_spaces(red_test::AffineContribution,trian,trial::RBSpace)
  doms = get_domains(red_test)
  i0 = findfirst(x -> x === trian,doms)
  a = red_test[trian]
  terms = contribution(doms[i0:end]) do t
    b = red_test[t]
    lspg_jj_entries(a,b)
  end
  offsets = lspg_offsets(trial)
  basis = LSPGReducedProjection(a,terms,offsets)
  return HRProjection(get_style(a),basis,get_interpolation(a))
end

function lspg_jacobian(
  solver::RBSolver,
  op::ParamOperator,
  red_trial::RBSpace,
  red_test::AffineContribution,
  s::AbstractSnapshots
  )

  t = @timed begin
    red_jac = contribution(get_domains(red_test)) do trian
      pair_spaces(red_test,trian,red_trial)
    end
  end
  update_jacobian_tracker!(solver,t)
  return red_jac
end

function FESpaces.interpolate!(
  hypred::AbstractArray,
  coeff::ArrayContribution,
  a::LSPGMatContribution,
  b::ArrayContribution
  )

  @check length(coeff) == length(a) == length(b)
  for (aval,bval,cval) in zip(get_contributions(a),get_contributions(b),get_contributions(coeff))
    lspg_compute_coeff!(cval,get_basis(aval).parent,bval)
  end
  return lspg_jac_assemble!(hypred,coeff,a)
end

function FESpaces.interpolate!(
  hypred::AbstractArray,
  coeff::ArrayContribution,
  a::LSPGMatContribution,
  r::AbstractRealisation
  )

  @check length(coeff) == length(a)
  for (aval,cval) in zip(get_contributions(a),get_contributions(coeff))
    lspg_compute_coeff!(cval,get_basis(aval).parent,r)
  end
  return lspg_jac_assemble!(hypred,coeff,a)
end

function pair_residual(a_jac,res_terms::AffineContribution)
  terms = contribution(get_domains(res_terms)) do tr
    lspg_jr_entries(a_jac,res_terms[tr])
  end
  return terms
end

"""
    struct LSPGVecContribution{A,B}
      res_terms::A
      jac_cross::B
    end

Hyper-reduced LSPG residual: `res_terms` are the ordinary (per residual
contribution) empirical compressions, `jac_cross` pairs every jacobian
contribution's (unchanged) empirical compression against all of `res_terms`
"""
struct LSPGVecContribution{A,B}
  res_terms::A
  jac_cross::B
end

function lspg_residual(
  solver::RBSolver,
  op::ParamOperator,
  red_trial::RBSpace,
  red_test::RBSpace,
  lspg_test::AffineContribution,
  s::AbstractSnapshots
  )

  res_red = get_residual_reduction(solver)
  offsets = lspg_offsets(red_trial)
  t = @timed begin
    resdata = _prepare_residual(solver,op,s)
    res_terms = contribution(get_domains_res(op)) do trian
      res = _residual_for_trian!(resdata,op,trian)
      reduced_lspg_form(res_red,res,trian,red_test)
    end
    jac_cross = contribution(get_domains(lspg_test)) do trian
      a = lspg_test[trian]
      terms = pair_residual(a,res_terms)
      basis = LSPGReducedProjection(a,terms,offsets)
      HRProjection(get_style(a),basis,get_interpolation(a))
    end
  end
  red_res = LSPGVecContribution(res_terms,jac_cross)
  set_residual_tracker!(solver,t)
  return red_res
end

function reduced_weak_form(
  solver::RBSolver{<:Any,<:Any,<:LSPGReduction},
  op::ParamOperator,
  red_trial::RBSpace,
  red_test::RBSpace,
  s::AbstractSnapshots
  )

  lspg_test = lspg_space(solver,op,red_trial,red_test,s)
  red_jac = lspg_jacobian(solver,op,red_trial,lspg_test,s)
  red_res = lspg_residual(solver,op,red_trial,red_test,lspg_test,s)
  return red_jac,red_res
end

struct LSPGResidualCache{A,B}
  res::A
  jac::B
end

Base.fill!(a::LSPGResidualCache,v::Number) = (fill!(a.res,v);fill!(a.jac,v);a)
Base.copy(a::LSPGResidualCache) = LSPGResidualCache(copy(a.res),copy(a.jac))
Base.similar(a::LSPGResidualCache) = LSPGResidualCache(similar(a.res),similar(a.jac))
Base.copyto!(a::LSPGResidualCache,b::LSPGResidualCache) = (copyto!(a.res,b.res);copyto!(a.jac,b.jac);a)

function allocate_coefficient(a::LSPGVecContribution,r::AbstractRealisation)
  LSPGResidualCache(allocate_coefficient(a.res_terms,r),allocate_coefficient(a.jac_cross,r))
end

function allocate_hyper_reduction(a::LSPGVecContribution,r::AbstractRealisation)
  a0 = first(get_contributions(a.jac_cross))
  R = last(get_basis(a0).offsets)
  T = projection_eltype(a0)
  parameterise(zeros(T,R),num_params(r))
end

function lspg_res_combine!(hypred,M::AbstractMatrix,cj,cr,roff::Int,rj::Int)
  Hd = get_all_data(hypred)
  Cjd = get_all_data(cj)
  Crd = get_all_data(cr)
  mj,n = size(Cjd)
  mr = size(Crd,1)
  Mr = reshape(M,rj,mj,mr)
  @inbounds @views for k in 1:n
    for q in 1:mr, p in 1:mj
      w = Cjd[p,k]*Crd[q,k]
      Hd[roff+1:roff+rj,k] .+= Mr[:,p,q] .* w
    end
  end
  return hypred
end

# solve

"""
    struct LSPGSolver{A<:NonlinearSolver} <: NonlinearSolver
      solver::A
    end

Solver of a [`SpaceTimeParamOperator`](@ref), given the time-marching scheme `solver`
and the initial conditions `us0`
"""
struct LSPGSolver{A<:NonlinearSolver} <: NonlinearSolver
  solver::A
end

function LSPGSolver(solver::RBSolver)
  LSPGSolver(get_reduced_solver(solver))
end

function Algebra.solve!(
  x̂::AbstractVector,
  solver::LSPGSolver,
  nlop::NonlinearParamOperator,
  syscache
  )

  _lspg_solve!(x̂,solver,nlop,syscache)
end

function _lspg_solve!(
  x::AbstractVector,
  s::LSPGSolver,
  op::NonlinearParamOperator,
  cache::SystemCache
  )

  fill!(x,zero(eltype(x)))
  @unpack A,b = cache
  jacobian_residual!(A,b,op,x)
  rmul!(b,-1)
  solve!(x,s.solver,A,b)
  cache
end

function _lspg_solve!(
  x::AbstractVector,
  s::LSPGSolver,
  op::NonlinearParamOperator,
  cache::Nothing
  )

  cache = allocate_systemcache(op,x)
  _lspg_solve!(x,s,op,cache)
end

# compat

function project(a::Projection,r::RBSpace,args...)
  proj_basis = galerkin_projection(get_recast_basis(a),get_basis(r),args...)
  return ReducedProjection(proj_basis)
end

function project(a::BlockProjection,r::MultiFieldRBSpace,args...)
  @check size(a,2) == num_fields(r)
  block_cache = Matrix{Projection}(undef,size(a))
  for i in axes(a,1), j in axes(a,2)
    block_cache[i,j] = project(a[i,j],r[j],args...)
  end
  return BlockProjection(block_cache)
end

# utils

# offline: pairwise cross-gram tensors between every pair of contributions
# sharing the same physical row space

lspg_offsets(trial::RBSpace) = [0,num_reduced_dofs(trial)]

function lspg_offsets(trial::MultiFieldRBSpace)
  o = zeros(Int,num_fields(trial)+1)
  for j in 1:num_fields(trial)
    o[j+1] = o[j] + num_reduced_dofs(trial[j])
  end
  o
end

function lspg_cross(x::AbstractArray{T,3},y::AbstractArray{S,3}) where {T,S}
  _,r,m = size(x)
  _,r2,m2 = size(y)
  @check r == r2
  TS = promote_type(T,S)
  out = zeros(TS,r,r,m,m2)
  @inbounds @views for q in 1:m2, p in 1:m
    mul!(out[:,:,p,q],x[:,:,p]',y[:,:,q])
  end
  reshape(out,r*r,m*m2)
end

function lspg_cross(x::AbstractArray{T,3},y::AbstractMatrix{S}) where {T,S}
  _,r,m = size(x)
  _,m2 = size(y)
  TS = promote_type(T,S)
  out = zeros(TS,r,m,m2)
  @inbounds @views for q in 1:m2, p in 1:m
    mul!(out[:,p,q],x[:,:,p]',y[:,q])
  end
  reshape(out,r,m*m2)
end

function lspg_cross(a::Projection,b::Projection)
  lspg_cross(get_basis(a),get_basis(b))
end

# jacobian-jacobian cross entries: (i,j,j′,M), i = shared physical row id
# (test "equation"), j,j′ = trial field ids, M = (rⱼ*rⱼ′, mᵢⱼ*mᵢⱼ′)

empty_jj_entries() = Tuple{Int,Int,Int,Matrix}[]

function lspg_jj_entries(a::GenericHRProjection,b::GenericHRProjection)
  (isnull(a) || isnull(b)) && return empty_jj_entries()
  M = lspg_cross(a,b)
  return [(1,1,1,M)]
end

function lspg_jj_entries(a::BlockHRProjection,b::BlockHRProjection)
  ni,nj = size(a)
  entries = empty_jj_entries()
  for i in 1:ni, j in 1:nj, jp in 1:nj
    aij,bip = a[i,j],b[i,jp]
    (isnull(aij) || isnull(bip)) && continue
    M = lspg_cross(aij,bip)
    push!(entries,(i,j,jp,M))
  end
  return entries
end

# jacobian-residual cross entries: (i,j,M), i = shared physical row id,
# j = jacobian's trial field id, M = (rⱼ, mᵢⱼ*mᵢres)

empty_jr_entries() = Tuple{Int,Int,Matrix}[]

function lspg_jr_entries(a::GenericHRProjection,b::GenericHRProjection)
  (isnull(a) || isnull(b)) && return empty_jr_entries()
  M = lspg_cross(a,b)
  return [(1,1,M)]
end

function lspg_jr_entries(a::BlockHRProjection,b::BlockHRProjection)
  ni,nj = size(a)
  @check size(b,1) == ni
  entries = empty_jr_entries()
  for i in 1:ni, j in 1:nj
    aij,bi = a[i,j],b[i]
    (isnull(aij) || isnull(bi)) && continue
    M = lspg_cross(aij,bi)
    push!(entries,(i,j,M))
  end
  return entries
end

lspg_compute_coeff!(coeff,a::GenericHRProjection,x) = interpolate!(coeff,get_interpolation(a),x)

function lspg_compute_coeff!(coeff,a::BlockHRProjection,x)
  for k in eachindex(a)
    interpolate!(coeff[k],get_interpolation(a.array[k]),x[k])
  end
  return coeff
end

function lspg_compute_coeff_mixed!(coeff,a::GenericHRProjection,x,r)
  if isa(get_interpolation(a),GreedyInterpolation)
    interpolate!(coeff,get_interpolation(a),x)
  else
    interpolate!(coeff,get_interpolation(a),r)
  end
  return coeff
end

function lspg_compute_coeff_mixed!(coeff,a::BlockHRProjection,x,r)
  for k in eachindex(a)
    lspg_compute_coeff_mixed!(coeff[k],a.array[k],x[k],r)
  end
  return coeff
end

lspg_coeff_block(c::AbstractParamVector,i...) = c
lspg_coeff_block(c::AbstractArray,i...) = c[i...]

function lspg_jac_combine!(
  hypred,M::AbstractMatrix,ci,cj,diag::Bool,
  roff::Int,rj::Int,coff::Int,rjp::Int
  )

  Hd = get_all_data(hypred)
  Cid = get_all_data(ci)
  Cjd = get_all_data(cj)
  mi,n = size(Cid)
  mj = size(Cjd,1)
  Mr = reshape(M,rj,rjp,mi,mj)
  @inbounds @views for k in 1:n
    for q in 1:mj, p in 1:mi
      w = Cid[p,k]*Cjd[q,k]
      Hd[roff+1:roff+rj,coff+1:coff+rjp,k] .+= Mr[:,:,p,q] .* w
      if !diag
        Hd[coff+1:coff+rjp,roff+1:roff+rj,k] .+= transpose(Mr[:,:,p,q]) .* w
      end
    end
  end
  return hypred
end

function lspg_jac_assemble!(hypred::AbstractArray,coeff::ArrayContribution,a::LSPGMatContribution)
  fill!(hypred,zero(eltype(hypred)))
  domains = get_domains(a)
  for ti in domains
    ai = a[ti]
    basisi = get_basis(ai)
    ci = coeff[ti]
    offs = basisi.offsets
    for tj in get_domains(basisi.terms)
      entries = basisi.terms[tj]
      cj = coeff[tj]
      diag = ti === tj
      for (i,j,jp,M) in entries
        cij = lspg_coeff_block(ci,i,j)
        cjp = lspg_coeff_block(cj,i,jp)
        roff,rj = offs[j],offs[j+1]-offs[j]
        coff,rjp = offs[jp],offs[jp+1]-offs[jp]
        lspg_jac_combine!(hypred,M,cij,cjp,diag,roff,rj,coff,rjp)
      end
    end
  end
  return hypred
end