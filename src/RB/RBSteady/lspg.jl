"""
LSPG (least-squares Petrov-Galerkin) hyper-reduction.

The LSPG test basis for a given (integration domain) contribution `i` to the
Jacobian is `Ψᵢ = Pᵢ⁻¹ Jᵢ Φ`, built directly from the *same* empirical
(DEIM/SOPT) compression of `Jᵢ` that an ordinary Galerkin hyper-reduction would
compute on its own (same basis, same interpolation, same cell/dof-gathering
pass). Since every reduced quantity built from this test space is therefore
bilinear in the (ordinary, unchanged) empirical-interpolation coefficients of
the various Jacobian/residual contributions, it suffices to

1. compress every Jacobian/residual contribution exactly as in the Galerkin
   case (`lspg_space`, `reduced_lspg_residual_form`);
2. offline, precompute small cross-gram tensors between every pair of
   contributions sharing the same physical row space (`lspg_cross_entries`);
3. online, compute every contribution's own coefficient exactly as before,
   and combine them pairwise through the precomputed cross tensors
   (`FESpaces.interpolate!` overloads below, and the custom `residual!`).
"""

# low level kernels

"""
    galerkin_projection(a::AbstractParamMatrix,basis_right::AbstractMatrix) -> AbstractArray

Column (trial) projection of a mode-indexed empirical matrix family `a`, leaving
the row (physical, test) space untouched: `proj_basis[:,:,i] = a[i] * basis_right`
"""
function galerkin_projection(
  a::AbstractParamMatrix{T},
  basis_right::AbstractMatrix{S}
  ) where {T,S}

  TS = promote_type(T,S)
  nleft = innersize(a,1)
  n = param_length(a)
  nright = size(basis_right,2)
  proj_basis = zeros(TS,nleft,nright,n)
  @inbounds @views for i = 1:n
    mul!(proj_basis[:,:,i],param_getindex(a,i),basis_right)
  end
  return proj_basis
end

Base.eltype(::Type{<:GenericProjection{A}}) where A = eltype(A)

"""
    project(a::Projection,trial::RBSpace) -> ReducedProjection

Projects the trial (column) space of the empirical basis `a` onto `trial`,
leaving the row space untouched (unlike [`galerkin_projection`](@ref), which
also projects the row space onto a test basis)
"""
function project(a::Projection,trial::RBSpace)
  proj_basis = galerkin_projection(get_recast_basis(a),get_basis(trial))
  return ReducedProjection(proj_basis)
end

function project(a::BlockProjection,trial::MultiFieldRBSpace)
  @check size(a,2) == num_fields(trial)
  block_cache = Matrix{Projection}(undef,size(a))
  for i in axes(a,1), j in axes(a,2)
    block_cache[i,j] = project(a[i,j],trial[j])
  end
  return BlockProjection(block_cache)
end

# generalize the HRProjection constructor to any Projection-valued basis (not
# necessarily a ReducedProjection), and allow passing the style first

function HRProjection(basis::Projection,style::HyperReduction,interp::Interpolation)
  GenericHRProjection(style,basis,interp)
end

function HRProjection(style::HyperReduction,basis::Projection,interp::Interpolation)
  GenericHRProjection(style,basis,interp)
end

# per-trian jacobian empirical compression, pre-paired (Jᵢ Φ, unreduced on the
# test/row side)

function EmptyLSPGProjection(red::Reduction,s,trian,trial::RBSpace,test::RBSpace)
  T = get_dof_value_type(test)
  nrows = num_fe_dofs(test)
  ncols = num_reduced_dofs(trial)
  proj_basis = ReducedProjection(zeros(T,nrows,ncols,1))
  interp = EmptyInterpolation(proj_basis)
  return HRProjection(proj_basis,red,interp)
end

function EmptyLSPGProjection(red::Reduction,s,trian,trial::MultiFieldRBSpace,test::MultiFieldRBSpace)
  array = [EmptyLSPGProjection(red,s,trian,trial[j],test[i]) for i in 1:num_fields(test), j in 1:num_fields(trial)]
  BlockHRProjection(array)
end

function LSPGProjection(red::Reduction,s,trian,trial,test)
  basis = projection(get_reduction(red),s)
  proj_basis = project(basis,trial)
  interp = Interpolation(red,basis,trian,trial,test)
  return HRProjection(proj_basis,red,interp)
end

function LSPGProjection(red::NoHyperReduction,s,trian,trial,test)
  error("""
    hypred_strategy=:none (exact, full online reassembly) is incompatible with
    LSPG: it relies on there being no fixed set of empirical modes to pair
    offline, which is the opposite of what the LSPG cross-contraction here
    needs. Use :deim, :sopt or :rbf instead.
    """)
end

function LSPGProjection(red::AffineHyperReduction,s,trian,trial,test)
  basis = GalerkinProjectable(s)
  proj_basis = project(basis,trial)
  interp = EmptyInterpolation(basis)
  return HRProjection(proj_basis,red,interp)
end

function LSPGProjection(red::RBFHyperReduction,s,trian,trial,test)
  basis = projection(get_reduction(red),s)
  proj_basis = project(basis,trial)
  interp = Interpolation(red,basis,s)
  return HRProjection(proj_basis,red,interp)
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

# offline: pairwise cross-gram tensors between every pair of contributions
# sharing the same physical row space

lspg_isnull(a::GenericHRProjection) = isnull(get_basis(a))
lspg_isnull(a::BlockHRProjection) = all(isnull,map(get_basis,a.array))

lspg_offsets(trial::RBSpace) = [0,num_reduced_dofs(trial)]

function lspg_offsets(trial::MultiFieldRBSpace)
  rs = [num_reduced_dofs(trial[j]) for j in 1:num_fields(trial)]
  cumsum([0;rs])
end

function lspg_cross_mat(x::AbstractArray{T,3},y::AbstractArray{S,3}) where {T,S}
  n,r,m = size(x)
  _,r2,m2 = size(y)
  @check r == r2
  TS = promote_type(T,S)
  out = zeros(TS,r,r,m,m2)
  @inbounds for q in 1:m2, p in 1:m
    @views mul!(out[:,:,p,q],x[:,:,p]',y[:,:,q])
  end
  reshape(out,r*r,m*m2)
end

function lspg_cross_vec(x::AbstractArray{T,3},y::AbstractMatrix{S}) where {T,S}
  n,r,m = size(x)
  _,m2 = size(y)
  TS = promote_type(T,S)
  out = zeros(TS,r,m,m2)
  @inbounds for q in 1:m2, p in 1:m
    @views mul!(out[:,p,q],x[:,:,p]',y[:,q])
  end
  reshape(out,r,m*m2)
end

# jacobian-jacobian cross entries: (i,j,j′,M), i = shared physical row id
# (test "equation"), j,j′ = trial field ids, M = (rⱼ*rⱼ′, mᵢⱼ*mᵢⱼ′)

function lspg_jj_entries(a::GenericHRProjection,b::GenericHRProjection,trial::RBSpace)
  (lspg_isnull(a) || lspg_isnull(b)) && return Tuple{Int,Int,Int,Matrix}[]
  M = lspg_cross_mat(get_basis(get_basis(a)),get_basis(get_basis(b)))
  return [(1,1,1,M)]
end

function lspg_jj_entries(a::BlockHRProjection,b::BlockHRProjection,trial::MultiFieldRBSpace)
  ni,nj = size(a)
  entries = Tuple{Int,Int,Int,Matrix}[]
  for i in 1:ni, j in 1:nj, jp in 1:nj
    aij,bip = a[i,j],b[i,jp]
    (lspg_isnull(aij) || lspg_isnull(bip)) && continue
    M = lspg_cross_mat(get_basis(get_basis(aij)),get_basis(get_basis(bip)))
    push!(entries,(i,j,jp,M))
  end
  return entries
end

"""
    struct LSPGReducedProjection{P} <: Projection
      parent::P
      terms::Contribution
      offsets::Vector{Int}
    end

Offline-precomputed cross structure pairing the (unchanged) empirical Jacobian
compression `parent` (an ordinary `GenericHRProjection`/`BlockHRProjection`,
kept around solely to compute its own hyper-reduction coefficients online)
against every other contribution sharing its physical row space. `terms` maps
a domain `t` to a `Vector` of `(i,j,j′,M)` tuples (see [`lspg_jj_entries`](@ref)).
`offsets` locates each trial field's reduced dofs in the final, flat,
`offsets[end] × offsets[end]`-shaped reduced Jacobian.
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

const LSPGJacProjection = GenericHRProjection{<:HyperReduction,<:LSPGReducedProjection,<:Interpolation}

projection_eltype(a::LSPGJacProjection) = projection_eltype(get_basis(a))
allocate_coefficient(a::LSPGJacProjection) = allocate_coefficient(get_basis(a))
allocate_coefficient(a::LSPGJacProjection,r::AbstractRealisation) = allocate_coefficient(get_basis(a),r)

function allocate_hyper_reduction(a::LSPGJacProjection)
  T = projection_eltype(a)
  R = last(get_basis(a).offsets)
  zeros(T,R,R)
end

function allocate_hyper_reduction(a::LSPGJacProjection,r::AbstractRealisation)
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
    lspg_jj_entries(a,b,trial)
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

# per-trian coefficient computation (reused as-is by both the jacobian
# combination below and the custom residual! evaluation): one cell/dof
# gathering pass per contribution, exactly as in the ordinary Galerkin case

lspg_needs_cells(::GreedyInterpolation) = true
lspg_needs_cells(::Interpolation) = false

lspg_compute_coeff!(coeff,a::GenericHRProjection,x) = interpolate!(coeff,get_interpolation(a),x)

function lspg_compute_coeff!(coeff,a::BlockHRProjection,x)
  for k in eachindex(a)
    interpolate!(coeff[k],get_interpolation(a.array[k]),x[k])
  end
  return coeff
end

# same as above, but used where a contribution's interpolation may need the
# realisation `r` instead of gathered cell data `x` (e.g. :rbf, or a trivially
# null/empty block): decided per leaf GenericHRProjection, never at the
# (possibly mixed) BlockHRProjection level

function lspg_compute_coeff_mixed!(coeff,a::GenericHRProjection,x,r)
  if lspg_needs_cells(get_interpolation(a))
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

lspg_coeff_block(c::AbstractParamVector,i,j) = c
lspg_coeff_block(c::AbstractArray,i,j) = c[i,j]
lspg_coeff_block1(c::AbstractParamVector,i) = c
lspg_coeff_block1(c::AbstractArray,i) = c[i]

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
  @inbounds for k in 1:n
    for q in 1:mj, p in 1:mi
      w = Cid[p,k]*Cjd[q,k]
      @views Hd[roff+1:roff+rj,coff+1:coff+rjp,k] .+= Mr[:,:,p,q] .* w
      if !diag
        @views Hd[coff+1:coff+rjp,roff+1:roff+rj,k] .+= transpose(Mr[:,:,p,q]) .* w
      end
    end
  end
  return hypred
end

function lspg_jac_assemble!(hypred::AbstractArray,coeff::ArrayContribution,a::AffineContribution{<:LSPGJacProjection})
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

function FESpaces.interpolate!(
  hypred::AbstractArray,
  coeff::ArrayContribution,
  a::AffineContribution{<:LSPGJacProjection},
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
  a::AffineContribution{<:LSPGJacProjection},
  r::AbstractRealisation
  )

  @check length(coeff) == length(a)
  for (aval,cval) in zip(get_contributions(a),get_contributions(coeff))
    lspg_compute_coeff!(cval,get_basis(aval).parent,r)
  end
  return lspg_jac_assemble!(hypred,coeff,a)
end

# residual: raw (unreduced, undotted) empirical compression per residual
# contribution, paired against every jacobian contribution

function EmptyLSPGResidualProjection(red::Reduction,s,trian,test::RBSpace)
  T = get_dof_value_type(test)
  nrows = num_fe_dofs(test)
  proj_basis = GenericProjection(zeros(T,nrows,1))
  interp = EmptyInterpolation(proj_basis)
  return HRProjection(proj_basis,red,interp)
end

function EmptyLSPGResidualProjection(red::Reduction,s,trian,test::MultiFieldRBSpace)
  array = [EmptyLSPGResidualProjection(red,s,trian,test[i]) for i in 1:num_fields(test)]
  BlockHRProjection(array)
end

function LSPGResidualProjection(red::Reduction,s,trian,test)
  basis = projection(get_reduction(red),s)
  interp = Interpolation(red,basis,trian,test)
  return HRProjection(basis,red,interp)
end

function LSPGResidualProjection(red::NoHyperReduction,s,trian,test)
  msg = """
    hypred_strategy=:none (exact, full online reassembly) is incompatible with
    LSPG: it relies on there being no fixed set of empirical modes to pair
    offline, which is the opposite of what the LSPG cross-contraction here
    needs. Use :deim, :sopt or :rbf instead.
  """
  @notimplemented msg
end

function LSPGResidualProjection(red::RBFHyperReduction,s,trian,test)
  basis = projection(get_reduction(red),s)
  interp = Interpolation(red,basis,s)
  return HRProjection(basis,red,interp)
end

function reduced_lspg_residual_form(red::Reduction,s,trian,test)
  isempty(s) && return EmptyLSPGResidualProjection(red,s,trian,test)
  LSPGResidualProjection(red,s,trian,test)
end

# jacobian-residual cross entries: (i,j,M), i = shared physical row id,
# j = jacobian's trial field id, M = (rⱼ, mᵢⱼ*mᵢres)

function lspg_jr_entries(a::GenericHRProjection,b::GenericHRProjection)
  (lspg_isnull(a) || lspg_isnull(b)) && return Tuple{Int,Int,Matrix}[]
  M = lspg_cross_vec(get_basis(get_basis(a)),get_basis(get_basis(b)))
  return [(1,1,M)]
end

function lspg_jr_entries(a::BlockHRProjection,b::BlockHRProjection)
  ni,nj = size(a)
  @check size(b,1) == ni
  entries = Tuple{Int,Int,Matrix}[]
  for i in 1:ni, j in 1:nj
    aij,bi = a[i,j],b[i]
    (lspg_isnull(aij) || lspg_isnull(bi)) && continue
    M = lspg_cross_vec(get_basis(get_basis(aij)),get_basis(get_basis(bi)))
    push!(entries,(i,j,M))
  end
  return entries
end

"""
    struct LSPGResidualReducedProjection{P} <: Projection
      parent::P
      terms::Contribution
      offsets::Vector{Int}
    end

Analogous to [`LSPGReducedProjection`](@ref), pairing a jacobian contribution's
(unchanged) empirical compression `parent` against every residual contribution
"""
struct LSPGResidualReducedProjection{P} <: Projection
  parent::P
  terms::Contribution
  offsets::Vector{Int}
end

get_basis(a::LSPGResidualReducedProjection) = a
CellData.get_domains(a::LSPGResidualReducedProjection) = get_domains(a.terms)
Base.getindex(a::LSPGResidualReducedProjection,t...) = a.terms[t...]
projection_eltype(a::LSPGResidualReducedProjection) = projection_eltype(a.parent)
allocate_coefficient(a::LSPGResidualReducedProjection) = allocate_coefficient(a.parent)
allocate_coefficient(a::LSPGResidualReducedProjection,r::AbstractRealisation) = allocate_coefficient(a.parent,r)

const LSPGResProjection = GenericHRProjection{<:HyperReduction,<:LSPGResidualReducedProjection,<:Interpolation}

projection_eltype(a::LSPGResProjection) = projection_eltype(get_basis(a))
allocate_coefficient(a::LSPGResProjection) = allocate_coefficient(get_basis(a))
allocate_coefficient(a::LSPGResProjection,r::AbstractRealisation) = allocate_coefficient(get_basis(a),r)

function pair_residual(a_jac,res_terms::AffineContribution)
  terms = contribution(get_domains(res_terms)) do tr
    lspg_jr_entries(a_jac,res_terms[tr])
  end
  return terms
end

"""
    struct LSPGResidualContribution{A,B}
      res_terms::A
      jac_cross::B
    end

Hyper-reduced LSPG residual: `res_terms` are the ordinary (per residual
contribution) empirical compressions, `jac_cross` pairs every jacobian
contribution's (unchanged) empirical compression against all of `res_terms`
"""
struct LSPGResidualContribution{A,B}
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
  t = @timed begin
    resdata = _prepare_residual(solver,op,s)
    res_terms = contribution(get_domains_res(op)) do trian
      res = _residual_for_trian!(resdata,op,trian)
      reduced_lspg_residual_form(res_red,res,trian,red_test)
    end
    offsets = lspg_offsets(red_trial)
    jac_cross = contribution(get_domains(lspg_test)) do trian
      a = lspg_test[trian]
      terms = pair_residual(a,res_terms)
      basis = LSPGResidualReducedProjection(a,terms,offsets)
      HRProjection(get_style(a),basis,get_interpolation(a))
    end
  end
  red_res = LSPGResidualContribution(res_terms,jac_cross)
  set_residual_tracker!(solver,t)
  return red_res
end

struct LSPGResidualCache{A,B}
  res::A
  jac::B
end

Base.fill!(a::LSPGResidualCache,v::Number) = (fill!(a.res,v);fill!(a.jac,v);a)
Base.copy(a::LSPGResidualCache) = LSPGResidualCache(copy(a.res),copy(a.jac))
Base.similar(a::LSPGResidualCache) = LSPGResidualCache(similar(a.res),similar(a.jac))
Base.copyto!(a::LSPGResidualCache,b::LSPGResidualCache) = (copyto!(a.res,b.res);copyto!(a.jac,b.jac);a)

function allocate_coefficient(a::LSPGResidualContribution,r::AbstractRealisation)
  LSPGResidualCache(allocate_coefficient(a.res_terms,r),allocate_coefficient(a.jac_cross,r))
end

function allocate_hyper_reduction(a::LSPGResidualContribution,r::AbstractRealisation)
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
  @inbounds for k in 1:n
    for q in 1:mr, p in 1:mj
      w = Cjd[p,k]*Crd[q,k]
      @views Hd[roff+1:roff+rj,k] .+= Mr[:,p,q] .* w
    end
  end
  return hypred
end

function Algebra.residual!(
  b::HRParamArray,
  op::RBOperator{O,A,<:LSPGResidualContribution} where A,
  r::Realisation,
  u::AbstractVector,
  paramcache
  ) where O

  fill!(b,zero(eltype(b)))

  uh = EvaluationFunction(paramcache.trial,u)
  trial = get_trial(op)
  du = get_trial_fe_basis(trial)
  test = get_test(op)
  v = get_fe_basis(test)

  rhs = get_rhs(op)
  res_terms = rhs.res_terms
  jac_cross = rhs.jac_cross

  res_fecache,jac_fecache = b.fecache.res,b.fecache.jac
  res_coeff,jac_coeff = b.coeff.res,b.coeff.jac

  dc_res = get_res(op)(r,uh,v)
  for strian in get_domains(res_terms)
    bstrian = res_fecache[strian]
    interp = get_interpolation(res_terms[strian])
    vecdata = collect_cell_hr_vector(test,dc_res,strian,interp)
    assemble_hr_array_add!(bstrian,vecdata...)
    lspg_compute_coeff_mixed!(res_coeff[strian],res_terms[strian],bstrian,r)
  end

  dc_jac = get_jac(op)(r,uh,du,v)
  for strian in get_domains(jac_cross)
    Astrian = jac_fecache[strian]
    interp = get_interpolation(jac_cross[strian])
    matdata = collect_cell_hr_matrix(trial,test,dc_jac,strian,interp)
    assemble_hr_array_add!(Astrian,matdata...)
    lspg_compute_coeff_mixed!(jac_coeff[strian],get_basis(jac_cross[strian]).parent,Astrian,r)
  end

  hypred = b.hypred
  fill!(hypred,zero(eltype(hypred)))
  for tj in get_domains(jac_cross)
    basisj = get_basis(jac_cross[tj])
    cj = jac_coeff[tj]
    offs = basisj.offsets
    for tr in get_domains(basisj.terms)
      entries = basisj.terms[tr]
      crfull = res_coeff[tr]
      for (i,j,M) in entries
        cij = lspg_coeff_block(cj,i,j)
        cri = lspg_coeff_block1(crfull,i)
        roff,rj = offs[j],offs[j+1]-offs[j]
        lspg_res_combine!(hypred,M,cij,cri,roff,rj)
      end
    end
  end

  return b
end

function ROMOperator(
  op::ParamOperator,
  trial::RBSpace,
  test::RBSpace,
  lhs::AffineContribution,
  rhs::LSPGResidualContribution
  )

  RBOperator(op,trial,test,lhs,rhs)
end

# entry point

const PGRBSolver{A,B,C<:LSPGReduction,D,E,F} = RBSolver{A,B,C,D,E,F}

function reduced_weak_form(
  solver::PGRBSolver,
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