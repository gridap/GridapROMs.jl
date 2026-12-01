# reduced basis spaces

const DistributedRBSpace{S<:DistributedFESpace} = RBSpace{S}

const DistributedSingleFieldRBSpace{S<:DistributedSingleFieldFESpace} = DistributedRBSpace{S}
const DistributedMultiFieldRBSpace{S<:DistributedMultiFieldFESpace} = DistributedRBSpace{S}

function GridapDistributed.local_views(r::DistributedRBSpace)
  map(local_views(r.space),local_views(r.subspace)) do space,subspace
    RBSpace(space,subspace)
  end
end

for T in (:DistributedSingleFieldFESpace,:DistributedMultiFieldFESpace)
  @eval begin
    function FESpaces.FEFunction(f::$T,fv::RBParamVector,args...)
      FEFunction(f,fv.fe_data,args...)
    end

    function FESpaces.EvaluationFunction(f::$T,fv::RBParamVector,args...)
      EvaluationFunction(f,fv.fe_data,args...)
    end
  end
end

for I in (:PartitionedDofMap,:(AbstractArray{<:PartitionedDofMap}))
  @eval begin
    function ParamDataStructures.Snapshots(a::RBParamVector,i::$I,r::AbstractRealisation)
      Snapshots(a.fe_data,i,r)
    end

    function ParamDataStructures.Snapshots(a::RBParamVector,a0::Tuple{Vararg{RBParamVector}},i::$I,r::TransientRealisation)
      Snapshots(a.fe_data,map(x -> x.fe_data,a0),i,r)
    end
  end
end

function Base.getindex(r::DistributedMultiFieldRBSpace,i::Integer)
  mfe = get_fe_space(r)
  rsp = get_reduced_subspace(r)
  return reduced_subspace(mfe.field_fe_space[i],rsp[i])
end

function Base.iterate(r::DistributedMultiFieldRBSpace,state=1)
  if state > num_fields(r)
    return nothing
  end
  mfe = get_fe_space(r)
  rsp = get_reduced_subspace(r)
  ri = reduced_subspace(mfe.field_fe_space[state],rsp[state])
  return ri,state+1
end

MultiField.MultiFieldStyle(r::DistributedMultiFieldRBSpace) = MultiFieldStyle(get_fe_space(r))
MultiField.num_fields(r::DistributedMultiFieldRBSpace) = num_fields(get_fe_space(r))
Base.length(r::DistributedMultiFieldRBSpace) = num_fields(r)

function Utils.collect_cell_vector_for_trian(
  test::Union{DistributedFESpace,DistributedRBSpace},
  a::DistributedDomainContribution,
  strian::DistributedTriangulation
  )

  map(collect_cell_vector_for_trian,
    local_views(test),
    local_views(a),
    local_views(strian)
  )
end

function Utils.collect_cell_matrix_for_trian(
  trial::Union{DistributedFESpace,DistributedRBSpace},
  test::Union{DistributedFESpace,DistributedRBSpace},
  a::DistributedDomainContribution,
  strian::DistributedTriangulation
  )

  map(collect_cell_matrix_for_trian,
    local_views(trial),
    local_views(test),
    local_views(a),
    local_views(strian)
  )
end

function Algebra.allocate_in_range(r::DistributedMultiFieldRBSpace)
  f = get_fe_space(r)
  gids = get_free_dof_ids(f)
  allocate_vector(BlockPVector{eltype(x̂)},gids)
end

function Algebra.allocate_in_range(r::DistributedMultiFieldRBSpace,x̂::AbstractVector)
  f = get_fe_space(r)
  gids = get_free_dof_ids(f)
  x = allocate_vector(BlockPVector{eltype(x̂)},gids)
  parameterise(x,param_length(x̂))
end

# galerkin projections

function RBSteady.galerkin_projection(Φl::GenericPMatrix,b::PVector)
  map(own_values(Φl),own_values(b)) do Φlo,bo
    galerkin_projection(Φlo,bo)
  end |> sreduce
end

function RBSteady.galerkin_projection(Φl::GenericPMatrix,A::PSparseMatrix,Φr::GenericPMatrix)
  TS = promote_type(eltype(Φl),eltype(Φr))
  nleft = size(Φl,2)
  n = param_length(A)
  nright = size(Φr,2)
  Â = zeros(TS,nleft,nright,n)
  _galerkin_mul!(Â,Φl,A,Φr)
  return Â
end

function RBSteady.copy_projection!(
  cache::AbstractArray{<:AbstractParamArray},
  proj_basis::AbstractArray{<:Number}
  )

  map(cache) do c
    RBSteady.copy_projection!(c,proj_basis)
  end
end

# integration domains

for (f,_f) in zip((:DEIM,:SOPT),(:_DEIM,:_SOPT))
  @eval begin
    function RBSteady.$f(A::GenericPMatrix)
      Iglb,AI = $_f(A)
      Iloc = map(LocalDofs,row_partition(A))
      _to_local_dofs!(Iloc,Iglb)
      Iloc,AI
    end
  end
end

for (f,_f) in zip((:DEIM,:SOPT),(:_DEIM,:_SOPT))
  @eval begin
    function RBSteady.$f(a::DistributedSequentialProjection)
      basis = get_basis_space(a)
      irows,interp_space = $_f(basis)
      c = cores2basis(reshape(interp_space,1,size(interp_space)...),RBTransient.get_core_time(a))
      ist,interp = RBSteady.$f(c)
      ids = CartesianIndices((length(irows),num_times(a)))
      rows = map(i -> irows[ids[i].I[1]],ist)
      indices_time = map(i -> ids[i].I[2],ist)
      Iloc = map(LocalDofs,row_partition(basis))
      _to_local_dofs!(Iloc,rows)
      (recast_split_indices(Iloc,get_dof_map(a)),indices_time),interp
    end
  end
end

function _DEIM(basis::GenericPMatrix)
  T = eltype(basis)
  m,n = size(basis)
  parts = partition(axes(basis,1))
  (m == 0 || n == 0) && return zeros(Int,0),zeros(T,0,0)
  I = zeros(Int,n)
  basisI = zeros(T,n,n)
  res = GenericPArray{Vector{T}}(undef,parts)
  map(own_values(res),own_values(basis)) do ro,bo
    @. ro = bo[:,1]
  end
  I[1] = findrow(res)
  _update_matrix!(basisI,basis,I,1)
  for l = 2:n
    PᵀU = view(basisI,1:l-1,1:l-1)
    Pᵀuₗ = view(basisI,1:l-1,l)
    c = vec(PᵀU \ Pᵀuₗ)
    map(own_values(res),own_values(basis)) do ro,bo
      @. ro = bo[:,l]
      mul!(ro,view(bo,:,1:l-1),c,-1.0,1.0)
    end
    I[l] = findrow(res)
    _update_matrix!(basisI,basis,I,l)
  end
  return I,basisI
end

function _SOPT(basis::GenericPMatrix)
  T = eltype(basis)
  m,n = size(basis)
  parts = partition(axes(basis,1))
  (m == 0 || n == 0) && return zeros(Int,0),zeros(T,0,0)
  I = zeros(Int,n)
  basisI = zeros(T,n,n)
  res = GenericPArray{Vector{T}}(undef,parts)
  map(own_values(res),own_values(basis)) do ro,bo
    @. ro = bo[:,1]
  end
  I[1] = findrow(res)
  _update_matrix!(basisI,basis,I,1)
  for l in 2:n
    P = I[1:l-1]
    PᵀU = view(basisI,1:l-1,1:l)
    G = PᵀU'*PᵀU
    colnorms2 = vec(sum(abs2,PᵀU;dims=1))
    Il = _best_s_opt_index(basis,P,G,colnorms2,l)
    @check Il > 0
    I[l] = Il
    _update_matrix!(basisI,basis,I,l)
  end
  return I,basisI
end

struct DistributedIntegrationDomain{A} <: Interpolation
  domains::A
end

GridapDistributed.local_views(a::DistributedIntegrationDomain) = a.domains

function RBSteady.IntegrationDomain(
  trian::DistributedTriangulation,
  test::DistributedRBSpace,
  rows::AbstractArray{<:AbstractVector}
  )

  rgids = get_free_dof_ids(test)
  domains = map(
    local_views(trian),
    local_views(test),
    local_views(rows),
    local_views(rgids),
    ) do trian,test,rows,rgids
    lrows = _remap(rows,global_to_local(rgids))
    domain = IntegrationDomain(trian,test,lrows)
    grows = _remap(lrows,local_to_global(rgids))
    GenericDomain(get_integration_cells(domain),get_cell_idofs(domain),grows)
  end
  DistributedIntegrationDomain(domains)
end

function RBSteady.IntegrationDomain(
  trian::DistributedTriangulation,
  trial::DistributedRBSpace,
  test::DistributedRBSpace,
  rows::AbstractArray{<:AbstractVector},
  cols::AbstractArray{<:AbstractVector}
  )

  cgids = get_free_dof_ids(trial)
  rgids = get_free_dof_ids(test)
  domains = map(
    local_views(trian),
    local_views(trial),
    local_views(test),
    local_views(rows),
    local_views(cols),
    local_views(rgids),
    local_views(cgids)
    ) do trian,trial,test,rows,cols,rgids,cgids
    lrows = _remap(rows,global_to_local(rgids))
    lcols = _remap(cols,global_to_local(cgids))
    domain = IntegrationDomain(trian,trial,test,lrows,lcols)
    grows = _remap(lrows,local_to_global(rgids))
    gcols = _remap(lcols,local_to_global(cgids))
    GenericDomain(get_integration_cells(domain),get_cell_idofs(domain),(grows,gcols))
  end
  DistributedIntegrationDomain(domains)
end

# hyper-reduction

function RBSteady.EmptyReducedProjection(test::DistributedMultiFieldRBSpace)
  array = map(test) do test
    EmptyReducedProjection(test)
  end
  BlockProjection(array)
end

function RBSteady.EmptyReducedProjection(trial::DistributedMultiFieldRBSpace,test::DistributedMultiFieldRBSpace)
  array = map(Iterators.product(1:num_fields(test),1:num_fields(trial))) do (i,j)
    EmptyReducedProjection(trial[j],test[i])
  end
  BlockProjection(array)
end

struct DistributedInterpolation{A} <: Interpolation
  interps::A
end

function RBSteady.EmptyInterpolation(a::AbstractDistributedProjection)
  interps = map(local_views(a)) do ai
    EmptyInterpolation(ai)
  end
  DistributedInterpolation(interps)
end

function RBSteady.GreedyInterpolation(interp,domain::DistributedIntegrationDomain)
  interps = map(local_views(domain)) do di
    GreedyInterpolation(interp,di)
  end
  DistributedInterpolation(interps)
end

GridapDistributed.local_views(a::DistributedInterpolation) = a.interps

for f in (:get_integration_cells,:get_cell_idofs)
  @eval begin
    function RBSteady.$f(a::DistributedInterpolation)
      map(local_views(a)) do a
        $f(a)
      end
    end
  end
end

function RBSteady.get_interpolation_dofs(a::DistributedInterpolation)
  _unpack(x) = x
  _unpack(x::AbstractArray{<:Tuple}) = tuple_of_arrays(x) 
  map(local_views(a)) do a
    get_interpolation_dofs(a)
  end |> _unpack
end

function FESpaces.interpolate!(
  cache::AbstractArray{<:AbstractArray},
  a::DistributedInterpolation,
  b::AbstractArray{<:AbstractArray}
  )

  map(local_views(cache),local_views(a),local_views(b)) do cache,interp,b
    interpolate!(cache,interp,b)
  end
end

const TransientDistributedInterpolation{A} = TransientInterpolation{A,<:DistributedInterpolation}

function GridapDistributed.local_views(a::TransientDistributedInterpolation)
  map(local_views(a.interp_space)) do interp
    TransientInterpolation(a.style,interp,a.indices_time)
  end
end

function FESpaces.interpolate!(
  cache::AbstractArray{<:AbstractArray},
  a::TransientDistributedInterpolation,
  b::AbstractArray{<:AbstractArray}
  )

  map(local_views(cache),local_views(a),local_views(b)) do cache,interp,b
    interpolate!(cache,interp,b)
  end
end

function RBTransient.get_locations(a::TransientDistributedInterpolation{SequentialStyle},ids::Range2D)
  map(local_views(a)) do a
    get_locations(a,ids)
  end
end

# position of an interpolation DOF -> positions of the interpolation DOFs equal to it
function _iudof_to_idof(dofs::AbstractVector,positions::AbstractVector)
  isempty(positions) && return Table(Int32[],Int32[1])
  idofs = [Int32[] for _ in 1:maximum(positions)]
  for (dofi,i) in zip(dofs,positions), (dofj,j) in zip(dofs,positions)
    dofi == dofj && push!(idofs[i],j)
  end
  Table(idofs)
end

function RBTransient.get_iurow_to_irow(rows::LocalDofs)
  _iudof_to_idof(rows.global_rows,rows.global_cols)
end

function RBTransient.get_iurowcol_to_irowcol(rows::LocalDofs,cols::LocalDofs,args...)
  _iudof_to_idof(collect(zip(rows.global_rows,cols.global_rows)),rows.global_cols)
end

function GridapDistributed.local_views(a::BlockInterpolation)
  interp = map(local_views,a.interp) |> to_parray_of_arrays
  map(BlockInterpolation,interp)
end

function RBSteady.get_at_domain(s::DistributedSnapshots,rows::AbstractVector{<:LocalDofs})
  n = reduce(max,map(r -> isempty(r.global_cols) ? 0 : maximum(r.global_cols),rows))
  np = num_params(s)
  datav = map(local_values(s),local_views(rows)) do data,rows
    x = zeros(eltype(data),n,np)
    g2l = global_to_local(rows.index_parts)
    if !isempty(rows.global_rows)
      for (gri,i) in zip(rows.global_rows,rows.global_cols)
        lri = g2l[gri]
        for k in axes(data,2)
          x[i,k] = data[lri,k]
        end
      end
    end
    x
  end |> nzreduce
  ConsecutiveParamArray(datav)
end

function RBTransient.get_at_kron_domain(
  s::DistributedTransientSnapshots,
  rows::AbstractArray{<:LocalDofs},
  indices_time::AbstractVector{<:Integer}
  )

  ns = reduce(max,map(r -> isempty(r.global_cols) ? 0 : maximum(r.global_cols),rows))
  nt = length(indices_time)
  np = num_params(s)
  datav = map(local_values(s),local_views(rows)) do data,rows
    x = zeros(eltype(data),ns*nt,np)
    g2l = global_to_local(rows.index_parts)
    if !isempty(rows.global_rows)
      for (j,itime) in enumerate(indices_time)
        for (gri,i) in zip(rows.global_rows,rows.global_cols)
          lri = g2l[gri]
          for k in axes(data,2)
            x[(j-1)*ns+i,k] = data[lri,k,itime]
          end
        end
      end
    end
    x
  end |> nzreduce
  ConsecutiveParamArray(datav)
end

function RBTransient.get_at_seq_domain(
  s::DistributedTransientSnapshots,
  rows::AbstractArray{<:LocalDofs},
  indices_time::AbstractVector{<:Integer}
  )

  n = length(indices_time)
  np = num_params(s)
  @check reduce(max,map(r -> isempty(r.global_cols) ? 0 : maximum(r.global_cols),rows)) == n
  datav = map(local_values(s),local_views(rows)) do data,rows
    x = zeros(eltype(data),n,np)
    g2l = global_to_local(rows.index_parts)
    for (gri,i) in zip(rows.global_rows,rows.global_cols)
      lri = g2l[gri]
      for k in 1:np
        x[i,k] = data[lri,(indices_time[i]-1)*np+k]
      end
    end
    x
  end |> nzreduce
  ConsecutiveParamArray(datav)
end

function RBSteady.get_at_domain(s::DistributedSparseSnapshots,rowscols::Tuple)
  rows,cols = rowscols
  dof_map = get_dof_map(s)
  inds = sparsify_split_indices(rows,cols,dof_map)
  get_at_domain(s,inds)
end

for f in (:get_at_kron_domain,:get_at_seq_domain)
  @eval begin
    function RBTransient.$f(
      s::DistributedTransientSparseSnapshots,
      rowscols::Tuple,
      indices_time::AbstractVector{<:Integer}
      )

      rows,cols = rowscols
      dof_map = get_dof_map(s)
      inds = sparsify_split_indices(rows,cols,dof_map)
      RBTransient.$f(s,inds,indices_time)
    end
  end
end

const DistributedHRProjection{A<:HyperReduction} = GenericHRProjection{A,<:Projection,<:Union{DistributedInterpolation,TransientDistributedInterpolation}}

function GridapDistributed.local_views(a::DistributedHRProjection)
  map(local_views(a.interpolation)) do interp
    HRProjection(a.style,a.basis,interp)
  end
end

function FESpaces.interpolate!(
  b̂::AbstractArray,
  _coeff::AbstractArray{<:AbstractArray},
  a::DistributedHRProjection,
  x::AbstractArray{<:AbstractArray}
  )

  o = one(eltype2(b̂))
  interpolate!(_coeff,get_interpolation(a),x)
  coeff = sreduce(_coeff)
  mul!(b̂,a,coeff,o,o)
  return b̂
end

function FESpaces.interpolate!(
  b̂::AbstractArray,
  _coeff::AbstractArray{<:AbstractArray},
  a::DistributedHRProjection{<:Union{NoHyperReduction,TransientNoHyperReduction}},
  x::AbstractArray{<:AbstractArray}
  )

  coeff = sreduce(_coeff)
  o = one(eltype2(b̂))
  axpy!(o,coeff,b̂)
  return b̂
end

function RBSteady.allocate_coefficient(a::DistributedHRProjection)
  map(local_views(a)) do a
    RBSteady.allocate_coefficient(a)
  end
end

function RBSteady.allocate_coefficient(a::DistributedHRProjection,r::AbstractRealisation)
  map(local_views(a)) do a
    RBSteady.allocate_coefficient(a,r)
  end
end

function FESpaces.interpolate!(
  hypred::BlockParamArray,
  coeff::AbstractArray{<:AbstractArray},
  a::BlockHRProjection,
  b::BlockPArray
  )

  for i in eachindex(a)
    interpolate!(blocks(hypred)[i],coeff[i],a.array[i],blocks(b)[i])
  end
  return hypred
end

function RBSteady.collect_cell_hr_matrix(
  trial::DistributedRBSpace,
  test::DistributedRBSpace,
  a::DistributedDomainContribution,
  trian::DistributedTriangulation,
  interp::Interpolation
  )

  cell_mat_rc = map(local_views(trial),local_views(test),local_views(a),local_views(trian)) do trial,test,a,trian
    cell_mat = get_contribution(a,trian)
    @assert ndims(eltype(cell_mat)) == 2
    cell_mat_c = attach_constraints_cols(trial,cell_mat,trian)
    attach_constraints_rows(test,cell_mat_c,trian)
  end
  cell_idofs = get_cell_idofs(interp)
  cells = get_integration_cells(interp)
  (cell_mat_rc,cell_idofs,cells)
end

function RBSteady.collect_cell_hr_vector(
  test::DistributedRBSpace,
  a::DistributedDomainContribution,
  trian::DistributedTriangulation,
  interp::Interpolation
  )

  cell_vec_r = map(local_views(test),local_views(a),local_views(trian)) do test,a,trian
    cell_vec = get_contribution(a,trian)
    @assert ndims(eltype(cell_vec)) == 1
    attach_constraints_rows(test,cell_vec,trian)
  end
  cell_idofs = get_cell_idofs(interp)
  cells = get_integration_cells(interp)
  (cell_vec_r,cell_idofs,cells)
end

for T in (:MPIArray,:DebugArray)
  @eval begin
    function RBSteady.assemble_hr_array_add!(A::$T,cellvals::$T,celldofs::$T,cells::$T)
      map(A,cellvals,celldofs,cells) do A,cellvals,celldofs,cells
        assemble_hr_array_add!(A,cellvals,celldofs,cells)
      end
    end

    function RBSteady.assemble_hr_array_add!(
      A::$T,cellvals::$T,celldofs::$T,cells::$T,locations::AbstractArray,style::InterpolationStyle)
      map(A,cellvals,celldofs,cells) do A,cellvals,celldofs,cells
        assemble_hr_array_add!(A,cellvals,celldofs,cells,locations,style)
      end
    end

    function RBSteady.assemble_hr_array_add!(
      A::$T,cellvals::$T,celldofs::$T,cells::$T,locations::$T,style::InterpolationStyle)
      map(A,cellvals,celldofs,cells,locations) do A,cellvals,celldofs,cells,locations
        assemble_hr_array_add!(A,cellvals,celldofs,cells,locations,style)
      end
    end

    function Base.isempty(a::$T)
      partials = map(isempty,local_views(a))
      reduce(&,partials,init=true)
    end

    function RBSteady.fetch_block(a::$T,i::Int)
      map(local_views(a)) do a
        fetch_block(a,i)
      end
    end
  end
end

# norm utils

for T in (:GenericPMatrix,:GenericPArray,:DistributedSnapshots)
  @eval begin
    function Utils.compute_relative_error(a::$T,b::$T,args...)
      err_norm = induced_norm(a-b,args...)
      sol_norm = induced_norm(a,args...)
      ε = eps(eltype(sol_norm))
      return err_norm / max(sol_norm,ε)
    end

    function Utils.induced_norm(a::$T)
      _norm_part(x) = induced_norm(x)^2
      n = reduce(+,map(_norm_part,own_values(a)))
      sqrt(n)
    end
  end
end

for T in (:GenericPArray,:DistributedSnapshots)
  @eval begin
    function Utils.induced_norm(a::$T,norm_matrix::AbstractMatrix)
      np = param_length(a)
      values = map(local_values(a)) do al
        reshape(al,size(al,1),np)
      end
      a′ = GenericPArray(values,row_partition(a))
      sqrtabs(normmul(a′,norm_matrix))
    end
  end
end

function Utils.normmul(a::GenericPMatrix,norm_matrix)
  if !matching_ghost_indices(axes(a,1),axes(norm_matrix,2))
    a = change_ghost(a,axes(norm_matrix,2))
  end
  t = consistent!(a)
  soo = map(own_values(a),own_values(norm_matrix)) do ao,Xoo
    normmul(ao,Xoo)
  end |> sreduce
  wait(t)
  sog = map(own_values(a),own_ghost_values(norm_matrix),ghost_values(a)) do ao,Xoh,ah
    normmul(ah,Xoh;W=ao)
  end |> sreduce
  s = soo + sog
  return s / size(a,2)
end

# time combinations

for T in (:PVector,:BlockPVector)
  @eval begin
    function ParamODEs._zero_combination!(ux::$T,c,us0::Tuple{Vararg{$T}})
      map(partition(ux),map(partition,us0)...) do uxl,us0l...
        ParamODEs._zero_combination!(uxl,c,us0l)
      end
      ux
    end

    function ParamODEs._combination!(ux::$T,c,u::$T,us0::Tuple{Vararg{$T}})
      map(partition(ux),partition(u),map(partition,us0)...) do uxl,ul,us0l...
        ParamODEs._combination!(uxl,c,ul,us0l)
      end
      ux
    end
  end
end

# needed 

function Base.fill!(a::DebugArray,b::Number)
  map(local_views(a)) do a
    fill!(a,b)
  end
  a
end

function Base.fill!(a::MPIArray,b::Number)
  map(local_views(a)) do a
    fill!(a,b)
  end
  a
end

Base.fill!(a::PSparseMatrix,b::Number) = LinearAlgebra.fillstored!(a,b)

function Base.fill!(a::BlockPMatrix,b::Number)
  map(x -> fill!(x,b),blocks(a))
  a
end

# generic utils

function _galerkin_mul!(
  d::AbstractArray{<:Number,3},
  c::GenericPArray,
  a::PSparseMatrix,
  b::GenericPArray
  )

  @boundscheck @assert PartitionedArrays.matching_own_indices(axes(c,1),axes(a,1))
  @boundscheck @assert PartitionedArrays.matching_own_indices(axes(a,2),axes(b,1))
  if !matching_ghost_indices(axes(a,2),axes(b,1))
    b = change_ghost(b,axes(a,2))
  end
  # Start the exchange
  t = consistent!(b)
  # Meanwhile, process the owned block into a per-rank local buffer.
  ld = map(own_values(c),own_values(a),own_values(b)) do co,aoo,bo
    dl = zeros(eltype(d),size(d))
    co1 = zeros(eltype(d),innersize(aoo)[1],size(bo,2))
    @inbounds for i in param_eachindex(aoo)
      mul!(co1,param_getindex(aoo,i),bo)
      mul!(view(dl,:,:,i),co',co1)
    end
    dl
  end
  # Wait for the exchange to finish
  wait(t)
  # process the ghost block, accumulating onto the same per-rank buffer
  map(ld,own_values(c),own_ghost_values(a),ghost_values(b)) do dl,co,aoh,bh
    co1 = zeros(eltype(d),innersize(aoh)[1],size(bh,2))
    @inbounds for i in param_eachindex(aoh)
      mul!(co1,param_getindex(aoh,i),bh)
      mul!(view(dl,:,:,i),co',co1,1,1)
    end
  end
  copyto!(d,sreduce(ld))
  d
end

function _subfill!(a::AbstractVector,b::AbstractVector,ia,ib)
  a[ia] = b[ib]
end

function _subfill!(a::AbstractMatrix,b::AbstractMatrix,ia,ib)
  @check size(a,2) == size(b,2)
  @inbounds for k in axes(a,2)
    a[ia,k] = b[ib,k]
  end
end

function _to_local_dofs!(Ip::AbstractArray{<:LocalDofs},I)
  for l in eachindex(I)
    gl = I[l]
    map(Ip) do a
      if global_to_local(a.index_parts)[gl] > 0
        push!(a.global_rows,gl)
        push!(a.global_cols,l)
      end
    end
  end
end

function _update_matrix!(aI,a,I,l)
  aI .+= map(own_values(a),row_partition(a)) do oa,ra
    g2o = global_to_own(ra)
    c = similar(aI)
    fill!(c,zero(eltype(c)))
    for k in l
      or = g2o[I[k]]
      or > 0 && _subfill!(c,oa,k,or)
    end
    c
  end |> sreduce
end

function _best_s_opt_index(basis::GenericPMatrix,P,G,colnorms2,l)
  best_pairs = map(own_values(basis),row_partition(basis)) do bo,ra
    best_logS = -Inf
    best_gi = 0
    for oi in axes(bo,1)
      gi = own_to_global(ra)[oi]
      gi ∈ P && continue
      q = view(bo,oi,1:l)
      logdet_plus = RBSteady.robust_logdet(G + q*q')
      colnorms2_plus = colnorms2 .+ abs2.(q)
      logS = (logdet_plus - sum(log,colnorms2_plus)) / (2*l)
      if logS > best_logS
        best_logS = logS
        best_gi = gi
      end
    end
    best_logS => best_gi
  end
  return last(reduce(max,best_pairs,init=(-Inf=>0)))
end

function RBSteady._convert_to_block(V::DistributedMultiFieldFESpace)
  MultiFieldFESpace(V.field_fe_space;style=BlockMultiFieldStyle())
end

function RBSteady._convert_to_block(op::ParamOperator,V::DistributedMultiFieldFESpace,U::DistributedMultiFieldFESpace)
  Vb = RBSteady._convert_to_block(V)
  Ub = RBSteady._convert_to_block(U)
  feop = get_fe_operator(op)
  feopb = RBSteady._convert_to_block(feop,Ub,Vb)
  typeof(op)(feopb)
end

function RBSteady._setup(U::DistributedMultiFieldRBSpace,u0::PVector)
  u0 = change_ghost(u0,get_free_dof_ids(U))
  offsets = RBTransient._get_offsets(U)
  map(1:num_fields(U)) do i
    get_param_entry(u0,offsets[i])
  end |> mortar
end

function RBTransient._permutelastdims(a::PVector;kwargs...)
  vector_partition = map(a.vector_partition) do values
    RBTransient._permutelastdims(values;kwargs...)
  end
  PVector(vector_partition,a.index_partition,a.cache)
end

function RBTransient._permutelastdims(a::BlockPArray;kwargs...)
  b = map(ai -> RBTransient._permutelastdims(ai;kwargs...),blocks(a))
  BlockPArray(b,a.axes)
end

function RBTransient._get_offsets(U::DistributedMultiFieldFESpace)
  nfields = num_fields(U)
  local_offsets = map(local_views(U)) do U
    RBTransient._get_offsets(U)
  end
  map(1:nfields) do i
    map(o -> o[i]+1:o[i+1],local_offsets)
  end
end

function RBTransient._reduce_vector(u::PVector,hr_ids::AbstractVector)
  vector_partition = map(partition(u)) do lu
    RBTransient._reduce_vector(lu,hr_ids)
  end
  PVector(vector_partition,row_partition(u))
end

function RBTransient._reduce_vector(u::BlockPArray,hr_ids::AbstractVector)
  mortar(map(b -> RBTransient._reduce_vector(b,hr_ids),blocks(u)))
end

function RBTransient._reduce_trial(f::DistributedSingleFieldFESpace,hr_ids::AbstractVector)
  spaces = map(f.spaces) do s
    RBTransient._reduce_trial(s,hr_ids)
  end
  DistributedSingleFieldFESpace(spaces,f.gids,f.trian,f.vector_type,f.metadata)
end

function RBTransient._reduce_trial(f::DistributedMultiFieldFESpace,hr_ids::AbstractVector)
  field_fe_space = map(f -> RBTransient._reduce_trial(f,hr_ids),f.field_fe_space)
  part_fe_space = map(f -> RBTransient._reduce_trial(f,hr_ids),local_views(f.part_fe_space))
  DistributedMultiFieldFESpace(field_fe_space,part_fe_space,f.gids,f.vector_type)
end