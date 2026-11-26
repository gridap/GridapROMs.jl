"""
    galerkin_projection(Φₗ,A) -> Any
    galerkin_projection(Φₗ,A,Φᵣ) -> Any

Galerkin projection of `A` on the subspaces specified by a (left, test) subspace `Φₗ`
(row projection) and a (right, trial) subspace `Φᵣ` (column projection)
"""
function galerkin_projection(
  basis_left::AbstractMatrix,
  a::AbstractMatrix
  )

  proj_basis = basis_left'*a
  return proj_basis
end

function galerkin_projection(
  basis_left::AbstractMatrix,
  a::AbstractParamVector
  )

  galerkin_projection(basis_left,get_all_data(a))
end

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

function galerkin_projection(
  basis_left::AbstractMatrix{S},
  a::AbstractParamMatrix{T},
  basis_right::AbstractMatrix{S}
  ) where {T,S}

  TS = promote_type(T,S)
  nleft = size(basis_left,2)
  n = param_length(a)
  nright = size(basis_right,2)
  proj_basis = zeros(TS,nleft,nright,n)
  cache = zeros(TS,innersize(a,1),size(basis_right,2))
  @inbounds @views for i = 1:n
    mul!(cache,param_getindex(a,i),basis_right)
    mul!(proj_basis[:,:,i],basis_left',cache)
  end
  return proj_basis
end

"""
    galerkin_projection!(cache,args...) -> AbstractArray

Same as [`galerkin_projection`](@ref), storing the output in `cache`
"""
function galerkin_projection!(cache,args...)
  proj_basis = galerkin_projection(args...)
  copy_projection!(cache,proj_basis)
  return cache
end

function copy_projection!(cache,proj_basis)
  @abstractmethod
end

function copy_projection!(
  cache::AbstractParamArray,
  proj_basis::AbstractArray{<:Number}
  )

  data = get_all_data(cache)
  @check size(data) == size(proj_basis)
  copyto!(data,proj_basis)
end

function copy_projection!(
  cache::AbstractArray{<:AbstractArray},
  proj_basis::AbstractArray{<:AbstractArray}
  )

  map(copy_projection!,cache,proj_basis)
end