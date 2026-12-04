"""
    abstract type Interpolation end

Online evaluation of the coefficients of a hyper-reduction. Subtypes:

- [`EmptyInterpolation`](@ref)
- [`GreedyInterpolation`](@ref)
- [`RBFInterpolation`](@ref)
- [`BlockInterpolation`](@ref)
"""
abstract type Interpolation end

function Interpolation(red::HyperReduction,a::Projection,args...)
  isnull(a) && return EmptyInterpolation(a)
  f = interpolation_style(red)
  f(red,a,args...)
end

get_integration_cells(a::Interpolation) = @abstractmethod
get_cell_idofs(a::Interpolation) = @abstractmethod
get_interpolation_dofs(a::Interpolation) = @abstractmethod

function FESpaces.interpolate!(cache::AbstractArray,a::Interpolation,x::Any)
  cache
end

interpolation_style(::HyperReduction) = @abstractmethod
interpolation_style(::DEIMHyperReduction) = DEIMInterpolation
interpolation_style(::SOPTHyperReduction) = SOPTInterpolation
interpolation_style(::RBFHyperReduction) = RBFInterpolation

# empty interpolation

"""
    struct EmptyInterpolation <: Interpolation end

Interpolation of trivial hyper-reductions, which do not interpolate
"""
struct EmptyInterpolation <: Interpolation end

EmptyInterpolation(args...) = EmptyInterpolation()

get_integration_cells(a::EmptyInterpolation) = Int32[]
get_cell_idofs(a::EmptyInterpolation) = empty_table(Int,Int32,0)
get_interpolation_dofs(a::EmptyInterpolation) = Int64[]

# EIM interpolation

"""
    struct GreedyInterpolation{A,B<:IntegrationDomain} <: Interpolation
      interpolation::A
      domain::B
    end

Interpolation of DEIM and S-OPT hyper-reductions: the factorized interpolation
matrix, and the reduced integration domain
"""
struct GreedyInterpolation{A,B<:IntegrationDomain} <: Interpolation
  interpolation::A
  domain::B
end

for (f,g) in zip((:DEIMInterpolation,:SOPTInterpolation),(:DEIM,:SOPT))
  @eval begin
    function $f(::HyperReduction,a::Projection,trian,test)
      rows,interp = $g(a)
      factor = lu(interp)
      domain = IntegrationDomain(trian,test,rows)
      GreedyInterpolation(factor,domain)
    end

    function $f(::HyperReduction,a::Projection,trian,trial,test)
      (rows,cols),interp = $g(a)
      factor = lu(interp)
      domain = IntegrationDomain(trian,trial,test,rows,cols)
      GreedyInterpolation(factor,domain)
    end
  end
end

get_integration_cells(a::GreedyInterpolation) = get_integration_cells(a.domain)
get_cell_idofs(a::GreedyInterpolation) = get_cell_idofs(a.domain)
get_interpolation_dofs(a::GreedyInterpolation) = get_interpolation_dofs(a.domain)

function FESpaces.interpolate!(cache::AbstractArray,a::GreedyInterpolation,b::AbstractArray)
  ldiv!(cache,a.interpolation,b)
  cache
end

# RBF interpolation

"""
    struct RBFInterpolation{A<:Interpolator} <: Interpolation
      interpolation::A
    end

Radial basis function interpolator of the coefficients, in the parameter space
"""
struct RBFInterpolation{A<:Interpolator} <: Interpolation
  interpolation::A
end

function RBFInterpolation(red::RBFHyperReduction,a::Projection,s::Snapshots)
  strategy = interp_strategy(red)
  inds,interp = DEIM(a)
  factor = lu(interp)
  r = get_realisation(s)
  red_data = get_at_domain(s,inds)
  coeff = parameterise(allocate_in_domain(a),r)
  ldiv!(coeff,factor,red_data)
  interp = Interpolator(r,coeff,strategy)
  RBFInterpolation(interp)
end

function FESpaces.interpolate!(cache::AbstractArray,a::RBFInterpolation,r::AbstractRealisation)
  interpolate!(cache,a.interpolation,get_params(r))
  cache
end

function Interpolator(
  x::Realisation,
  y::ConsecutiveParamArray,
  basis::AbstractRadialBasis=PHS()
  ) 

  dim = length(first(x))
  k = param_length(x)
  
  # Reduce polynomial degree to ensure non-singular collocation system
  poly_deg = basis.poly_deg
  npoly = binomial(dim + poly_deg,poly_deg)
  while k < npoly && poly_deg > 0
    poly_deg -= 1
    npoly = binomial(dim + poly_deg,poly_deg)
  end
  
  if poly_deg < basis.poly_deg
    @warn "RBF cluster too small for polynomial degree; reducing from $(basis.poly_deg) to $poly_deg" k npoly dim
  end
  
  n = k + npoly
  mon = MonomialBasis(dim,poly_deg)
  data_type = promote_type(eltype(first(x.params)),eltype2(y))
  A = Symmetric(zeros(data_type,n,n))
  _build_collocation_matrix!(A,x.params,basis,mon,k)
  l = innerlength(y)
  b = zeros(data_type,n,l)
  z = zero(data_type)
  for j in 1:l
    for i in 1:n
      b[i,j] = i ≤ k ? y.data[j,i] : z
    end
  end
  w = try
    A \ b
  catch
    pinv(Matrix(A)) * b
  end
  return Interpolator(x,y,view(w,1:k,:),view(w,1+k:n,:),basis,mon)
end

(rbfi::Interpolator)(x::AbstractRealisation) = interpolate(rbfi,x)

function FESpaces.interpolate(rbfi::Interpolator,x::AbstractRealisation)
  k′ = param_length(x)
  l = size(rbfi.rbf_weights,2)
  T = eltype(rbfi.rbf_weights)
  cache = ConsecutiveParamArray(zeros(T,l,k′))
  interpolate!(cache,rbfi,x)
  return cache
end

function FESpaces.interpolate!(
  cache::ConsecutiveParamVector,
  rbfi::Interpolator,
  x::Realisation
  )

  k′ = param_length(x)
  l = size(rbfi.rbf_weights,2)

  for j in 1:l
    for i in 1:k′
      rbfji = 0.0
      for q in axes(rbfi.rbf_weights,1)
        rbfji += rbfi.rbf_weights[q,j]*rbfi.rbf_basis(x.params[i],rbfi.x.params[q])
      end

      if !isempty(rbfi.monomial_weights)
        val_poly = rbfi.monomial_basis(x.params[i])
        for (q,val) in enumerate(val_poly)
          rbfji += rbfi.monomial_weights[q,j]*val
        end
      end

      cache.data[j,i] = rbfji
    end
  end
end

function get_at_domain(s::Snapshots,i::Interpolation)
  dofs = get_interpolation_dofs(i)
  get_at_domain(s,dofs)
end

function get_at_domain(s::Snapshots,rows::AbstractVector)
  data = flatten(s)
  inds = get_inds_at_domain(s,rows)
  get_at_domain(data,inds)
end

function get_at_domain(s::SparseSnapshots,rowscols::Tuple)
  rows,cols = rowscols
  dof_map = get_dof_map(s)
  inds = sparsify_split_indices(rows,cols,dof_map)
  get_at_domain(s,inds)
end

function get_at_domain(data::AbstractArray,rows::AbstractVector)
  datav = view(data,rows,:)
  ConsecutiveParamArray(datav)
end

get_inds_at_domain(s,rows) = _inds_at_domain(get_dof_map(s),rows)
get_inds_at_domain(s::SparseSnapshots,rows) = rows

_inds_at_domain(dof_map::TrivialDofMap,rows) = rows

function _inds_at_domain(dof_map::AbstractDofMap,rows)
  vals = vec(dof_map)
  map(row -> findfirst(==(row),vals),rows)
end

# multi field

function EmptyInterpolation(a::BlockProjection)
  array = map(EmptyInterpolation,a.array)
  BlockInterpolation(array)
end

for f in (:DEIMInterpolation,:SOPTInterpolation)
  @eval begin
    function $f(red::HyperReduction,a::BlockProjection,trian,test)
      array = map(axes(a.array,1)) do i
        Interpolation(red,a.array[i],trian,test[i])
      end
      BlockInterpolation(array)
    end

    function $f(red::HyperReduction,a::BlockProjection,trian,trial,test)
      array = map(Iterators.product(axes(a.array)...)) do (i,j)
        Interpolation(red,a.array[i,j],trian,trial[j],test[i])
      end
      BlockInterpolation(array)
    end
  end
end

function RBFInterpolation(red::RBFHyperReduction,a::BlockProjection,s::BlockSnapshots)
  @check size(a) == size(s)
  array = map((ai,si) -> RBFInterpolation(red,ai,si),a.array,s.array)
  BlockInterpolation(array)
end

"""
    struct BlockInterpolation{I<:Interpolation,N} <: Interpolation
      interp::Array{I,N}
    end

Interpolations of a multi-field problem, one per block
"""
struct BlockInterpolation{I<:Interpolation,N} <: Interpolation
  interp::Array{I,N}
end

Base.ndims(a::BlockInterpolation) = ndims(a.interp)
Base.size(a::BlockInterpolation,args...) = size(a.interp,args...)
Base.axes(a::BlockInterpolation,args...) = axes(a.interp,args...)
Base.length(a::BlockInterpolation) = length(a.interp)
Base.eachindex(a::BlockInterpolation) = eachindex(a.interp)

Base.getindex(a::BlockInterpolation,i...) = a.interp[i...]
Base.setindex!(a::BlockInterpolation,v,i...) = (a.interp[i...] = v)

Arrays.testitem(a::BlockInterpolation) = first(a.interp)

Base.getindex(a::BlockInterpolation,i::Block) = getindex(a,i.n...)
Base.setindex!(a::BlockInterpolation,v,i::Block) = setindex!(a,v,i.n...)

for f in (:get_integration_cells,:get_cell_idofs,:get_interpolation_dofs)
  @eval begin
    function $f(a::BlockInterpolation)
      map($f,a.interp)
    end
  end
end

function get_at_domain(s::BlockSnapshots,i::BlockInterpolation)
  @check size(s) == size(i)
  mortar(map(get_at_domain,s.array,i.interp))
end