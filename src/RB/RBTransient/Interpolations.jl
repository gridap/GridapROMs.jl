"""
    get_indices_time(a::Interpolation) -> AbstractVector{Int}

Time steps selected by the (space-time) hyper-reduction `a`
"""
get_indices_time(a::Interpolation) = @notimplemented
get_itimes(a::Interpolation,ids::AbstractVector) = @notimplemented
get_locations(a::Interpolation,ids::Range2D) = @notimplemented
"""
    get_interpolation_style(a::Interpolation) -> InterpolationStyle

Whether `a` interpolates in space and time separately or jointly
"""
get_interpolation_style(a::Interpolation) = @notimplemented
get_itimes(a::Interpolation,ids::Range1D) = @check false "should not be here; need a Range2D"
get_locations(a::Interpolation,ids::Range1D) = get_locations(a,ids.parent)

RBSteady.interpolation_style(red::TransientDEIMHyperReduction) = DEIMInterpolation
RBSteady.interpolation_style(red::TransientSOPTHyperReduction) = SOPTInterpolation
RBSteady.interpolation_style(red::TransientRBFHyperReduction) = RBFInterpolation
RBSteady.interpolation_style(red::TimeAffineHyperReduction) = interpolation_style(red.reduction)

"""
    abstract type InterpolationStyle end

Structure of a space-time interpolation. Subtypes:

- [`KroneckerStyle`](@ref)
- [`SequentialStyle`](@ref)
"""
abstract type InterpolationStyle end

"""
    struct KroneckerStyle <: InterpolationStyle end

Space-time interpolation with independent spatial and temporal indices, as for
a [`KroneckerProjection`](@ref)
"""
struct KroneckerStyle <: InterpolationStyle end

"""
    struct SequentialStyle <: InterpolationStyle end

Space-time interpolation with jointly selected space-time indices, as for
a [`SequentialProjection`](@ref)
"""
struct SequentialStyle <: InterpolationStyle end

InterpolationStyle(x) = InterpolationStyle(typeof(x))
InterpolationStyle(::Type{T}) where T = @abstractmethod
InterpolationStyle(::Type{<:KroneckerProjection}) = KroneckerStyle()
InterpolationStyle(::Type{<:SequentialProjection}) = SequentialStyle()

# empty interpolation 

get_indices_time(a::EmptyInterpolation) = Int[]
get_itimes(a::EmptyInterpolation,ids::AbstractVector) = Int[]
get_locations(a::EmptyInterpolation,ids::Range2D) = range_2d(ids.axis1,Int[])
get_interpolation_style(a::EmptyInterpolation) = KroneckerStyle()

"""
    struct TransientInterpolation{A,B,C} <: Interpolation
      style::A
      interp_space::B
      indices_time::C
    end

Space-time interpolation: a spatial interpolation `interp_space`, and the selected
time steps `indices_time`
"""
struct TransientInterpolation{A,B,C} <: Interpolation
  style::A
  interp_space::B
  indices_time::C
end

RBSteady.get_integration_cells(a::TransientInterpolation) = get_integration_cells(a.interp_space)
RBSteady.get_cell_idofs(a::TransientInterpolation) = get_cell_idofs(a.interp_space)
RBSteady.get_interpolation_dofs(a::TransientInterpolation) = get_interpolation_dofs(a.interp_space)

function FESpaces.interpolate!(cache::AbstractArray,a::TransientInterpolation,b::AbstractArray)
  interpolate!(cache,a.interp_space,b)
end

get_interpolation_style(a::TransientInterpolation) = a.style
get_indices_time(a::TransientInterpolation) = a.indices_time

function get_itimes(i::TransientInterpolation,ids::AbstractVector)::Vector{Int}
  idsi = get_indices_time(i)
  filter(!isnothing,indexin(idsi,ids))
end

function get_itimes(i::TransientInterpolation,ids::Range2D)::Vector{Int}
  idsi = get_indices_time(i)
  filter(!isnothing,indexin(idsi,ids))
end

function get_locations(a::TransientInterpolation{KroneckerStyle},ids::Range2D)
  common_param_ids = ids.axis1
  common_time_ids = ids.axis2
  local_itime_ids = get_itimes(a,common_time_ids)
  locations = range_2d(common_param_ids,local_itime_ids,length(common_param_ids))
  return locations
end

function get_locations(a::TransientInterpolation{SequentialStyle},ids::Range2D)
  dofs = get_interpolation_dofs(a)
  slocations = get_iudof_to_idof(dofs)
  common_param_ids = ids.axis1
  common_time_ids = ids.axis2
  local_itime_ids = get_itimes(a,common_time_ids)
  tlocations = range_2d(common_param_ids,local_itime_ids,length(common_param_ids))
  return (slocations,tlocations)
end

# EIM interpolation

for (f,g) in zip((:DEIMInterpolation,:SOPTInterpolation),(:DEIM,:SOPT))
  @eval begin
    function RBSteady.$f(::TransientHyperReduction,a::TransientProjection,trian,test)
      style = InterpolationStyle(a)
      (rows,indices_time),interp = $g(a)
      factor = lu(interp)
      domain = IntegrationDomain(trian,test,rows)
      interp = GreedyInterpolation(factor,domain)
      TransientInterpolation(style,interp,indices_time)
    end

    function RBSteady.$f(::TransientHyperReduction,a::TransientProjection,trian,trial,test)
      style = InterpolationStyle(a)
      ((rows,cols),indices_time),interp = $g(a)
      factor = lu(interp)
      domain = IntegrationDomain(trian,trial,test,rows,cols)
      interp = GreedyInterpolation(factor,domain)
      TransientInterpolation(style,interp,indices_time)
    end

    function RBSteady.$f(red::TimeAffineHyperReduction,a::TransientProjection,trian,test)
      style = KroneckerStyle()
      aspace = get_projection_space(a)
      interp = $f(red.reduction,aspace,trian,test)
      indices_time = [1]
      TransientInterpolation(style,interp,indices_time)
    end

    function RBSteady.$f(red::TimeAffineHyperReduction,a::TransientProjection,trian,trial,test)
      style = KroneckerStyle()
      aspace = get_projection_space(a)
      interp = $f(red.reduction,aspace,trian,trial,test)
      indices_time = [1]
      TransientInterpolation(style,interp,indices_time)
    end
  end
end

# RBF interpolation

"""
    const TransientRBFInterpolation{A} = RBFInterpolation{A}
"""
const TransientRBFInterpolation{A} = RBFInterpolation{A}

for (T,f) in zip(
  (:KroneckerProjection,:SequentialProjection),
  (:get_at_kron_domain,:get_at_seq_domain)
  )
  @eval begin
    function RBSteady.RBFInterpolation(red::TransientRBFHyperReduction,a::$T,s::TransientSnapshots)
      strategy = RBSteady.interp_strategy(red)
      inds,interp = DEIM(a)
      factor = lu(interp)
      r = get_params(get_realisation(s))
      red_data = $f(s,inds...)
      coeff = parameterise(allocate_in_domain(a),r)
      ldiv!(coeff,factor,red_data)
      interp = Interpolator(r,coeff,strategy)
      RBFInterpolation(interp)
    end
  end
end

function RBSteady.get_at_domain(s::TransientSnapshots,i::Interpolation)
  dofs = get_interpolation_dofs(i)
  indices_time = get_indices_time(i)
  style = get_interpolation_style(i)
  if style isa KroneckerStyle
    get_at_kron_domain(s,dofs,indices_time)
  else
    get_at_seq_domain(s,dofs,indices_time)
  end
end

function RBSteady.get_at_domain(s::TransientSnapshots,i::GreedyInterpolation)
  dofs = get_interpolation_dofs(i)
  data = reshape(get_all_data(s),:,num_params(s)*num_times(s))
  datav = view(data,dofs,:)
  ConsecutiveParamArray(datav)
end

function RBSteady.get_at_domain(s::TransientSparseSnapshots,i::GreedyInterpolation)
  rows,cols = get_interpolation_dofs(i)
  dof_map = get_dof_map(s)
  dofs = sparsify_split_indices(rows,cols,dof_map)
  data = reshape(get_all_data(s),:,num_params(s)*num_times(s))
  datav = view(data,dofs,:)
  ConsecutiveParamArray(datav)
end

function get_at_kron_domain(
  s::TransientSnapshots,
  rows::AbstractVector{<:Integer},
  indices_time::AbstractVector{<:Integer}
  )

  data = flatten(s)
  inds = RBSteady.get_inds_at_domain(s,rows)
  datav = zeros(eltype(s),length(inds)*length(indices_time),num_params(s))
  for (j,itime) in enumerate(indices_time)
    for (i,id) in enumerate(inds)
      for k in 1:num_params(s)
        datav[(j-1)*length(inds)+i,k] = data[id,k,itime]
      end
    end
  end
  ConsecutiveParamArray(datav)
end

function get_at_seq_domain(
  s::TransientSnapshots,
  rows::AbstractVector{<:Integer},
  indices_time::AbstractVector{<:Integer}
  )

  @check length(rows) == length(indices_time)
  data = flatten(s)
  inds = RBSteady.get_inds_at_domain(s,rows)
  datav = zeros(eltype(s),length(inds),num_params(s))
  for i in CartesianIndices(datav)
    datav[i] = data[inds[i.I[1]],i.I[2],indices_time[i.I[1]]]
  end
  ConsecutiveParamArray(datav)
end

for f in (:get_at_kron_domain,:get_at_seq_domain)
  @eval begin
    function $f(
      s::TransientSparseSnapshots,
      rowscols::Tuple,
      indices_time::AbstractVector{<:Integer}
      )

      rows,cols = rowscols
      dof_map = get_dof_map(s)
      inds = sparsify_split_indices(rows,cols,dof_map)
      $f(s,inds,indices_time)
    end
  end
end

# iurow_to_irow[id of a unique row] = ids of the entries of that row
# e.g. get_iurow_to_irow([1,10,100,10]) = [[1],[2,4],[3],[2,4]]
function get_iurow_to_irow(rows::AbstractVector)
  isempty(rows) && return Table(Int32[],Int32[1])
  rows_to_count = zeros(Int32,maximum(rows))
  for row in rows
    rows_to_count[row] += 1
  end

  ptrs = Vector{Int32}(undef,length(rows)+1)
  for (irow,row) in enumerate(rows)
    ptrs[irow+1] = rows_to_count[row]
  end
  length_to_ptrs!(ptrs)

  data = Vector{Int32}(undef,ptrs[end]-1)
  for (irow,row) in enumerate(rows)
    pini = ptrs[irow]
    count = 0
    for (jrow,_row) in enumerate(rows)
      if _row == row
        count += 1
        data[pini+count-1] = jrow
      end
    end
  end

  return Table(data,ptrs)
end

function get_iurowcol_to_irowcol(
  rows::AbstractVector,
  cols::AbstractVector,
  nrows::Int=(isempty(rows) ? 0 : maximum(rows))
  )

  @assert length(rows) == length(cols)
  isempty(rows) && return Table(Int32[],Int32[1])

  rowcols_to_count = zeros(Int32,maximum(rows)+nrows*(maximum(cols)-1))
  for (row,col) in zip(rows,cols)
    rowcols_to_count[row+nrows*(col-1)] += 1
  end

  ptrs = Vector{Int32}(undef,length(rows)+1)
  for (irowcol,rowcol) in enumerate(zip(rows,cols))
    row,col = rowcol
    ptrs[irowcol+1] = rowcols_to_count[row+nrows*(col-1)]
  end
  length_to_ptrs!(ptrs)

  data = Vector{Int32}(undef,ptrs[end]-1)
  for (irowcols,rowcols) in enumerate(zip(rows,cols))
    row,col = rowcols
    pini = ptrs[irowcols]
    count = 0
    for (jrowcols,_rowcols) in enumerate(zip(rows,cols))
      _row,_col = _rowcols
      if _row == row && _col == col
        count += 1
        data[pini+count-1] = jrowcols
      end
    end
  end

  return Table(data,ptrs)
end

function get_iudof_to_idof(rows::AbstractVector)
  get_iurow_to_irow(rows)
end

function get_iudof_to_idof(rowcols::Tuple{<:AbstractVector,<:AbstractVector})
  rows,cols = rowcols
  get_iurowcol_to_irowcol(rows,cols)
end

# multi field

function RBSteady.RBFInterpolation(red::TransientRBFHyperReduction,a::BlockProjection,s::BlockSnapshots)
  @check size(a) == size(s)
  array = map((ai,si) -> RBFInterpolation(red,ai,si),a.array,s.array)
  BlockInterpolation(array)
end

function get_interpolation_style(a::BlockInterpolation)
  i = findfirst(itp -> itp isa TransientInterpolation,a.interp)
  isnothing(i) ? KroneckerStyle() : get_interpolation_style(a.interp[i])
end

function get_indices_time(a::BlockInterpolation)
  union(map(get_indices_time,a.interp)...)
end

function get_itimes(a::BlockInterpolation,ids::Vector)
  map(itp -> get_itimes(itp,ids),a.interp)
end

function get_itimes(a::BlockInterpolation,ids::Range2D)
  map(itp -> get_itimes(itp,ids),a.interp)
end

function get_locations(a::BlockInterpolation,ids::Range2D)
  map(itp -> get_locations(itp,ids),a.interp)
end