"""
    abstract type AbstractDofMap{D,Ti} <: AbstractArray{Ti,D} end

Type representing an indexing strategy for FE quantitites (e.g. FE vectors such as
FE solutions and residuals, or FE sparse matrices such as FE Jacobians). Subtypes:

- [`VectorDofMap`](@ref)
- [`PermuteBlocksDofMap`](@ref)
- [`TrivialSparseMatrixDofMap`](@ref)
- [`SparseMatrixDofMap`](@ref)
"""
abstract type AbstractDofMap{D,Ti} <: AbstractArray{Ti,D} end

"""
    const TrivialDofMap{Ti} = AbstractDofMap{1,Ti}
"""
const TrivialDofMap{Ti} = AbstractDofMap{1,Ti}

Base.IndexStyle(i::AbstractDofMap) = IndexLinear()

function remove_masked_dofs(i::AbstractDofMap)
  i′ = collect(vec(i))
  deleteat!(i′,findall(iszero,i′))
  i′
end

"""
    struct VectorDofMap{D,I<:AbstractVector{<:Integer}} <: AbstractDofMap{D,Int32}
      size::Dims{D}
      bg_dof_to_act_dof::I
    end

Dof map intended for the reindexing of FE vectors (e.g. FE solutions or residuals).

Fields:

  - `size`: denotes the desired shape of the reindexed array
  - `bg_dof_to_act_dof`: vector mapping a background DOF to an active DOF. A
    background DOF lives on a `FESpace` defined on a background Cartesian mesh; an
    active DOF lives on a `FESpace` defined on an active mesh, which must occupy
    a portion of the background mesh. When the active mesh coincides with the
    background one, `bg_dof_to_act_dof` represents simply an identity map. If not,
    this means there are inactive DOFs in the background `FESpace`, which `bg_dof_to_act_dof`
    is responsible of masking.

More in detail, if `size = (n1,...,nD)`, we can think of this mapping as a function

  `n1 × ... × nD ⟶ {0,1,...,Nact}`

where `Nact` is the number of active DOFs. The output of this map is an index according
to which we reindex FE vectors. We follow the convention that, when indexed by zero,
the FE vectors return a zero. This is acceptable, since the FE vector does not
actually hold a value when indexed at an inactive DOF.
"""
struct VectorDofMap{D,Tv,A<:AbstractArray{Tv,D}} <: AbstractDofMap{D,Int32}
  indices::A
end

VectorDofMap(s::Dims) = VectorDofMap(LinearIndices(s))
VectorDofMap(l::Integer) = VectorDofMap((l,))
VectorDofMap(i::VectorDofMap) = i

Base.size(i::VectorDofMap) = size(i.indices)
Base.getindex(i::VectorDofMap,j::Integer) = getindex(i.indices,j)
Base.setindex!(i::VectorDofMap,v,j::Integer) = setindex!(i.indices,v,j)

"""
    struct PermuteBlocksDofMap{D,Tv,A,B<:MultiFieldFESpace} <: AbstractVector{AbstractDofMap{D,Tv}}
      indices::A
      space::B
    end

Vector of per-field [`AbstractDofMap`](@ref)s for a `MultiFieldFESpace` whose
`multi_field_style` is not the canonical `BlockMultiFieldStyle` expected by the
reduced-order machinery (e.g. `ConsecutiveMultiFieldStyle`). `permute_blocks`
reindexes a free-dof vector `x`, ordered according to `space`'s own style, into
a `BlockVector` ordered field-by-field, matching `indices`
"""
struct PermuteBlocksDofMap{D,Tv,A<:AbstractVector{<:AbstractArray{Tv,D}},B<:MultiFieldFESpace} <: AbstractVector{AbstractDofMap{D,Tv}}
  indices::A
  space::B
end

Base.size(i::PermuteBlocksDofMap) = size(i.indices)
Base.getindex(i::PermuteBlocksDofMap,j::Integer) = getindex(i.indices,j)
Base.setindex!(i::PermuteBlocksDofMap,v,j::Integer) = setindex!(i.indices,v,j)

"""
    permute_blocks(i::AbstractDofMap,x) -> AbstractArray

Reindexes `x` field-by-field according to `i` (see [`PermuteBlocksDofMap`](@ref)).
A no-op unless `i` is a `PermuteBlocksDofMap`
"""
permute_blocks(i::AbstractDofMap,x) = @abstractmethod

function permute_blocks(i::PermuteBlocksDofMap,x)
  map(1:num_fields(i.space)) do field
    restrict_to_field(i.space,x,field)
  end |> mortar
end

"""
    abstract type AbstractSparseDofMap{D,Ti} <: AbstractDofMap{D,Ti} end
"""
abstract type AbstractSparseDofMap{D,Ti} <: AbstractDofMap{D,Ti} end

"""
    struct TrivialSparseMatrixDofMap{A<:SparsityPattern} <: AbstractSparseDofMap{1,Int}
      sparsity::A
    end

Index map used to select the nonzero entries of a sparse matrix of sparsity `sparsity`
"""
struct TrivialSparseMatrixDofMap{A<:SparsityPattern} <: AbstractSparseDofMap{1,Int}
  sparsity::A
end

function TrivialSparseMatrixDofMap(args...)
  sparsity = SparsityPattern(args...)
  TrivialSparseMatrixDofMap(sparsity)
end

function TrivialDofMap(i::TrivialSparseMatrixDofMap)
  TrivialSparseMatrixDofMap(i.sparsity)
end

SparseDofMapStyle(i::TrivialSparseMatrixDofMap) = SparseDofMapIndexing()

Base.size(i::TrivialSparseMatrixDofMap) = (nnz(i.sparsity),)
Base.getindex(i::TrivialSparseMatrixDofMap,j::Integer) = j

get_sparsity(i::TrivialSparseMatrixDofMap) = i.sparsity

"""
    struct SparseMatrixDofMap{D,Ti,A<:SparsityPattern} <: AbstractSparseDofMap{D,Ti}
      d_sparse_dofs_to_sparse_dofs::Array{Ti,D}
      d_sparse_dofs_to_full_dofs::Array{Ti,D}
      sparsity::A
    end

Index map used to select the nonzero entries of a sparse matrix of sparsity `sparsity`.
The nonzero entries are sorted according to the field `d_sparse_dofs_to_sparse_dofs`
by default. For more details, check the function [`get_d_sparse_dofs_to_full_dofs`](@ref)
"""
struct SparseMatrixDofMap{D,Ti,A<:SparsityPattern} <: AbstractSparseDofMap{D,Ti}
  d_sparse_dofs_to_sparse_dofs::Array{Ti,D}
  d_sparse_dofs_to_full_dofs::Array{Ti,D}
  sparsity::A
end

Base.size(i::SparseMatrixDofMap) = size(i.d_sparse_dofs_to_sparse_dofs)

function Base.getindex(i::SparseMatrixDofMap,j::Integer)
  getindex(i.d_sparse_dofs_to_sparse_dofs,j)
end

function Base.setindex!(i::SparseMatrixDofMap,v,j::Integer)
  setindex!(i.d_sparse_dofs_to_sparse_dofs,v,j)
end

get_sparsity(i::SparseMatrixDofMap) = i.sparsity

for f in (:recast,:recast_indices,:recast_split_indices,:sparsify_indices)
  @eval begin
    $f(A::AbstractArray,i::AbstractDofMap) = A
    $f(A::AbstractArray,i::AbstractSparseDofMap) = $f(A,get_sparsity(i))
  end
end

function sparsify_split_indices(A::AbstractArray,B::AbstractArray,i::AbstractSparseDofMap)
  sparsify_split_indices(A,B,get_sparsity(i))
end

