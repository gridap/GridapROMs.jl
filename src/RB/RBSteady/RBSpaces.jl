"""
    reduced_spaces(solver::RBSolver,feop::ParamOperator,s::AbstractSnapshots
      ) -> (RBSpace, RBSpace)

Computes the subspace of the test, trial `FESpace`s contained in the FE operator
`feop` by compressing the snapshots `s`
"""
function reduced_spaces(solver::RBSolver,feop::ParamOperator,s::AbstractSnapshots)
  red = get_state_reduction(solver)
  soff = select_snapshots(s,offline_params(solver))
  t = @timed reduced_trial,reduced_test = reduced_spaces(red,feop,soff)
  set_subspace_tracker!(solver,t)
  return reduced_trial,reduced_test
end

function reduced_spaces(red::Reduction,feop::ParamOperator,s::AbstractSnapshots)
  basis = reduced_basis(red,feop,s)
  reduced_trial = reduced_subspace(get_trial(feop),basis)
  reduced_test = reduced_subspace(get_test(feop),basis)
  return reduced_trial,reduced_test
end

function reduced_spaces(red::PetrovGalerkinReduction,feop::ParamOperator,s::AbstractSnapshots)
  @abstractmethod
end

function reduced_spaces(red::LSPGReduction,feop::ParamOperator,s::AbstractSnapshots)
  J = compute_jacobian(feop,s)
  trial_basis = reduced_basis(red,feop,s)
  test_basis = lspg(trial_basis,J)
  reduced_trial = reduced_subspace(get_trial(feop),trial_basis)
  reduced_test = reduced_subspace(get_test(feop),test_basis)
  return reduced_trial,reduced_test
end

"""
    reduced_basis(red::Reduction,s::AbstractSnapshots,args...) -> Projection

Computes the basis by compressing the snapshots `s`
"""
function reduced_basis(
  red::Reduction,
  s::AbstractSnapshots,
  args...
  )

  projection(red,s,args...)
end

function reduced_basis(
  red::Reduction{<:ReductionStyle,EuclideanNorm},
  feop::ParamOperator,
  s::AbstractSnapshots
  )

  reduced_basis(red,s)
end

function reduced_basis(
  red::Reduction,
  feop::ParamOperator,
  s::AbstractSnapshots
  )

  norm_matrix = assemble_operator(NormStyle(red),feop)
  reduced_basis(red,s,norm_matrix)
end

function reduced_basis(
  red::SupremizerReduction,
  feop::ParamOperator,
  s::AbstractSnapshots
  )

  norm_matrix = assemble_operator(NormStyle(red),feop)
  supr_matrix = assemble_operator(CouplingStyle(red),feop)
  basis = reduced_basis(get_reduction(red),s,norm_matrix)
  enrich!(red,basis,norm_matrix,supr_matrix)
  return basis
end

"""
    struct RBSpace{S<:FESpace} <: FESpace
      space::S
      subspace::Projection
    end

Reduced basis subspace of a `FESpace` in [`Gridap`](@ref)
"""
struct RBSpace{S<:FESpace} <: FESpace 
  space::S
  subspace::Projection
end

"""
    reduced_subspace(space::FESpace,basis::Projection) -> RBSpace

Constructs a [`RBSpace`](@ref) from a `FESpace` `space` and a projection `basis`
"""
function reduced_subspace(space::FESpace,basis::Projection)
  RBSpace(space,basis)
end

function Arrays.evaluate(r::RBSpace,args...)
  space = evaluate(get_fe_space(r),args...)
  reduced_subspace(space,get_reduced_subspace(r))
end

function Arrays.evaluate(r::RBSpace,::Nothing)
  space = evaluate(get_fe_space(r),nothing)
  reduced_subspace(space,get_reduced_subspace(r))
end

(U::RBSpace)(μ) = evaluate(U,μ)

FESpaces.get_fe_space(r::RBSpace) = r.space

"""
    get_reduced_subspace(r::RBSpace) -> Projection

Returns the [`Projection`](@ref) spanning the reduced subspace contained in `r`
"""
get_reduced_subspace(r::RBSpace) = r.subspace

get_basis(r::RBSpace) = get_basis(get_reduced_subspace(r))
get_norm_matrix(r::RBSpace) = get_norm_matrix(get_reduced_subspace(r))
num_fe_dofs(r::RBSpace) = num_free_dofs(get_fe_space(r))
num_reduced_dofs(r::RBSpace) = num_reduced_dofs(get_reduced_subspace(r))

FESpaces.get_triangulation(r::RBSpace) = get_triangulation(get_fe_space(r))
FESpaces.get_free_dof_ids(r::RBSpace) = get_free_dof_ids(get_fe_space(r))
FESpaces.get_dof_value_type(r::RBSpace) = get_dof_value_type(get_fe_space(r))
FESpaces.get_cell_dof_ids(r::RBSpace) = get_cell_dof_ids(get_fe_space(r))
FESpaces.get_cell_dof_ids(r::RBSpace,t::Triangulation) = get_cell_dof_ids(get_fe_space(r),t)
FESpaces.get_fe_basis(r::RBSpace) = get_fe_basis(get_fe_space(r))
FESpaces.get_trial_fe_basis(r::RBSpace) = get_trial_fe_basis(get_fe_space(r))
FESpaces.get_fe_dof_basis(r::RBSpace) = get_fe_dof_basis(get_fe_space(r))
FESpaces.ConstraintStyle(r::RBSpace) = ConstraintStyle(get_fe_space(r))
FESpaces.get_cell_isconstrained(r::RBSpace) = get_cell_isconstrained(get_fe_space(r))
FESpaces.get_cell_constraints(r::RBSpace) = get_cell_constraints(get_fe_space(r))
FESpaces.get_vector_type(r::RBSpace) = get_vector_type(get_fe_space(r))
FESpaces.get_dirichlet_dof_ids(r::RBSpace) = get_dirichlet_dof_ids(get_fe_space(r))
FESpaces.get_cell_is_dirichlet(r::RBSpace) = get_cell_is_dirichlet(get_fe_space(r))
FESpaces.num_dirichlet_tags(r::RBSpace) = num_dirichlet_tags(get_fe_space(r))
FESpaces.get_dirichlet_dof_tag(r::RBSpace) = get_dirichlet_dof_tag(get_fe_space(r))
FESpaces.get_dirichlet_dof_values(r::RBSpace) = get_dirichlet_dof_values(get_fe_space(r))
DofMaps.get_dof_map(r::RBSpace,args...) = get_dof_map(get_fe_space(r),args...)
DofMaps.get_sparse_dof_map(r1::RBSpace,r2::RBSpace,args...) = get_sparse_dof_map(get_fe_space(r1),get_fe_space(r2),args...)
ParamDataStructures.param_length(r::RBSpace) = param_length(get_fe_space(r))

function FESpaces.zero_free_values(r::RBSpace)
  f = get_fe_space(r)
  x = zero_free_values(f)
  x̂ = project(r,x)
  RBParamVector(x̂,x)
end

FESpaces.zero_dirichlet_values(r::RBSpace) = zero_dirichlet_values(get_fe_space(r))

function FESpaces.scatter_free_and_dirichlet_values(r::RBSpace,fv,dv)
  scatter_free_and_dirichlet_values(get_fe_space(r),fv.fe_data,dv)
end

function FESpaces.gather_free_and_dirichlet_values!(fv,dv,r::RBSpace,cv)
  gather_free_and_dirichlet_values!(fv.fe_data,dv,get_fe_space(r),cv)
end

for (f,f!) in zip((:project,:inv_project),(:project!,:inv_project!))
  @eval begin
    function $f(r::RBSpace,x::AbstractVector)
      $f(get_reduced_subspace(r),x)
    end

    function $f!(y,r::RBSpace,x::AbstractVector)
      $f!(y,get_reduced_subspace(r),x)
    end
  end
end

function project(r::RBSpace,a::RBParamVector)
  project!(a,r)
  return a.data
end

function project!(a::RBParamVector,r::RBSpace)
  project!(a.data,r,a.fe_data)
end

function inv_project(r::RBSpace,a::RBParamVector)
  inv_project!(a,r)
  return a.fe_data
end

function inv_project!(a::RBParamVector,r::RBSpace)
  inv_project!(a.fe_data,r,a.data)
end

function project(r::RBSpace,x::Projection,args...)
  galerkin_projection(r,x,args...)
end

function project(r1::RBSpace,x::Projection,r2::RBSpace,args...)
  galerkin_projection(r1,x,r2,args...)
end

function project!(cache,r::RBSpace,x::Projection,args...)
  galerkin_projection!(cache,r,x,args...)
end

function project!(cache,r1::RBSpace,x::Projection,r2::RBSpace,args...)
  galerkin_projection!(cache,r1,x,r2,args...)
end

function galerkin_projection(r::RBSpace,x)
  galerkin_projection(get_reduced_subspace(r),x)
end

function galerkin_projection(r1::RBSpace,x,r2::RBSpace,args...)
  galerkin_projection(get_reduced_subspace(r1),x,get_reduced_subspace(r2),args...)
end

function FESpaces.FEFunction(r::RBSpace,x̂::AbstractVector)
  x = inv_project(r,x̂)
  fe = get_fe_space(r)
  xdir = get_dirichlet_dof_values(fe)
  return FEFunction(fe,x,xdir)
end

"""
    const SingleFieldRBSpace{S<:SingleFieldFESpace} = RBSpace{S}

Reduced basis subspace of a `SingleFieldFESpace` in [`Gridap`](@ref)
"""
const SingleFieldRBSpace{S<:SingleFieldFESpace} = RBSpace{S}

"""
    const MultiFieldRBSpace{S<:MultiFieldFESpace} = RBSpace{S}

Reduced basis subspace of a `MultiFieldFESpace` in [`Gridap`](@ref)
"""
const MultiFieldRBSpace{S<:MultiFieldFESpace} = RBSpace{S}

function Base.getindex(r::MultiFieldRBSpace,i::Integer)
  mfe = get_fe_space(r)
  rsp = get_reduced_subspace(r)
  return reduced_subspace(mfe.spaces[i],rsp[i])
end

function Base.iterate(r::MultiFieldRBSpace,state=1)
  if state > num_fields(r)
    return nothing
  end
  mfe = get_fe_space(r)
  rsp = get_reduced_subspace(r)
  ri = reduced_subspace(mfe[state],rsp[state])
  return ri,state+1
end

MultiField.MultiFieldStyle(r::MultiFieldRBSpace) = MultiFieldStyle(get_fe_space(r))
MultiField.num_fields(r::MultiFieldRBSpace) = num_fields(get_fe_space(r))
Base.length(r::MultiFieldRBSpace) = num_fields(r)

function FESpaces.zero_free_values(r::MultiFieldRBSpace)
  data_blocks,fe_data_blocks = map(r) do ri
    fi = get_fe_space(ri)
    x = zero_free_values(fi)
    (project(ri,x),x)
  end |> tuple_of_arrays
  RBParamVector(mortar(data_blocks),mortar(fe_data_blocks))
end

"""
    lspg(a::Projection,J::AbstractMatrix) -> Projection

Builds the LSPG test [`Projection`](@ref) for a trial `Projection` `a`, given a
representative Jacobian `J` (see [`compute_jacobian`](@ref)). Dispatches on the type
of `a` to apply the preconditioned-supremizer construction (see [`LSPG`](@ref)) to
`NormedProjection`s (and `BlockProjection`s thereof), field-by-field for `BlockProjection`s
"""
function lspg(a::Projection,J::AbstractMatrix)
  maxrank = num_reduced_dofs(a)
  Ja = J*get_basis(a)
  ja = gram_schmidt(Ja;maxrank)
  # ja = complete_to_rank(ja,maxrank)
  GenericProjection(ja,get_dof_map(a))
end

function lspg(a::NormedProjection,J::AbstractMatrix)
  X = get_norm_matrix(a)
  P = lspg_prec(X)
  maxrank = num_reduced_dofs(a)
  PJa = supremizers(P,J,get_basis(a))
  pja = gram_schmidt(PJa;maxrank)
  # pja = complete_to_rank(pja,maxrank)
  proj = GenericProjection(pja,get_dof_map(a))
  NormedProjection(proj,X)
end

function lspg(a::BlockProjection,J::AbstractMatrix)
  Jblocks = blocks(J)
  array = map(1:blocksize(J,1)) do i
    local Jai = nothing
    maxrank = num_reduced_dofs(a[i])
    for j in 1:blocksize(J,2)
      Jaij = Jblocks[i,j]*get_basis(a[j])
      if isa(Jai,Nothing)
        Jai = gram_schmidt(Jaij;maxrank)
      else
        Jai = gram_schmidt(hcat(Jai,Jaij);maxrank)
      end
    end
    # Jai = complete_to_rank(Jai,maxrank)
    GenericProjection(Jai,get_dof_map(a[i]))
  end
  BlockProjection(array)
end

function lspg(a::BlockProjection{<:NormedProjection},J::AbstractMatrix)
  Jblocks = blocks(J)
  array = map(1:blocksize(J,1)) do i
    local PJai = nothing
    X = get_norm_matrix(a[i])
    P = lspg_prec(X)
    maxrank = num_reduced_dofs(a[i])
    for j in 1:blocksize(J,2)
      PJaij = supremizers(P,Jblocks[i,j],get_basis(a[j]))
      if isa(PJai,Nothing)
        PJai = gram_schmidt(PJaij;maxrank)
      else
        PJai = gram_schmidt(hcat(PJai,PJaij);maxrank)
      end
    end
    # PJai = complete_to_rank(PJai,maxrank)
    proj = GenericProjection(PJai,get_dof_map(a[i]))
    NormedProjection(proj,X)
  end
  BlockProjection(array)
end

# Instead of inverting the norm matrix, we use a diagonal preconditioner. References:
# 10.1016/j.cma.2018.06.035
# 10.1137/22M1509114
function lspg_prec(X::AbstractMatrix)
  Diagonal(diag(X))
end

function compute_jacobian(feop::ParamOperator,s::AbstractSnapshots)
  r = get_realisation(s)
  x = get_param_data(s)
  jacobian(feop,r,x)
end