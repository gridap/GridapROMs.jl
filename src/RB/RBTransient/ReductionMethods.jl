"""
    abstract type TransientReduction{A<:ReductionStyle,B<:AssembleOperator} <: Reduction{A,B} end

Abstract supertype for reduction methods in high-order (e.g. transient)
parametric problems.

Concrete subtypes:
- [`TimeMarchingReduction`](@ref) — wraps a steady `Reduction`; no temporal
  compression is applied (the ROM still time-steps).
- [`KroneckerReduction`](@ref) — builds a Kronecker (Tucker) product space
  from independent spatial and temporal reductions.
- [`SequentialReduction`](@ref) — uses TT-SVD (tensor-train) decomposition
  for the snapshot tensor.

Use the generic constructor `TransientReduction(args...; kwargs...)` to dispatch
to the appropriate subtype based on the arguments.
"""
abstract type TransientReduction{A<:ReductionStyle,B<:AssembleOperator} <: Reduction{A,B} end

"""
    struct TimeMarchingReduction{A,B} <: TransientReduction{A,B}
      reduction::Reduction{A,B}
    end

Wrapper for steady reduction methods in high order problems, such as transient ones. 
In practice, the resulting ROM will still need to run the time marching scheme, since 
no temporal reduction occurs.
"""
struct TimeMarchingReduction{A,B} <: TransientReduction{A,B}
  reduction::Reduction{A,B}
end

function TimeMarchingReduction(args...;kwargs...)
  reduction = Reduction(args...;kwargs...)
  TimeMarchingReduction(reduction)
end

function TimeMarchingReduction(coupling::AssembleOperator,args...;supr_tol=1e-2,kwargs...)
  reduction = TimeMarchingReduction(args...;kwargs...)
  SupremizerReduction(reduction,coupling,supr_tol)
end

RBSteady.CompressionStyle(r::TimeMarchingReduction) = CompressionStyle(r.reduction)
RBSteady.ReductionStyle(r::TimeMarchingReduction) = ReductionStyle(r.reduction)
RBSteady.NormStyle(r::TimeMarchingReduction) = NormStyle(r.reduction)
ParamDataStructures.num_params(r::TimeMarchingReduction) = num_params(r.reduction)

"""
    struct KroneckerReduction{A,B} <: TransientReduction{A,B}
      reductions::AbstractVector{<:Reduction}
    end

Wrapper for reduction methods in high order problems, such as transient ones. The
reduced subspaces are constructed as Kronecker product spaces
"""
struct KroneckerReduction{A,B} <: TransientReduction{A,B}
  reductions::AbstractVector{<:Reduction}
  function KroneckerReduction(reductions::AbstractVector{<:Reduction})
    A = typeof(ReductionStyle(first(reductions)))
    B = typeof(NormStyle(first(reductions)))
    new{A,B}(reductions)
  end
end

function KroneckerReduction(r::AbstractVector{<:LocalReduction})
  r′ = KroneckerReduction(get_reduction.(r))
  nc = num_centroids(first(r))
  LocalReduction(r′,nc)
end

RBSteady.CompressionStyle(r::KroneckerReduction) = CompressionStyle(first(r.reductions))
RBSteady.ReductionStyle(r::KroneckerReduction) = ReductionStyle(first(r.reductions))
RBSteady.NormStyle(r::KroneckerReduction) = NormStyle(first(r.reductions))
ParamDataStructures.num_params(r::KroneckerReduction) = num_params(first(r.reductions))

get_reduction_space(r::KroneckerReduction) = first(r.reductions)
get_reduction_time(r::KroneckerReduction) = last(r.reductions)

"""
    struct SequentialReduction{A,B} <: TransientReduction{A,B}
      reduction::Reduction{A,B}
    end

Wrapper for sequential reduction methods in high-order problems, e.g. TT-SVD in
transient applications
"""
struct SequentialReduction{A,B} <: TransientReduction{A,B}
  reduction::Reduction{A,B}
end

RBSteady.get_reduction(r::SequentialReduction) = r.reduction
RBSteady.CompressionStyle(r::SequentialReduction) = CompressionStyle(r.reduction)
RBSteady.ReductionStyle(r::SequentialReduction) = ReductionStyle(r.reduction)
RBSteady.NormStyle(r::SequentialReduction) = NormStyle(r.reduction)
ParamDataStructures.num_params(r::SequentialReduction) = num_params(r.reduction)

function SequentialReduction(r::LocalReduction)
  r′ = SequentialReduction(get_reduction(r))
  nc = num_centroids(r)
  LocalReduction(r′,nc)
end

"""
    struct PetrovTimeDerivative{A,N} <: PGStrategy
      combination::CombinationOrder{A,N}
    end

A [`PGStrategy`](@ref) for transient problems: the test basis is the discrete time
derivative of the trial basis, obtained by applying `combination` (the
`TimeCombination` of the time-marching scheme) to it. Intended only for genuinely
second-order-in-time (oscillatory) problems; using it together with a
`SupremizerReduction` raises an error, since saddle-point problems requiring
stabilization (e.g. Stokes, Navier-Stokes) must use [`LSPG`](@ref) or supremizer
enrichment instead
"""
struct PetrovTimeDerivative{A,N} <: PGStrategy
  combination::CombinationOrder{A,N}
end

"""
    struct TransientPetrovGalerkinReduction{S,A,B,R<:Reduction{A,B}} <: TransientReduction{A,B}
      reduction::R
      strategy::S
    end

The transient counterpart of `PetrovGalerkinReduction`, built via
`PetrovGalerkinReduction(reduction::TransientReduction;strategy=...)`. Defaults to
[`PetrovTimeDerivative`](@ref); pass `strategy=LSPG()` for the least-squares strategy
"""
struct TransientPetrovGalerkinReduction{S,A,B,R<:Reduction{A,B}} <: TransientReduction{A,B}
  reduction::R
  strategy::S
end

function TransientPetrovGalerkinReduction(reduction::SupremizerReduction,strategy::PGStrategy)
  msg = """No need to compute supremizers when using a Petrov-Galerkin reduction, since Inf-Sup stability
  of the reduced problem is already achieved. The supremizer enrichment will be ignored"""
  @warn msg
  TransientPetrovGalerkinReduction(get_reduction(reduction),strategy)
end

function TransientPetrovGalerkinReduction(reduction::SupremizerReduction,strategy::PetrovTimeDerivative)
  msg = """For saddle-point problems requiring stabilization (e.g. Stokes, Navier-Stokes equations) do not
  use a Petrov-Galerkin reduction with a PetrovTimeDerivative strategy; either use a LSPG strategy or
  the supremizer enrichment"""
  @notimplemented msg
end

function TransientPetrovGalerkinReduction(args...;strategy=LSPG(),kwargs...)
  reduction = Reduction(args...;kwargs...)
  TransientPetrovGalerkinReduction(reduction,strategy)
end

function RBSteady.PetrovGalerkinReduction(reduction::TransientReduction;strategy=LSPG())
  TransientPetrovGalerkinReduction(reduction,strategy)
end

function RBSteady.PetrovGalerkinReduction(
  reduction::LocalReduction{<:Any,<:Any,<:TransientReduction};
  strategy=PetrovTimeDerivative()
  )

  TransientPetrovGalerkinReduction(reduction,strategy)
end

const TransientLSPGReduction{A,B,R<:Reduction{A,B}} = TransientPetrovGalerkinReduction{LSPG,A,B,R}

const TransientTDPGReduction{A,B,R<:Reduction{A,B}} = TransientPetrovGalerkinReduction{<:PetrovTimeDerivative,A,B,R}

RBSteady.get_reduction(r::TransientPetrovGalerkinReduction) = r.reduction
RBSteady.CompressionStyle(r::TransientPetrovGalerkinReduction) = CompressionStyle(r.reduction)
RBSteady.ReductionStyle(r::TransientPetrovGalerkinReduction) = ReductionStyle(r.reduction)
RBSteady.NormStyle(r::TransientPetrovGalerkinReduction) = NormStyle(r.reduction)
ParamDataStructures.num_params(r::TransientPetrovGalerkinReduction) = num_params(r.reduction)

# generic constructor

function TransientReduction(reduction::TransientReduction,args...;kwargs...)
  reduction
end

function TransientReduction(styles::AbstractVector{<:ReductionStyle},args...;kwargs...)
  reductions = map(s -> Reduction(s,args...;kwargs...),styles)
  KroneckerReduction(reductions)
end

function TransientReduction(tolranks::AbstractVector{<:Union{Int,Float64}},args...;kwargs...)
  reductions = map(t -> Reduction(t,args...;kwargs...),tolranks)
  KroneckerReduction(reductions)
end

function TransientReduction(tolrank::Union{Int,Float64},args...;dim=2,kwargs...)
  TransientReduction(Fill(tolrank,dim),args...;kwargs...)
end

function TransientReduction(red_style::ReductionStyle,args...;dim=2,kwargs...)
  TransientReduction(Fill(red_style,dim),args...;kwargs...)
end

function TransientReduction(red_style::TTSVDRanks,args...;kwargs...)
  reduction = Reduction(red_style,args...;kwargs...)
  SequentialReduction(reduction)
end

function TransientReduction(tolrank::Union{Vector{Int},Vector{Float64}},args...;kwargs...)
  reduction = Reduction(tolrank,args...;kwargs...)
  SequentialReduction(reduction)
end

function TransientReduction(coupling::AssembleOperator,args...;supr_tol=1e-2,kwargs...)
  reduction = TransientReduction(args...;kwargs...)
  SupremizerReduction(reduction,coupling,supr_tol)
end

function TransientReduction(strategy::PGStrategy,args...;kwargs...)
  TransientPetrovGalerkinReduction(args...;strategy=strategy,kwargs...)
end

@doc raw"""
    abstract type TransientHyperReduction{A} <: HyperReduction{A} end

Hyper-reduction strategies employed in high-order (e.g. transient) problems.

Every concrete subtype stores a [`TimeCombination`](@ref), which encodes the
way an ODE time-marching scheme combines contributions from different time
levels. See [`TimeCombination`](@ref) and [`CombinationOrder`](@ref) for
the full treatment; here we summarise the key idea for the simplest case.

### Theta method (first-order ODE)

Consider

```math
M \dot{u}(t) + A\, u(t) = f(t).
```

The ``\theta``-method reads

```math
M \frac{u_{n+1} - u_n}{\Delta t}
+ \theta\, A\, u_{n+1} + (1-\theta)\, A\, u_n
= f_{n+\theta},
```

which can be rewritten as the one-step scheme

```math
\left( \frac{1}{\Delta t} M + \theta\, A \right) u_{n+1}
=
\left( \frac{1}{\Delta t} M - (1-\theta)\, A \right) u_n
+ f_{n+\theta}.
```

Within the ROM framework the two operators ``A`` and ``M`` are associated
with distinct [`CombinationOrder`](@ref) indices (1 and 2 for a first-order
problem).  The [`TimeCombination`](@ref) object stores the scheme parameters
(``\theta``, ``\Delta t``, …) and the function [`get_coefficients`](@ref)
returns the per-order weights that combine snapshots from successive time
levels.  Higher-order schemes (Newmark / Generalized-α) follow the same
pattern with additional combination orders.
"""
abstract type TransientHyperReduction{A} <: HyperReduction{A} end

"""
    TransientHyperReduction(combination, args...; compression=:global, hypred_strategy=:deim, kwargs...)

Factory for transient high-dimensional hyper-reduction strategies.

Supported `hypred_strategy` values:

- `:deim`
- `:sopt`
- `:rbf`
- `:none` (aliases: `:no`, `:nohr`) -> [`TransientNoHyperReduction`](@ref)
- `:affine` -> [`TransientAffineHyperReduction`](@ref)
- `:time_affine` -> [`TimeAffineHyperReduction`](@ref)

When `compression=:local`, this dispatches to
[`TransientLocalHyperReduction`](@ref) with the selected strategy.
"""
function TransientHyperReduction(
  combination::TimeCombination,
  args...;
  compression=:global,
  hypred_strategy=:deim,
  kwargs...
  )

  if hypred_strategy in (:no,:none,:nohr)
    return TransientNoHyperReduction(combination)
  elseif hypred_strategy == :affine
    return TransientAffineHyperReduction(combination)
  elseif compression==:global
    reduction = TransientReduction(args...;kwargs...)
    if hypred_strategy==:deim
      return TransientDEIMHyperReduction(combination,reduction)
    elseif hypred_strategy==:sopt
      return TransientSOPTHyperReduction(combination,reduction)
    elseif hypred_strategy==:rbf
      return TransientRBFHyperReduction(combination,reduction)
    elseif hypred_strategy == :time_affine
      return TimeAffineHyperReduction(combination,reduction)
    else
      error("Unknown high-dimensional hyper-reduction strategy: $hypred_strategy")
    end
  else
    TransientLocalHyperReduction(combination,args...;hypred_strategy,kwargs...)
  end
end

function TransientHyperReduction(
  combination::TimeCombination,
  reduction::TransientReduction,
  args...;kwargs...
  )

  red_style = ReductionStyle(reduction)
  TransientHyperReduction(combination,red_style;kwargs...)
end

function TransientHyperReduction(
  reduction::TransientReduction,
  combination::TimeCombination;kwargs...
  )

  red_style = ReductionStyle(reduction)
  TransientDEIMHyperReduction(combination,red_style;kwargs...)
end

for T in (:SupremizerReduction,:TransientPetrovGalerkinReduction)
  @eval begin
    function TransientHyperReduction(combination::TimeCombination,reduction::$T,args...;kwargs...)
      TransientHyperReduction(combination,get_reduction(reduction),args...;kwargs...)
    end

    function TransientHyperReduction(reduction::$T,args...;kwargs...)
      TransientHyperReduction(get_reduction(reduction),args...;kwargs...)
    end
  end
end

function TransientHyperReduction(combination::TimeCombination,r::LocalReduction,args...;ncentroids=num_centroids(r),kwargs...)
  TransientLocalHyperReduction(combination,get_reduction(r),args...;ncentroids,kwargs...)
end

function TransientHyperReduction(r::LocalReduction,combination::TimeCombination;ncentroids=num_centroids(r),kwargs...)
  TransientLocalHyperReduction(combination,get_reduction(r);ncentroids,kwargs...)
end

"""
    get_time_combination(r::TransientHyperReduction) -> TimeCombination

Time combination of the time-marching scheme associated with `r`
"""
get_time_combination(r::TransientHyperReduction) = @abstractmethod

function TransientHyperReduction(
  combination::TimeCombination,
  reduction::TimeMarchingReduction,
  args...;
  kwargs...
  )

  hr = HyperReduction(reduction,args...;kwargs...)
  _replace_reduction(hr,combination)
end

"""
    abstract type TransientTrivialHyperReduction <: TransientHyperReduction{NoReductionStyle} end

Transient counterpart of [`TrivialHyperReduction`](@ref)
"""
abstract type TransientTrivialHyperReduction <: TransientHyperReduction{NoReductionStyle} end

RBSteady.get_reduction(r::TransientTrivialHyperReduction) = NoReduction()
RBSteady.ReductionStyle(r::TransientTrivialHyperReduction) = NoReductionStyle()
RBSteady.NormStyle(r::TransientTrivialHyperReduction) = EuclideanNorm()
ParamDataStructures.num_params(r::TransientTrivialHyperReduction) = 1

"""
    struct TransientNoHyperReduction <: TransientTrivialHyperReduction 
      combination::TimeCombination
    end

Reduction employed when the input data is independent with respect to the
considered realisation. Therefore, simply considering a number of parameters
equal to 1 suffices for this type of reduction
"""
struct TransientNoHyperReduction <: TransientTrivialHyperReduction 
  combination::TimeCombination
end

get_time_combination(r::TransientNoHyperReduction) = r.combination

"""
    struct TransientAffineHyperReduction <: TransientTrivialHyperReduction 
      combination::TimeCombination
    end

Reduction employed when transient reduced contributions are affine with
parameter-independent (μ-independent) structure. As in the no-hyper-reduction
case, this uses a single effective parameter sample (`num_params = 1`) for the
hyper-reduction stage.
"""
struct TransientAffineHyperReduction <: TransientTrivialHyperReduction 
  combination::TimeCombination
end

get_time_combination(r::TransientAffineHyperReduction) = r.combination

struct TimeMarchingTrivialHyperReduction{R<:TransientTrivialHyperReduction} <: TrivialHyperReduction
  reduction::R
end

"""
    struct TransientDEIMHyperReduction{A,R<:Reduction{A,EuclideanNorm}} <: TransientHyperReduction{A}

Transient hyper-reduction based on the Matrix Discrete Empirical Interpolation
Method (DEIM). Combines a spatial [`TransientReduction`](@ref) with a
[`TimeCombination`](@ref) encoding the ODE time-marching coefficients.

# Fields
- `reduction::R`: the underlying spatial reduction.
- `combination::TimeCombination`: time-marching combination.
"""
struct TransientDEIMHyperReduction{A,R<:Reduction{A,EuclideanNorm}} <: TransientHyperReduction{A}
  reduction::R
  combination::TimeCombination
end

function TransientDEIMHyperReduction(combination::TimeCombination,args...;kwargs...)
  reduction = TransientReduction(args...;kwargs...)
  TransientDEIMHyperReduction(reduction,combination)
end

RBSteady.get_reduction(r::TransientDEIMHyperReduction) = r.reduction
get_time_combination(r::TransientDEIMHyperReduction) = r.combination

"""
    struct TransientSOPTHyperReduction{A,R<:Reduction{A,EuclideanNorm}} <: TransientHyperReduction{A}

Transient hyper-reduction based on the SOPT (Second-Order Proper
Transformation) strategy. Stores a spatial [`TransientReduction`](@ref) and a
[`TimeCombination`](@ref).

# Fields
- `reduction::R`: the underlying spatial reduction.
- `combination::TimeCombination`: time-marching combination.
"""
struct TransientSOPTHyperReduction{A,R<:Reduction{A,EuclideanNorm}} <: TransientHyperReduction{A}
  reduction::R
  combination::TimeCombination
end

function TransientSOPTHyperReduction(combination::TimeCombination,args...;kwargs...)
  reduction = TransientReduction(args...;kwargs...)
  TransientSOPTHyperReduction(reduction,combination)
end

RBSteady.get_reduction(r::TransientSOPTHyperReduction) = r.reduction
get_time_combination(r::TransientSOPTHyperReduction) = r.combination

"""
    struct TransientRBFHyperReduction{A,R<:Reduction{A,EuclideanNorm}} <: TransientHyperReduction{A}

Transient hyper-reduction based on radial basis function (RBF) interpolation.
In addition to the spatial [`TransientReduction`](@ref) and
[`TimeCombination`](@ref), it stores an `AbstractRadialBasis` strategy that
governs the RBF kernel.

# Fields
- `reduction::R`: the underlying spatial reduction.
- `combination::TimeCombination`: time-marching combination.
- `strategy::AbstractRadialBasis`: radial basis function kernel (default `PHS()`).
"""
struct TransientRBFHyperReduction{A,R<:Reduction{A,EuclideanNorm}} <: TransientHyperReduction{A}
  reduction::R
  combination::TimeCombination
  strategy::AbstractRadialBasis
end

function TransientRBFHyperReduction(combination::TimeCombination,args...;strategy=PHS(),kwargs...)
  reduction = TransientReduction(args...;kwargs...)
  TransientRBFHyperReduction(reduction,combination,strategy)
end

RBSteady.get_reduction(r::TransientRBFHyperReduction) = r.reduction
RBSteady.interp_strategy(r::TransientRBFHyperReduction) = r.strategy
get_time_combination(r::TransientRBFHyperReduction) = r.combination

"""
    struct TimeAffineHyperReduction{A,R<:HyperReduction{A}} <: TransientHyperReduction{A}
      reduction::R
      combination::TimeCombination
    end

Hyper-reduction of a form independent of time. Snapshots are computed at the
first time step only, the temporal basis is constant, and the online assembly
only occurs at the first time step. The form may still depend on the parameter.

# Fields
- `reduction::R`: the spatial hyper-reduction.
- `combination::TimeCombination`: time-marching combination.
"""
struct TimeAffineHyperReduction{A,R<:HyperReduction{A}} <: TransientHyperReduction{A}
  reduction::R
  combination::TimeCombination
end

function TimeAffineHyperReduction(combination::TimeCombination,args...;kwargs...)
  reduction = HyperReduction(args...;kwargs...)
  TimeAffineHyperReduction(reduction,combination)
end

function TimeAffineHyperReduction(combination::TimeCombination,reduction::Reduction;kwargs...)
  style = ReductionStyle(reduction)
  TimeAffineHyperReduction(combination,style;nparams=num_params(reduction),kwargs...)
end

RBSteady.get_reduction(r::TimeAffineHyperReduction) = get_reduction(r.reduction)
get_time_combination(r::TimeAffineHyperReduction) = r.combination

# local

"""
    TransientLocalHyperReduction(args...;ncentroids=10,kwargs...) -> LocalReduction

Local version of a [`TransientHyperReduction`](@ref). See [`LocalReduction`](@ref)
"""
function TransientLocalHyperReduction(args...;ncentroids=10,kwargs...)
  reduction = TransientHyperReduction(args...;kwargs...)
  LocalReduction(reduction,ncentroids)
end

# utils

_steady_reduction(r::HyperReduction) = TimeMarchingReduction(get_reduction(r))
_replace_reduction(r::HyperReduction,c::TimeCombination) = _replace_reduction(r)
_replace_reduction(r::NoHyperReduction,c::TimeCombination) = TimeMarchingTrivialHyperReduction(TransientNoHyperReduction(c))
_replace_reduction(r::AffineHyperReduction,c::TimeCombination) = TimeMarchingTrivialHyperReduction(TransientAffineHyperReduction(c))
_replace_reduction(r::DEIMHyperReduction) = DEIMHyperReduction(_steady_reduction(r))
_replace_reduction(r::SOPTHyperReduction) = SOPTHyperReduction(_steady_reduction(r))
_replace_reduction(r::RBFHyperReduction) = RBFHyperReduction(_steady_reduction(r),r.strategy)