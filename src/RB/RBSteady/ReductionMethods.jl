"""
    abstract type ReductionStyle end

Type indicating the reduction strategy to employ.

Subtypes:

- [`PSVDRank`](@ref)
- [`TTSVDRanks`](@ref)
"""
abstract type ReductionStyle end

ReductionStyle(args...;kwargs...) = @abstractmethod

"""
    struct NoReductionStyle <: ReductionStyle end

Reduction style of a [`NoReduction`](@ref)
"""
struct NoReductionStyle <: ReductionStyle end

"""
    struct PSVDRank <: ReductionStyle
      opts::LRAOptions
    end

Struct employed when the chosen reduction algorithm is a probabilistic POD that
leverages the package `LowRankApprox`. The field `opts` specifies the
options needed to run the randomized POD
"""
struct PSVDRank <: ReductionStyle
  opts::LRAOptions
end

function PSVDRank(tol::Float64;maxdet_tol=0.,sketch_randn_niter=1,sketch=:sprn,kwargs...)
  opts = LRAOptions(;rtol=tol,maxdet_tol,sketch_randn_niter,sketch)
  return PSVDRank(opts)
end

function PSVDRank(rank::Int;maxdet_tol=0.,sketch_randn_niter=1,sketch=:sprn,kwargs...)
  opts = LRAOptions(;rank=rank,maxdet_tol,sketch_randn_niter,sketch)
  return PSVDRank(opts)
end

"""
    struct TTSVDRanks <: ReductionStyle
      style::Vector{<:ReductionStyle}
    end

Struct employed when the chosen reduction algorithm is a TTSVD, with reduction
algorithm at each step specified in the vector of reduction styles `style`. Check
[this](https://doi.org/10.1137/090752286) reference for more details on the TTSVD algorithm
"""
struct TTSVDRanks <: ReductionStyle
  style::Vector{<:ReductionStyle}
end

function TTSVDRanks(tols::AbstractVector{T},args...;kwargs...) where T<:AbstractFloat
  d = length(tols)
  dtols = map(ε -> ε*d^(-1/d),tols)
  style = map(tol -> ReductionStyle(tol,args...;kwargs...),dtols)
  TTSVDRanks(style)
end

function TTSVDRanks(tolrank::AbstractVector{<:Real},args...;kwargs...) 
  style = map(rank -> ReductionStyle(rank,args...;kwargs...),tolrank)
  TTSVDRanks(style)
end

function TTSVDRanks(tolrank::Union{Float64,Int},D=3,args...;kwargs...)
  TTSVDRanks(fill(tolrank,D),args...;kwargs...)
end

ReductionStyle(tolrank::Union{Float64,Int};kwargs...) = PSVDRank(tolrank;kwargs...)
ReductionStyle(tolrank::AbstractVector;kwargs...) = TTSVDRanks(tolrank;kwargs...)

Base.size(r::TTSVDRanks) = (length(r.style),)
Base.getindex(r::TTSVDRanks,i::Integer) = r.style[i]
Base.iterate(r::TTSVDRanks,state...) = iterate(r.style,state...)
Base.lastindex(r::TTSVDRanks) = lastindex(r.style)

abstract type CompressionStyle end
struct GlobalCompression <: CompressionStyle end
struct LocalCompression <: CompressionStyle end

include("EnergyNorms.jl")

"""
    abstract type Reduction{A<:ReductionStyle,B<:AssembleOperator} end

Type indicating the reduction strategy to employ, and the [`AssembleOperator`](@ref)
(e.g. [`EuclideanNorm`](@ref), [`L2`](@ref), [`H1`](@ref), or a [`BlockOperator`](@ref)
of these) with respect to which the reduction should occur.

Subtypes:

- [`NoReduction`](@ref)
- [`DirectReduction`](@ref)
- [`GreedyReduction`](@ref)
- [`SupremizerReduction`](@ref)
- [`PetrovGalerkinReduction`](@ref)
- [`HyperReduction`](@ref)
- [`TransientReduction`](@ref)
"""
abstract type Reduction{A<:ReductionStyle,B<:AssembleOperator} end

"""
    struct NoReduction <: Reduction{NoReductionStyle,EuclideanNorm} end

Trivial reduction: the snapshots are not compressed
"""
struct NoReduction <: Reduction{NoReductionStyle,EuclideanNorm} end

"""
    abstract type DirectReduction{A,B} <: Reduction{A,B} end

Type representing direct reduction methods, e.g. truncated POD, TTSVD, etc.

Subtypes:

- [`PODReduction`](@ref)
- [`TTSVDReduction`](@ref)
"""
abstract type DirectReduction{A,B} <: Reduction{A,B} end
"""
    abstract type GreedyReduction{A,B} <: Reduction{A,B} end

Type representing greedy reduction methods, which select the snapshots adaptively.
Subtypes:

- [`AdaptiveReduction`](@ref)
"""
abstract type GreedyReduction{A,B} <: Reduction{A,B} end

"""
    get_reduction(r::Reduction) -> Reduction

Reduction wrapped by `r` (e.g. by a [`SupremizerReduction`](@ref), a
[`LocalReduction`](@ref) or a [`HyperReduction`](@ref)), or `r` itself
"""
get_reduction(r::Reduction) = r
CompressionStyle(r::Reduction) = GlobalCompression()
ReductionStyle(r::Reduction) = @abstractmethod
NormStyle(r::Reduction) = @abstractmethod
ParamDataStructures.num_params(r::Reduction) = @abstractmethod

"""
    struct PODReduction{A,B} <: DirectReduction{A,B}
      red_style::A
      norm_style::B
      nparams::Int
    end

Reduction by means of a truncated POD. The field `nparams` indicates the number
of parameters selected for the computation of the snapshots
"""
struct PODReduction{A<:ReductionStyle,B<:AssembleOperator} <: DirectReduction{A,B}
  red_style::A
  norm_style::B
  nparams::Int
end

function PODReduction(red_style::ReductionStyle,norm_style::AssembleOperator=EuclideanNorm();nparams=50)
  nparams = max(1,nparams)
  PODReduction(red_style,norm_style,nparams)
end

function PODReduction(tolrank::Union{Float64,Int},args...;nparams=50,kwargs...)
  red_style = ReductionStyle(tolrank;kwargs...)
  PODReduction(red_style,args...;nparams)
end

ReductionStyle(r::PODReduction) = r.red_style
NormStyle(r::PODReduction) = r.norm_style
ParamDataStructures.num_params(r::PODReduction) = r.nparams

"""
    struct TTSVDReduction{B} <: DirectReduction{TTSVDRanks,B}
      red_style::TTSVDRanks
      norm_style::B
      nparams::Int
    end

Reduction by means of a TTSVD. The field `nparams` indicates the number
of parameters selected for the computation of the snapshots
"""
struct TTSVDReduction{B} <: DirectReduction{TTSVDRanks,B}
  red_style::TTSVDRanks
  norm_style::B
  nparams::Int
end

function TTSVDReduction(red_style::ReductionStyle,norm_style::AssembleOperator=EuclideanNorm();nparams=50)
  TTSVDReduction(red_style,norm_style,nparams)
end

function TTSVDReduction(tolrank,args...;nparams=50,kwargs...)
  red_style = TTSVDRanks(tolrank;kwargs...)
  TTSVDReduction(red_style,args...;nparams)
end

Base.size(r::TTSVDReduction) = (length(r.red_style.style),)
Base.getindex(r::TTSVDReduction,i::Integer) = Reduction(r.red_style[i],r.norm_style;nparams=r.nparams)

ReductionStyle(r::TTSVDReduction) = r.red_style
NormStyle(r::TTSVDReduction) = r.norm_style
ParamDataStructures.num_params(r::TTSVDReduction) = r.nparams

"""
    struct LocalReduction{A,B,R<:Reduction{A,B}} <: Reduction{A,B}
      reduction::R
      ncentroids::Int
    end

Local version of `reduction`: the snapshots are clustered in `ncentroids` clusters of
the parameter space with k-means, and each cluster is reduced separately. Obtained with
the keyword `compression=:local` in [`Reduction`](@ref) and [`HyperReduction`](@ref)
"""
struct LocalReduction{A,B,R<:Reduction{A,B}} <: Reduction{A,B}
  reduction::R
  ncentroids::Int
  function LocalReduction(
    reduction::R,
    ncentroids::Int
    ) where {A,B,R<:Reduction{A,B}}
    
    nparams = num_params(reduction)
    new{A,B,R}(reduction,min(ncentroids,nparams))
  end
end

function LocalReduction(r::LocalReduction,ncentroids::Int)
  LocalReduction(get_reduction(r),ncentroids)
end

function LocalReduction(args...;ncentroids=10,kwargs...)
  reduction = Reduction(args...;kwargs...)
  LocalReduction(reduction,ncentroids)
end

num_centroids(r::LocalReduction) = r.ncentroids
get_reduction(r::LocalReduction) = r.reduction
CompressionStyle(r::LocalReduction) = LocalCompression()
ReductionStyle(r::LocalReduction) = ReductionStyle(get_reduction(r))
NormStyle(r::LocalReduction) = NormStyle(get_reduction(r))
ParamDataStructures.num_params(r::LocalReduction) = num_params(get_reduction(r))

"""
    struct SupremizerReduction{A,B,R<:Reduction{A,B}} <: Reduction{A,B}
      reduction::R
      coupling::AssembleOperator
      supr_tol::Float64
    end

Wrapper for reduction methods `reduction` that require an additional step of
stabilization, by means of a supremizer enrichment. Check [this](https://doi.org/10.1002/nme.4772)
for more details in a steady setting, and [this](https://doi.org/10.1137/22M1509114) for
more details in a transient setting. The fields `coupling` and `supr_tol` (which
is only needed only in transient applications) are respectively the supremizing
operator (a [`CouplingStyle`](@ref), e.g. [`DivCoupling`](@ref), or a
[`BlockOperator`](@ref) of these) and the tolerance involved in the enrichment.
For a saddle point problem with a Jacobian of the form

[ A   Bᵀ
  B   0 ]

this operator is given by the bilinear form representing the matrix Bᵀ.
"""
struct SupremizerReduction{A,B,R<:Reduction{A,B}} <: Reduction{A,B}
  reduction::R
  coupling::AssembleOperator
  supr_tol::Float64
end

function SupremizerReduction(coupling::AssembleOperator,args...;supr_tol=1e-2,kwargs...)
  reduction = Reduction(args...;kwargs...)
  SupremizerReduction(reduction,coupling,supr_tol)
end

CouplingStyle(r::SupremizerReduction) = r.coupling
get_supr_tol(r::SupremizerReduction) = r.supr_tol

get_reduction(r::SupremizerReduction) = r.reduction
CompressionStyle(r::SupremizerReduction) = CompressionStyle(get_reduction(r))
ReductionStyle(r::SupremizerReduction) = ReductionStyle(get_reduction(r))
NormStyle(r::SupremizerReduction) = NormStyle(get_reduction(r))
ParamDataStructures.num_params(r::SupremizerReduction) = num_params(get_reduction(r))

"""
    abstract type PGStrategy end

Strategy for building the test space of a [`PetrovGalerkinReduction`](@ref). Subtypes:

- [`LSPG`](@ref)
- `PetrovTimeDerivative` (transient only)
"""
abstract type PGStrategy end

"""
    struct LSPG <: PGStrategy end

Least-squares Petrov-Galerkin strategy: the test basis is `J * Φ`, where `Φ`
is the trial basis and `J` the Jacobian, exactly, without ever assembling it
online. Since `J`'s own empirical (DEIM/SOPT/RBF) hyper-reduction already
compresses it into a fixed set of modes, every quantity built from this test
space is bilinear in the (ordinary, unchanged) hyper-reduction coefficients of
the Jacobian/residual contributions it is built from; see `src/RB/RBSteady/lspg.jl`
for the offline cross-contraction and online combination this leads to
"""
struct LSPG <: PGStrategy end

"""
    struct PetrovGalerkinReduction{S,A,B,R<:Reduction{A,B}} <: Reduction{A,B}
      reduction::R
      strategy::S
    end

A `Reduction` whose test space is built from the trial `reduction` according to a
[`PGStrategy`](@ref) `strategy` (`LSPG` by default), guaranteeing inf-sup stability of
the reduced problem without supremizer enrichment. Building one from a
`SupremizerReduction` drops the enrichment (with a warning), since it is no longer needed
"""
struct PetrovGalerkinReduction{S,A,B,R<:Reduction{A,B}} <: Reduction{A,B}
  reduction::R
  strategy::S
end

function PetrovGalerkinReduction(reduction::Reduction;strategy=LSPG())
  PetrovGalerkinReduction(reduction,strategy)
end

function PetrovGalerkinReduction(reduction::SupremizerReduction,args...;kwargs...)
  @warn "No need to compute supremizers when using a Petrov-Galerkin reduction, since Inf-Sup stability
  of the reduced problem is already achieved. The supremizer enrichment will be ignored"
  PetrovGalerkinReduction(get_reduction(reduction);kwargs...)
end

function PetrovGalerkinReduction(args...;strategy=LSPG(),kwargs...)
  reduction = Reduction(args...;kwargs...)
  PetrovGalerkinReduction(reduction,strategy)
end

const LSPGReduction{A,B,R<:Reduction{A,B}} = PetrovGalerkinReduction{LSPG,A,B,R}

get_reduction(r::PetrovGalerkinReduction) = r.reduction
CompressionStyle(r::PetrovGalerkinReduction) = CompressionStyle(get_reduction(r))
ReductionStyle(r::PetrovGalerkinReduction) = ReductionStyle(get_reduction(r))
NormStyle(r::PetrovGalerkinReduction) = NormStyle(get_reduction(r))
ParamDataStructures.num_params(r::PetrovGalerkinReduction) = num_params(get_reduction(r))

# generic constructor

function Reduction(
  red_style::ReductionStyle,
  args...;
  compression=:global,
  ncentroids=10,
  kwargs...
  )

  if compression==:global
    PODReduction(red_style,args...;kwargs...)
  else
    LocalReduction(red_style,args...;ncentroids,kwargs...)
  end
end

function Reduction(
  red_style::TTSVDRanks,
  args...;
  compression=:global,
  ncentroids=10,
  kwargs...
  )

  if compression==:global
    TTSVDReduction(red_style,args...;kwargs...)
  else
    LocalReduction(red_style,args...;ncentroids,kwargs...)
  end
end

"""
    Reduction(tolrank,norm::AssembleOperator=EuclideanNorm();nparams=50,compression=:global,ncentroids=10) -> Reduction
    Reduction(coupling::CouplingStyle,tolrank,norm;kwargs...) -> SupremizerReduction

Builds the reduction of `nparams` snapshots, orthonormal in `norm`:

- a truncated POD ([`PODReduction`](@ref)) when `tolrank` is a tolerance (`Float64`)
  or a rank (`Int`)
- a TT-SVD ([`TTSVDReduction`](@ref)) when `tolrank` is a vector of tolerances (or
  ranks), one per dimension of the snapshots
- a [`LocalReduction`](@ref) with `ncentroids` clusters when `compression=:local`
- a [`SupremizerReduction`](@ref) when the first argument is a coupling
"""
function Reduction(
  tolrank::Union{Float64,Int,AbstractVector},
  args...;
  compression=:global,
  nparams=50,
  ncentroids=10,
  kwargs...
  )

  red_style = ReductionStyle(tolrank;kwargs...)
  Reduction(red_style,args...;compression,nparams,ncentroids)
end

function Reduction(reduction::Reduction,args...;kwargs...)
  reduction
end

function Reduction(coupling::AssembleOperator,args...;kwargs...)
  SupremizerReduction(coupling,args...;kwargs...)
end

function Reduction(strategy::PGStrategy,args...;kwargs...)
  PetrovGalerkinReduction(args...;strategy=strategy,kwargs...)
end

"""
    abstract type HyperReduction{A} <: Reduction{A,EuclideanNorm} end

Type representing a hyper-reduction approximation of residuals/Jacobians of a
differential problem. Orthogonality with respect to a norm other than the euclidean
is not required for this reduction type.

Subtypes:

- [`DEIMHyperReduction`](@ref)
- [`RBFHyperReduction`](@ref)
- [`TransientHyperReduction`](@ref)
"""
abstract type HyperReduction{A<:ReductionStyle} <: Reduction{A,EuclideanNorm} end

"""
    HyperReduction(args...;compression=:global,hypred_strategy=:deim,kwargs...) -> HyperReduction

Builds a steady hyper-reduction strategy. `args` and `kwargs` define the underlying
[`Reduction`](@ref) (e.g. a tolerance and the number of snapshots `nparams`), or `args`
is the state reduction, whose tolerance (or rank) is inherited. Supported values of
`hypred_strategy`:

- `:deim` -> [`DEIMHyperReduction`](@ref)
- `:sopt` -> [`SOPTHyperReduction`](@ref)
- `:rbf` -> [`RBFHyperReduction`](@ref)
- `:none` (aliases: `:no`, `:nohr`) -> [`NoHyperReduction`](@ref)
- `:affine` -> [`AffineHyperReduction`](@ref)

When `compression=:local`, the output is a [`LocalHyperReduction`](@ref)
"""
function HyperReduction(args...;compression=:global,hypred_strategy=:deim,kwargs...)
  if hypred_strategy in (:no,:none,:nohr)
    return NoHyperReduction()
  elseif hypred_strategy == :affine
    return AffineHyperReduction()
  elseif compression == :global
    reduction = Reduction(args...;kwargs...)
    if hypred_strategy == :deim
      return DEIMHyperReduction(reduction)
    elseif hypred_strategy == :sopt
      return SOPTHyperReduction(reduction)
    elseif hypred_strategy == :rbf
      return RBFHyperReduction(reduction)
    else
      error("Unknown hyper-reduction strategy: $hypred_strategy")
    end
  else
    return LocalHyperReduction(args...;hypred_strategy,kwargs...)
  end
end

function HyperReduction(reduction::Reduction;kwargs...)
  red_style = ReductionStyle(reduction)
  HyperReduction(red_style;kwargs...)
end

function HyperReduction(reduction::SupremizerReduction,args...;kwargs...)
  HyperReduction(get_reduction(reduction),args...;kwargs...)
end

function HyperReduction(reduction::PetrovGalerkinReduction,args...;kwargs...)
  HyperReduction(get_reduction(reduction),args...;kwargs...)
end

function HyperReduction(reduction::LocalReduction;kwargs...)
  red_style = ReductionStyle(reduction)
  LocalHyperReduction(red_style;ncentroids=num_centroids(reduction),kwargs...)
end

ReductionStyle(r::HyperReduction) = ReductionStyle(get_reduction(r))
ParamDataStructures.num_params(r::HyperReduction) = num_params(get_reduction(r))

"""
    abstract type TrivialHyperReduction <: HyperReduction{NoReductionStyle} end

Hyper-reductions that do not compress residuals and Jacobians. Subtypes:

- [`NoHyperReduction`](@ref)
- [`AffineHyperReduction`](@ref)
"""
abstract type TrivialHyperReduction <: HyperReduction{NoReductionStyle} end

get_reduction(r::TrivialHyperReduction) = NoReduction()
ParamDataStructures.num_params(r::TrivialHyperReduction) = 1

"""
    struct NoHyperReduction <: TrivialHyperReduction end

No hyper-reduction: residuals and Jacobians are assembled on the whole domain online,
and then projected onto the reduced subspaces
"""
struct NoHyperReduction <: TrivialHyperReduction end

"""
    struct AffineHyperReduction <: TrivialHyperReduction end

Residuals and Jacobians are computed for a single parameter and projected offline;
online, the projections are reused. Exact for μ-independent residuals and Jacobians
"""
struct AffineHyperReduction <: TrivialHyperReduction end

"""
    struct DEIMHyperReduction{A} <: HyperReduction{A}
      reduction::Reduction{A,EuclideanNorm}
    end

Hyper-reduction by means of the (matrix) discrete empirical interpolation method:
residuals/Jacobians are compressed with `reduction`, and interpolated at entries
selected with a greedy algorithm (see [`DEIM`](@ref))
"""
struct DEIMHyperReduction{A} <: HyperReduction{A}
  reduction::Reduction{A,EuclideanNorm}
end

function DEIMHyperReduction(args...;kwargs...)
  reduction = Reduction(args...;kwargs...)
  DEIMHyperReduction(reduction)
end

get_reduction(r::DEIMHyperReduction) = r.reduction

"""
    struct SOPTHyperReduction{A} <: HyperReduction{A}
      reduction::Reduction{A,EuclideanNorm}
    end

Same as [`DEIMHyperReduction`](@ref), with interpolation entries selected according
to the S-optimality criterion (see [`SOPT`](@ref))
"""
struct SOPTHyperReduction{A} <: HyperReduction{A}
  reduction::Reduction{A,EuclideanNorm}
end

function SOPTHyperReduction(args...;kwargs...)
  reduction = Reduction(args...;kwargs...)
  SOPTHyperReduction(reduction)
end

get_reduction(r::SOPTHyperReduction) = r.reduction

"""
    struct RBFHyperReduction{A} <: HyperReduction{A}
      reduction::Reduction{A,EuclideanNorm}
      strategy::AbstractRadialBasis
    end

Non-intrusive hyper-reduction: residuals/Jacobians are compressed with `reduction`,
and the coefficients of the expansion are interpolated in the parameter space with
radial basis functions `strategy` (by default, polyharmonic splines). No integration
is performed online
"""
struct RBFHyperReduction{A} <: HyperReduction{A}
  reduction::Reduction{A,EuclideanNorm}
  strategy::AbstractRadialBasis
end

function RBFHyperReduction(args...;strategy=PHS(),kwargs...)
  reduction = Reduction(args...;kwargs...)
  RBFHyperReduction(reduction,strategy)
end

get_reduction(r::RBFHyperReduction) = r.reduction
interp_strategy(r::RBFHyperReduction) = r.strategy

# local

"""
    const LocalHyperReduction{A} = LocalReduction{A,EuclideanNorm,<:HyperReduction{A}}

Local version of a [`HyperReduction`](@ref). See [`LocalReduction`](@ref)
"""
const LocalHyperReduction{A} = LocalReduction{A,EuclideanNorm,<:HyperReduction{A}}

function LocalHyperReduction(args...;ncentroids=10,kwargs...)
  reduction = HyperReduction(args...;kwargs...)
  LocalReduction(reduction;ncentroids)
end

"""
    struct AdaptiveReduction{A,B,R<:DirectReduction{A,B}} <: GreedyReduction{A,B}
      reduction::R
      adaptive_nparams::Int
      adaptive_tol::Float64
      adaptive_maxiter::Int
    end

Not implemented yet. Will serve as a parameter-adaptivity greedy reduction algorithm
"""
struct AdaptiveReduction{A,B,R<:DirectReduction{A,B}} <: GreedyReduction{A,B}
  reduction::R
  adaptive_nparams::Int
  adaptive_tol::Float64
  adaptive_maxiter::Int
end

function AdaptiveReduction(
  red_style::ReductionStyle,
  args...;
  adaptive_nparams=10,
  adaptive_tol=1e-2,
  adaptive_maxiter=10
  )

  reduction = Reduction(red_style,args...;kwargs...)
  AdaptiveReduction(reduction,adaptive_nparams,adaptive_tol,adaptive_maxiter)
end