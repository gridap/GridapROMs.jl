module SecondOrderTransientPDE

using Gridap
using Gridap.ODEs
using GridapROMs

function main(
  method=:pod,compression=:global,hypred_strategy=:deim;
  tol=1e-5,nparams=15,nparams_res=floor(Int,nparams/3),
  nparams_jac=floor(Int,nparams/4),ncentroids=2
  )

  method = method ∈ (:pod,:ttsvd) ? method : :pod
  compression = compression ∈ (:global,:local) ? compression : :global
  hypred_strategy = hypred_strategy ∈ (:deim,:sopt,:rbf,:none,:affine) ? hypred_strategy : :deim

  println("Running test with $compression ($method, $hypred_strategy) strategy")

  pdomain = (1,10,1,10,1,10)

  domain = (0,1,0,1)
  partition = (5,5)
  model = method==:ttsvd ? TProductDiscreteModel(domain,partition) : CartesianDiscreteModel(domain,partition)

  order = 1
  degree = 2*order

  Ω = Triangulation(model)
  dΩ = Measure(Ω,degree)
  Γn = BoundaryTriangulation(model,tags=[8])
  dΓn = Measure(Γn,degree)

  a(μ,t) = x -> 1+exp(-sin(t)^2*x[1]/sum(μ))
  aμt(μ,t) = parameterise(a,μ,t)

  d(μ,t) = x -> cos(sum(μ))
  dμt(μ,t) = parameterise(d,μ,t)

  f(μ,t) = x -> 1.
  fμt(μ,t) = parameterise(f,μ,t)

  g(μ,t) = x -> μ[1]*exp(-x[1]/μ[2])*sin(t/μ[3])
  gμt(μ,t) = parameterise(g,μ,t)

  u0(μ) = x -> 0.0
  u0μ(μ) = parameterise(u0,μ)
  v0(μ) = x -> μ[1]/μ[3]*exp(-x[1]/μ[2])
  v0μ(μ) = parameterise(v0,μ)
  a0(μ) = x -> 0.0
  a0μ(μ) = parameterise(a0,μ)

  stiffness(μ,t,u,v) = ∫(aμt(μ,t)*∇(v)⋅∇(u))dΩ
  damping(μ,t,uₜ,v) = ∫(dμt(μ,t)*v⋅uₜ)dΩ
  mass(μ,t,uₜₜ,v) = ∫(v*uₜₜ)dΩ
  rhs(μ,t,v) = ∫(fμt(μ,t)*v)dΩ

  trian_rhs = (Ω,)
  trian_stiffness = (Ω,)
  trian_damping = (Ω,)
  trian_mass = (Ω,)
  domains = FEDomains(trian_rhs,(trian_stiffness,trian_damping,trian_mass))

  reffe = ReferenceFE(lagrangian,Float64,order)
  test = TestFESpace(Ω,reffe;conformity=:H1,dirichlet_tags=[1,3,7])
  trial = TransientTrialParamFESpace(test,gμt)

  uh0μ(μ) = interpolate_everywhere(u0μ(μ),trial(μ,t0))
  vh0μ(μ) = interpolate_everywhere(v0μ(μ),trial(μ,t0))
  ah0μ(μ) = interpolate_everywhere(a0μ(μ),trial(μ,t0))

  if method == :pod
    state_reduction = TransientReduction(tol,H1();nparams,compression,ncentroids)
  elseif method == :ttsvd
    state_reduction = TransientReduction(fill(tol,3),H1();nparams,compression,ncentroids)
  end

  dt = 0.01
  t0 = 0.0
  tf = 10*dt
  tdomain = t0:dt:tf

  ptspace = TransientParamSpace(pdomain,tdomain)

  fesolver = Newmark(LUSolver(),dt,0.5,0.25)
  rbsolver = RBSolver(
    fesolver,state_reduction;
    nparams_res,
    nparams_jacs=(nparams_jac,nparams_jac,nparams_jac),
    hypred_strategy
  )

  feop = TransientLinearParamOperator(rhs,(stiffness,damping,mass),ptspace,trial,test,domains)
  fesnaps = solution_snapshots(rbsolver,feop,(uh0μ,vh0μ,ah0μ))
  rbop = reduced_operator(rbsolver,feop,fesnaps)

  μon = realisation(feop;nparams=10,sampling=:uniform)
  x̂ = solution_snapshots(rbsolver,rbop,μon,(uh0μ,vh0μ,ah0μ))
  x = solution_snapshots(rbsolver,feop,μon,(uh0μ,vh0μ,ah0μ))
  println(rom_performance(rbsolver,rbop,x,x̂))
end

for method in (:pod,:ttsvd), compression in (:local,:global), hypred_strategy in (:deim,:sopt,:rbf,:none,:affine)
  main(method,compression,hypred_strategy)
end

end

using Gridap
using Gridap.ODEs
using GridapROMs

method=:pod
compression=:global
hypred_strategy=:deim
  tol=1e-5
  nparams=15
  nparams_res=floor(Int,nparams/3)
  nparams_jac=floor(Int,nparams/4)
  ncentroids=2

  method = method ∈ (:pod,:ttsvd) ? method : :pod
  compression = compression ∈ (:global,:local) ? compression : :global
  hypred_strategy = hypred_strategy ∈ (:deim,:sopt,:rbf,:none,:affine) ? hypred_strategy : :deim

  println("Running test with $compression ($method, $hypred_strategy) strategy")

  pdomain = (1,10,1,10,1,10)

  domain = (0,1,0,1)
  partition = (5,5)
  model = method==:ttsvd ? TProductDiscreteModel(domain,partition) : CartesianDiscreteModel(domain,partition)

  order = 1
  degree = 2*order

  Ω = Triangulation(model)
  dΩ = Measure(Ω,degree)
  Γn = BoundaryTriangulation(model,tags=[8])
  dΓn = Measure(Γn,degree)

  a(μ,t) = x -> 1+exp(-sin(t)^2*x[1]/sum(μ))
  aμt(μ,t) = parameterise(a,μ,t)

  d(μ,t) = x -> cos(sum(μ))
  dμt(μ,t) = parameterise(d,μ,t)

  f(μ,t) = x -> 1.
  fμt(μ,t) = parameterise(f,μ,t)

  g(μ,t) = x -> μ[1]*exp(-x[1]/μ[2])*sin(t/μ[3])
  gμt(μ,t) = parameterise(g,μ,t)

  u0(μ) = x -> 0.0
  u0μ(μ) = parameterise(u0,μ)
  v0(μ) = x -> μ[1]/μ[3]*exp(-x[1]/μ[2])
  v0μ(μ) = parameterise(v0,μ)
  a0(μ) = x -> 0.0
  a0μ(μ) = parameterise(a0,μ)

  stiffness(μ,t,u,v) = ∫(aμt(μ,t)*∇(v)⋅∇(u))dΩ
  damping(μ,t,uₜ,v) = ∫(dμt(μ,t)*v⋅uₜ)dΩ
  mass(μ,t,uₜₜ,v) = ∫(v*uₜₜ)dΩ
  rhs(μ,t,v) = ∫(fμt(μ,t)*v)dΩ

  trian_rhs = (Ω,)
  trian_stiffness = (Ω,)
  trian_damping = (Ω,)
  trian_mass = (Ω,)
  domains = FEDomains(trian_rhs,(trian_stiffness,trian_damping,trian_mass))

  reffe = ReferenceFE(lagrangian,Float64,order)
  test = TestFESpace(Ω,reffe;conformity=:H1,dirichlet_tags=[1,3,7])
  trial = TransientTrialParamFESpace(test,gμt)

  uh0μ(μ) = interpolate_everywhere(u0μ(μ),trial(μ,t0))
  vh0μ(μ) = interpolate_everywhere(v0μ(μ),trial(μ,t0))
  ah0μ(μ) = interpolate_everywhere(a0μ(μ),trial(μ,t0))

  dt = 0.01
  t0 = 0.0
  tf = 10*dt
  tdomain = t0:dt:tf

  ptspace = TransientParamSpace(pdomain,tdomain)

  using GridapROMs.ParamODEs
  using GridapROMs.RBTransient

  fesolver = Newmark(LUSolver(),dt,0.5,0.25)
  state_reduction = TransientPetrovGalerkinReduction(
    TransientReduction(tol,H1();nparams,compression,ncentroids),
    PetrovTimeDerivative(CombinationOrder{1}(TimeCombination(fesolver)))
  )

  rbsolver = RBSolver(
    fesolver,state_reduction;
    nparams_res,
    nparams_jacs=(nparams_jac,nparams_jac,nparams_jac),
    hypred_strategy
  )

  feop = TransientLinearParamOperator(rhs,(stiffness,damping,mass),ptspace,trial,test,domains)
  fesnaps = solution_snapshots(rbsolver,feop,(uh0μ,vh0μ,ah0μ))
  rbop = reduced_operator(rbsolver,feop,fesnaps)

  μon = realisation(feop;nparams=10,sampling=:uniform)
  x̂ = solution_snapshots(rbsolver,rbop,μon,(uh0μ,vh0μ,ah0μ))
  x = solution_snapshots(rbsolver,feop,μon,(uh0μ,vh0μ,ah0μ))
  println(rom_performance(rbsolver,rbop,x,x̂))