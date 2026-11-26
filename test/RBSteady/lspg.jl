module LSPGSteady

using Gridap
using Gridap.MultiField
using GridapROMs

function main_poisson(hypred_strategy=:deim;tol=1e-4,nparams=50,ncentroids=2)
  println("Running steady LSPG (Poisson) test with $hypred_strategy strategy")

  pdomain = (1,10,1,10,1,10)
  pspace = ParamSpace(pdomain)

  domain = (0,1,0,1)
  partition = (5,5)
  model = CartesianDiscreteModel(domain,partition)

  order = 1
  degree = 2*order

  Ω = Triangulation(model)
  dΩ = Measure(Ω,degree)
  Γn = BoundaryTriangulation(model,tags=[8])
  dΓn = Measure(Γn,degree)

  a(μ) = x -> exp(-x[1]/sum(μ))
  aμ(μ) = parameterise(a,μ)

  f(μ) = x -> 1.
  fμ(μ) = parameterise(f,μ)

  g(μ) = x -> μ[1]*exp(-x[1]/μ[2])
  gμ(μ) = parameterise(g,μ)

  h(μ) = x -> abs(cos(μ[3]*x[2]))
  hμ(μ) = parameterise(h,μ)

  stiffness(μ,u,v) = ∫(aμ(μ)*∇(v)⋅∇(u))dΩ
  rhs(μ,v) = ∫(fμ(μ)*v)dΩ + ∫(hμ(μ)*v)dΓn

  trian_res = (Ω,Γn)
  trian_stiffness = (Ω,)
  domains = FEDomains(trian_res,trian_stiffness)

  reffe = ReferenceFE(lagrangian,Float64,order)
  test = TestFESpace(Ω,reffe;conformity=:H1,dirichlet_tags=[1,3,7])
  trial = ParamTrialFESpace(test,gμ)

  state_reduction = PetrovGalerkinReduction(tol,H1();nparams,compression=:global,ncentroids)

  fesolver = LUSolver()
  rbsolver = RBSolver(fesolver,state_reduction;nparams_res=17,nparams_jac=13,hypred_strategy)

  feop = LinearParamOperator(rhs,stiffness,pspace,trial,test,domains)
  fesnaps = solution_snapshots(rbsolver,feop)
  rbop = reduced_operator(rbsolver,feop,fesnaps)

  μon = realisation(feop;nparams=10,sampling=:uniform)
  x̂ = solution_snapshots(rbsolver,rbop,μon)
  x = solution_snapshots(rbsolver,feop,μon)
  perf = rom_performance(rbsolver,rbop,x,x̂)
  println(perf)
  @assert perf.error < 2e-2 "LSPG Poisson error too large: $(perf.error)"
end

function main_stokes(hypred_strategy=:deim;tol=1e-3,nparams=15,ncentroids=2)
  println("Running steady LSPG (Stokes) test with $hypred_strategy strategy")

  pdomain = (1,10,-1,5,1,2)
  pspace = ParamSpace(pdomain)

  domain = (0,1,0,1)
  partition = (6,6)
  model = CartesianDiscreteModel(domain,partition)

  order = 2
  degree = 2*order

  Ω = Triangulation(model)
  dΩ = Measure(Ω,degree)

  a(μ) = x -> μ[1]*exp(-x[1])
  aμ(μ) = parameterise(a,μ)

  f(x) = VectorValue(0.0,0.0)

  g(μ) = x -> VectorValue(-(μ[2]*x[2]+μ[3])*x[2]*(1.0-x[2]),0.0)*(x[1]==0.0)
  gμ(μ) = parameterise(g,μ)

  stiffness(μ,(u,p),(v,q)) = ∫(aμ(μ)*∇(v)⊙∇(u))dΩ - ∫(p*(∇⋅(v)))dΩ + ∫(q*(∇⋅(u)))dΩ
  rhs(μ,(v,q)) = ∫(f⋅v)dΩ

  trian_rhs = (Ω,)
  trian_stiffness = (Ω,)
  domains = FEDomains(trian_rhs,trian_stiffness)

  reffe_u = ReferenceFE(lagrangian,VectorValue{2,Float64},order)
  reffe_p = ReferenceFE(lagrangian,Float64,order-1)
  test_u = TestFESpace(Ω,reffe_u;conformity=:H1,dirichlet_tags=[1,2,3,4,5,6,7])
  test_p = TestFESpace(Ω,reffe_p;conformity=:H1)
  trial_u = ParamTrialFESpace(test_u,gμ)
  trial_p = ParamTrialFESpace(test_p)
  test = MultiFieldFESpace([test_u,test_p])
  trial = MultiFieldFESpace([trial_u,trial_p])

  energy = BlockNorm((H1(),L2()))
  state_reduction = PetrovGalerkinReduction(tol,energy;nparams,compression=:global,ncentroids)

  fesolver = LUSolver()
  rbsolver = RBSolver(fesolver,state_reduction;nparams_res=5,nparams_jac=3,hypred_strategy)

  feop = LinearParamOperator(rhs,stiffness,pspace,trial,test,domains)
  fesnaps = solution_snapshots(rbsolver,feop)
  rbop = reduced_operator(rbsolver,feop,fesnaps)

  μon = realisation(feop;nparams=5,sampling=:uniform)
  x̂ = solution_snapshots(rbsolver,rbop,μon)
  x = solution_snapshots(rbsolver,feop,μon)
  perf = rom_performance(rbsolver,rbop,x,x̂)
  println(perf)
  @assert all(perf.error .< 1e-2) "LSPG Stokes error too large: $(perf.error)"
end

# :none (exact, full online reassembly) is incompatible with LSPG's offline
# cross-contraction of empirical modes, and is rejected with an explicit error
for hypred_strategy in (:deim,:sopt,:rbf)
  main_poisson(hypred_strategy)
end

main_stokes()

end
