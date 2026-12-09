function save(
  dir,
  contribs::ContributionTuple;
  label=""
  )

  for (i,contrib) in enumerate(contribs)
    save(dir,contrib;label=to_label(label,i))
  end
end

function RBSteady.load_contribution(
  dir,
  trians::Tuple{Vararg{Tuple}};
  label=""
  )

  c = ()
  for (i,trian) in enumerate(trians)
    c = (c...,load_contribution(dir,trian;label=to_label(label,i)))
  end
  return ContributionTuple(c)
end

function Utils.compute_relative_error(sol::TransientSnapshots,sol_approx::TransientSnapshots,args...)
  err = 0.0
  dims = (ParamDataStructures.space_dofs(sol)...,num_times(sol))
  solip = similar(sol,dims)
  sol_approxip = similar(sol,dims)
  for ip in 1:num_params(sol)
    copyto!(solip,select_snapshots(sol,ip))
    copyto!(sol_approxip,select_snapshots(sol_approx,ip))
    errip = compute_relative_error(solip,sol_approxip,args...)
    err += errip / num_params(sol)
  end
  return err
end

include("Diagnostics.jl")