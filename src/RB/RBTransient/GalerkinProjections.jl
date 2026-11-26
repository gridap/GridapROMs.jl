function RBSteady.galerkin_projection(
  a::AbstractMatrix{T},
  basis_right::AbstractMatrix{S},
  combine::TimeCombination
  ) where {T,S}

  Nt,n = size(a)
  nright = size(basis_right,2)
  TS = promote_type(T,S)
  proj_basis = zeros(TS,Nt,nright,n)

  θ = get_coefficients(combine,Nt)

  tmp = zeros(TS,Nt,nright)
  @inbounds for j = 1:nright
    for m = 1:Nt
      t = zero(TS)
      γmax = min(length(θ),m)
      for γ = 1:γmax
        t += θ[γ]*basis_right[m-γ+1,j]
      end
      tmp[m,j] = t
    end
  end

  @inbounds for k = 1:n, j = 1:nright, i = 1:Nt
    proj_basis[i,j,k] = a[i,k]*tmp[i,j]
  end

  return proj_basis
end

function RBSteady.galerkin_projection(
  basis_left::AbstractMatrix{S},
  a::AbstractMatrix{T},
  basis_right::AbstractMatrix{S},
  combine::TimeCombination
  ) where {T,S}

  nleft = size(basis_left,2)
  Nt,n = size(a)
  nright = size(basis_right,2)
  TS = promote_type(T,S)
  proj_basis = zeros(TS,nleft,nright,n)

  θ = get_coefficients(combine,Nt)

  tmp = zeros(TS,Nt,nright)
  @inbounds for j = 1:nright
    for m = 1:Nt
      t = zero(TS)
      γmax = min(length(θ),m)
      for γ = 1:γmax
        t += θ[γ]*basis_right[m-γ+1,j]
      end
      tmp[m,j] = t
    end
  end

  @inbounds for k = 1:n, j = 1:nright, i = 1:nleft
    s = zero(TS)
    for m = 1:Nt
      s += basis_left[m,i]*a[m,k]*tmp[m,j]
    end
    proj_basis[i,j,k] = s
  end

  return proj_basis
end

function RBSteady.galerkin_projection(
  a::AbstractMatrix,
  core_right::AbstractArray{T,3},
  combine::TimeCombination
  ) where T

  core = reshape(a,:,size(core_right,2),size(a,2))
  contraction(core,core_right,combine)
end

function RBSteady.galerkin_projection(
  core_left::AbstractArray{T,3},
  a::AbstractMatrix,
  core_right::AbstractArray{T,3},
  combine::TimeCombination
  ) where T

  _,s2,_ = size(core_left)
  _,s5,_ = size(core_right)
  @check s2 == s5
  core = reshape(a,:,s2,size(a,2))
  contraction(core_left,core,core_right,combine)
end
