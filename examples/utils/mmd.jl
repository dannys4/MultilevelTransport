using Folds
abstract type AbstractKernel end

function (k::AbstractKernel)(x,y)
	kernel_eval(k, x, y)
end

## Kernel examples: Matern and Gaussian
function euclidean_dist(x,y)
	d = length(x)
	sq_dist = sum(1:d) do i
		abs2(x[i]-y[i])
	end
	sqrt(sq_dist)
end

struct MaternKernel{D} <: AbstractKernel
	length_scale::Float64
	length_scale_bounds::Tuple{Float64,Float64}
	nu::Float64
	dist::D
	function MaternKernel(;length_scale=1.0,length_scale_bounds=(1e-5,1e5),nu=1.5,dist::_D=euclidean_dist) where {_D}
		new{_D}(length_scale, length_scale_bounds, nu, dist)
	end
end

# Replicated from scikit-learn: https://github.com/scikit-learn/scikit-learn/blob/8a2d5ffa0512873a75da608eb14832253979ec44/sklearn/gaussian_process/kernels.py#L1682
function kernel_eval(k::MaternKernel, x1::AbstractVector, x2::AbstractVector)
	d = max(k.dist(x1,x2)/k.length_scale, eps())
	if k.nu == 0.5
		return exp(-d)
	elseif k.nu == 1.5
		scaled_dist = sqrt(3)*d
		exp_m_dist = exp(-scaled_dist)
		return muladd(exp_m_dist, scaled_dist, exp_m_dist)
	elseif k.nu == 2.5
		scaled_dist = sqrt(5)*d
		return (1 + scaled_dist + scaled_dist^2/3)*exp(-scaled_dist)
	elseif k.nu == Inf
		return exp(-d^2/2)
	else
		nu_scale = sqrt(2*k.nu)
		scaled_dist = d*nu_scale
		nu_exp = (2. ^(1. - k.nu)) / gamma(k.nu)
		raised_dist = (scaled_dist) ^ nu_exp
		try
			return besselk(k.nu, scaled_dist)*raised_dist
		catch e
			@info "" x1
			@info "" x2
			@info "" d k.nu nu_scale scaled_dist nu_exp raised_dist
			rethrow(e)
		end
	end
end

struct SquaredExponentialKernel <: AbstractKernel
	scale::Float64
	function SquaredExponentialKernel(;length_scale=1.)
		new(1/(2length_scale*length_scale))
	end
end

function kernel_eval(k::SquaredExponentialKernel, x1::AbstractVector, x2::AbstractVector)
	d = length(x1)
	dist2 = sum(1:d) do i
		abs2(x1[i]-x2[i])
	end
	exp(-dist2*k.scale)
end


function mmd(kernel_fcn, pts_X::AbstractMatrix, wts_X::AbstractVector, pts_Y::AbstractMatrix, wts_Y::AbstractVector)
	N_X, N_Y = length(wts_X), length(wts_Y)
	k_xx = Folds.sum(CartesianIndices((1:N_X, 1:N_X))) do ij
		@inbounds begin
			i, j = ij[1], ij[2]
			x_i, x_j = @views pts_X[:, i], pts_X[:, j]
			wts_X[i] * wts_X[j] * kernel_fcn(x_i, x_j)
		end
	end
	k_yy = Folds.sum(CartesianIndices((1:N_Y, 1:N_Y))) do ij
		@inbounds begin
			i, j = ij[1], ij[2]
			y_i, y_j = @views pts_Y[:, i], pts_Y[:, j]
			wts_Y[i] * wts_Y[j] * kernel_fcn(y_i, y_j)
		end
	end
	k_xy = Folds.sum(CartesianIndices((1:N_X, 1:N_Y))) do ij
		@inbounds begin    
			i, j = ij[1], ij[2]
			x_i, y_j = @views pts_X[:, i], pts_Y[:, j]
			wts_X[i] * wts_Y[j] * kernel_fcn(x_i, y_j)
		end
	end
	sqrt(k_xx + k_yy - 2k_xy)
end