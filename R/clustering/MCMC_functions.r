library(hms)
import::from(gtools, rdirichlet)


format_time <- function (secs) {
	h <- floor(secs / 3600)
	m <- floor((secs %% 3600) / 60)
	res <- character()
	if(h > 0) res <- c(res, sprintf("%dh", h))
	if(m > 0) res <- c(res, sprintf("%dm", m))
	if(length(res) == 0) res <- "<1m"
	paste(res, collapse = " ")
}

############# Microclustering prior #############
## Conditional distribution for number of clusters
## given r and p
##
## The unnormalised weight is
##     (1-p)^(r*K) * p^(n-K) / ((n-K) * beta(r*K, n-K))
## which must be evaluated in log space. On the raw scale both p^(n-K) and
## beta(r*K, n-K) underflow to zero once n is more than a few hundred, so every
## entry becomes 0/0 = NaN: clean at n = 125, entirely NaN at n = 1000 and
## above. That silently defeats the moment matching in the driver --
## moments_K_for_optimx() returns NaN, optimx cannot move, and the fallback
## r/p guesses are used instead of solved values for any dataset of roughly a
## thousand coins or more.
##
## The distribution is genuinely degenerate at p = 0 and p = 1, where it still
## reports NaN, exactly as the raw-scale version did. The driver therefore
## searches the open interval; see the optimx bounds in diegest_cluster.R.
pi_K_conditional = function(r, p, n) {
	K = 1:(n-1)
	logprobs = r * K * log1p(-p) + (n - K) * log(p) - log(n - K) -
	           lbeta(r * K, n - K)
	logprobs = c(logprobs, r * n * log1p(-p))
	# Subtract the maximum before exponentiating, so the largest weight is
	# exp(0) = 1 and the rest decay from there; the shift cancels in the
	# normalisation. A non-finite maximum means the whole vector is degenerate
	# (p = 1, say), which the raw-scale version also reported as NaN.
	max_logprob = max(logprobs)
	if (!is.finite(max_logprob)) {
		return (rep(NaN, n))
	}
	probs = exp(logprobs - max_logprob)
	probs = probs/sum(probs)
	return (probs)
}

## Function to optimize while setting the priors for r and p
moments_K_for_optimx = function(x, parms) {
	r = x[1]
	p = x[2]
	n = parms[1]
	target_m = parms[2]
	target_v = parms[3]
	probs = pi_K_conditional(r, p, n)
	m = sum(probs*(1:n))
	v = sum(probs*(((1:n) - m)^2))
	out = sum(c(m - target_m,v - target_v)^2)
	return (out)
}

## Marginal distribution for number of clusters
## using simulation to generate the distribution
pi_K_marginal = function(eta, sigma, u, v, n, iters=10000) {
	temp.r = rgamma(iters, shape=eta, rate=sigma)
	temp.p = rbeta(iters, u, v)
	probs = numeric(n)
	temp.probs = numeric(n)
	probs = numeric(n)
	for (i in 1:iters) {
		temp.probs = pi_K_conditional(temp.r[i], temp.p[i], n)
		temp.K = sample((1:n), size=1, prob = temp.probs)
		probs[temp.K] = probs[temp.K] + 1
	}
	probs = probs/sum(probs)
	return(probs)
}

############# MCMC algorithm #############
mcmc.param.list <- function(niter = 5000, burnin=ceiling(0.2*niter), thin=5) {
	return (mget(ls()))
}

model.param.list <- function(delta1 = 1, delta2 = 2,
							 alpha=1, beta=1, zeta=1, gamma=1,
							 eta.r=1, sig.r=1, sdev.proposal.r = 1,
							 u.p=1, v.p=1,
							 repulsion=T, max_K = 0, init.K=1) {
	# delta1, delta2, alpha, beta, zeta, gamma,
	# eta.r, sig.r, sdev.proposal.r, u.p, v.p must all be positive
	# repulsion = whether to use the repulsion term in the likelihood
	# max_K = maximum numer of clusters. If set to 0 then there is no maximum.
	# init.K = initial number of clusters to initialise MCMC
	# init.K must be <= max_K if max_K > 0.
	return (mget(ls()))
}

## Sampler
microclustering = function(D, mcmc.params = mcmc.param.list(),
						   model.params = model.param.list(),
						   init.chain = NULL,
						   max_size) {
	# Unpack parameters
	list2env(mcmc.params,  env = environment())
	list2env(model.params, env = environment())

	# Initialise MCMC
	logD = log(D)
	diag(logD) = 0
	#expD = exp(-0.75*D)
	#diag(expD) = 0
	#expD = expD/max(expD)
	npts = nrow(D)


	if (is.null(init.chain)) {
		# get initial clustering using k-medioids
		clusts     <- cluster::pam(D, k=init.K, diss=T, cluster.only=T, pamonce=5)
		clustsizes <- numeric(npts)
		temp = plyr::count(clusts)
		for (i in 1:nrow(temp)) {
			clustsizes[temp[i,1]] = temp[i,2]
		}
		r = rgamma(1, eta.r, sig.r)
		p = rbeta(1, u.p, v.p)
	}
	else {
		# Prefer the saved end-of-chunk state; fall back to the last recorded
		# sample for checkpoints written before that state was saved. The
		# fallback cannot work for a chunk that was entirely burn-in, since
		# such a chunk records no samples.
		if (!is.null(init.chain$final_clusts)) {
			r = init.chain$final_r
			p = init.chain$final_p
			clusts     <- init.chain$final_clusts
		} else {
			r = tail(init.chain$r, n=1)
			p = tail(init.chain$p, n=1)
			clusts     <- tail(init.chain$clusts, n=1)[1,1:npts]
		}
		clustsizes <- numeric(npts)
		temp = plyr::count(clusts)
		for (i in 1:nrow(temp)) {
		  clustsizes[temp[i,1]] = temp[i,2]
		}
	}

	# Initialise result
	nsamp = floor((niter-burnin)/thin)
	res = list(clusts=matrix(0, nrow=nsamp, ncol=npts),
			   K = numeric(nsamp),
			   r = numeric(nsamp),
			   r.logposterior = numeric(nsamp),
			   p = numeric(nsamp),
			   p.logposterior = numeric(nsamp))

	# Start sampling
	j = 1

	start_time <- Sys.time()

	for (i in 1:niter) {


		# Your code here

	}
	cummulative_iteration_time <- 0

	for(i in 1:niter){
		# Sample r
		temp = sample.r(r, eta.r, sig.r, p, clustsizes, sdev.proposal.r)
		r = temp$r
		r.logposterior = temp$r.logposterior
		# Sample p
		temp = sample.p(npts, u.p, v.p, r, clustsizes)
		p = temp$p
		p.logposterior = temp$p.logposterior
		# Sample cluster allocation labels
		temp = sample.zi.chaperone.alg.dbg(D, logD, #sims, dataI, dataJ,
		                                  clusts, clustsizes, delta1, delta2,
					                        	  r=r, p=p,
						                          alpha, beta, zeta, gamma,
						                          repulsion=repulsion, max_K=max_K,
																			 maxsz = max_size)
		clusts = temp$clusts
		clustsizes = temp$clustsizes

		# Record sample if necessary
		if (i > burnin & (i-burnin) %% thin == 0){
			res$clusts[j,] = sort_labels(clusts)
			res$K[j] = length(unique(clusts)) #max(clusts)
			res$r[j] = r
			res$r.logposterior[j] = r.logposterior
			res$p[j] = p
			res$p.logposterior[j] = p.logposterior
			j = j + 1
		}

		# Progress every 2000 iterations rather than every iteration: two
		# Sys.time() calls plus a cat() per iteration cost roughly as much as
		# the sampling itself on small matrices, and the ETA is estimated from
		# elapsed wall time over the whole run rather than accumulated per
		# iteration timings.
		if (i %% 2000 == 0 || i == niter) {
			el <- as.numeric(difftime(Sys.time(), start_time, units="secs"))
			eta <- (niter - i) * el / i
			cat("Iteration: ", i, "/", niter, " ETA: ", format_time(eta), " \n")
		}
	}

	# append results to existing chain if necessary
	if (!is.null(init.chain)) {
		res$clusts = rbind(init.chain$clusts, res$clusts)
		res$K = c(init.chain$K, res$K)

		res$r = c(init.chain$r, res$r)
		res$r.logposterior = c(init.chain$r.logposterior, res$r.logposterior)

		res$p = c(init.chain$p, res$p)
		res$p.logposterior = c(init.chain$p.logposterior, res$p.logposterior)

		res$nsamp = nsamp + init.chain$nsamp
		res$niter = niter + init.chain$niter
	}
	else {
	  res$nsamp = nsamp
	  res$niter = niter
	}

	# Final chain state, so the next chunk can carry on from exactly where this
	# one stopped. Needed because a chunk that is entirely burn-in records no
	# samples at all, leaving nothing in res$clusts to resume from.
	res$final_clusts = clusts
	res$final_r = r
	res$final_p = p

	# Create co-clustering matrix (only if we have samples). A chunk that lies
	# wholly within the burn-in phase has nsamp == 0, and `1:0` counts *down*
	# in R, so an unguarded loop would index row 1 of a zero-row matrix.
	if (res$nsamp > 0) {
		adj=matrix(0, nrow=npts, ncol=npts)
		for (i in 1:res$nsamp) {
			adj = adj + adj_matrix(res$clusts[i,])
		}
		adj = adj/res$nsamp
		res$S = adj
	} else {
		res$S = NULL
	}
	return(res)
}



## Sample r via Metropolis step. Proposal is truncated normal
sample.r <- function(r.cur, eta.r, sig.r, p, clustsizes, sdev.proposal.r){
	# proposal
	r.can = msm::rtnorm(1, mean = r.cur, sd = sdev.proposal.r, lower=0, upper=Inf)
	# calculate log posterior
	C = clustsizes[clustsizes > 0]
	K = length(C)
	logprob.can = (eta.r-1) * log(r.can) + K * (r.can * log(1-p) - lgamma(r.can)) - r.can * sig.r
	logprob.cur = (eta.r-1) * log(r.cur) + K * (r.cur * log(1-p) - lgamma(r.cur)) - r.cur * sig.r
	for (nk in C) {
		logprob.can = logprob.can + lgamma(nk - 1 + r.can)
		logprob.cur = logprob.cur + lgamma(nk - 1 + r.cur)
	}
	# Log-ratio of proposal densities
	proposal.ratio = msm::dtnorm(r.cur, mean=r.can, sd=sdev.proposal.r, lower=0, upper=Inf, log = T) -
		               msm::dtnorm(r.can, mean=r.cur, sd=sdev.proposal.r, lower=0, upper=Inf, log = T)
	r.new = r.cur
	logprob.new = logprob.cur
	accept = F
	# Metropolis acceptance step
	if (log(runif(1)) < logprob.can - logprob.cur + proposal.ratio) { # accept
		r.new = r.can
		logprob.new = logprob.can
		accept = T
	}
	return (list(r = r.new, r.logposterior = logprob.new))
}

## Sample p via Metropolis step. Proposal is truncated normal.
sample.p <- function(n, u.p, v.p, r, clustsizes) {
	K = length(clustsizes[clustsizes > 0])
	p.new = rbeta(n = 1, shape1 = n - K + u.p, shape2 = r*K + v.p)
	logprob.new = dbeta(x = p.new, shape1 = n - K + u.p, shape2 = r*K + v.p, log=T)
	return (list(p = p.new, p.logposterior = logprob.new))
}

## Sample clustering allocation labels
sample.zi <- function(D, logD, clusts, sz, delta1, delta2,
					r, p,
					alpha, beta, zeta, gamma,
					repulsion=T, max_K=0) {
	# repulsion = whether or not to use the repulsive term
	# max_K = maximum number of clusters to allow
	n = length(clusts)
	for (i in 1:n){
		sz[clusts[i]] = sz[clusts[i]]-1
		clusts[i] = -1
		C_i = which(sz > 0)
		K_i= length(C_i)
		alpha_i = numeric(K_i)
		beta_i = numeric(K_i)
		zeta_i = numeric(K_i)
		gamma_i = numeric(K_i)
		sum_logD_i = numeric(K_i)
		L1 = numeric(K_i + 1)
		L2 = numeric(K_i + 1)
		prior.ratio = numeric(K_i + 1)
		logprobs = numeric(K_i + 1)
		# k = 1, ..., K_i
		for (k in 1:K_i) {
			clust_k = clusts == C_i[k]
			sz_clust_k = sz[C_i[k]]
			alpha_i[k] = alpha + delta1 * sz_clust_k
			beta_i[k] = beta + sum(D[i, clust_k])
			zeta_i[k] = zeta + delta2 * sz_clust_k
			gamma_i[k] = gamma + sum(D[i, clust_k])
			sum_logD_i[k] = sum(logD[i, clust_k])
			L1[k] = lgamma(alpha_i[k]) - lgamma(alpha) +
				alpha * log(beta) - alpha_i[k] * log(beta_i[k]) +
				(delta1 - 1) * sum_logD_i[k] - sz_clust_k * lgamma(delta1)
		}
		L1[K_i + 1] = 0
		for (k in 1:(K_i+1)) {
			L2[k] = 0
			for (t in 1:K_i) {
				if (t == k) {next}
				L2[k] = L2[k] + lgamma(zeta_i[t]) - lgamma(zeta) +
					zeta * log(gamma) - zeta_i[t] * log(gamma_i[t]) +
					(delta2 - 1) * sum_logD_i[t] - sz[C_i[t]] * lgamma(delta2)
			}
		}
		prior.ratio[1:K_i] = log(sz[C_i] + 1) + log(p) + log(sz[C_i] - 1 + r) - log(sz[C_i])
		prior.ratio[K_i + 1] = log(K_i + 1) + r*log(1-p)
		logprobs = prior.ratio + L1
		if (repulsion) {
			logprobs = logprobs + L2
		}
		if (max_K > 0 && K_i >= max_K) {
			logprobs = logprobs[1:K_i]
		}
		ci.new = sample.logprobs(logprobs)
		if (ci.new == K_i+1) {
			ci.new = which(sz == 0)[1]
		}
		else {
			ci.new = C_i[ci.new]
		}
		clusts[i] = ci.new
		sz[ci.new] = sz[ci.new] + 1
	}
	return (list(clusts = clusts, clustsizes=sz))
}


## debugging Chaperone sample clustering allocation labels
sample.zi.chaperone.alg.dbg <- function(D, logD, #sims, dataI, dataJ,
                                    clusts, sz, delta1, delta2,
                                    r, p,
                                    alpha, beta, zeta, gamma,
                                    repulsion=T,
                                    max_K=0,
                                    maxsz) {
  # repulsion = whether or not to use the repulsive term
  # max_K = maximum number of clusters to allow




  n = length(clusts) # number of data points

  # Pick chaperones
  chaperones = sample(1:n,2,replace=F)


  z1 = clusts[chaperones[1]]
  z2 = clusts[chaperones[2]]
  if (z1 == z2) { z2 = which(sz==0)[1] } # if both chaperones are together, make a new empty cluster
  candidate_clusts = c(z1, z2)
  c1 = which(clusts == z1)
  c2 = which(clusts == z2)
  reassignment_list = c(c1, c2)

  for (sweep in 1:2) { # two restricted Gibbs sweeps
	  for (i in reassignment_list){

	    # Check forbidden moves
	    if (length(c1) == 0 || length(c2) == 0) { # if both chaperones are together
	      if ((i != chaperones[1]) && (i != chaperones[2])) {next} # if i is a child, then it can't move
	      # (if i is a chaperone, it can move)
	    }
	    else { # otherwise, the two chaperones are not together
	      if (i == chaperones[1] && length(c1) > 1) {next} # if i is chaperone with >0 children, then it can't move
	      if (i == chaperones[2] && length(c2) > 1) {next} # " " " " " " " " " " "
	      # (if i is a child, then it can move)
	      # ... unless maximum cluster size is reached:
	      if (i %in% c1 && length(c2) > maxsz) {next}
	      if (i %in% c2 && length(c1) > maxsz) {next}
	    }

	    # Remove i from its cluster
	    sz[clusts[i]] = sz[clusts[i]]-1
	    clusts[i] = -1

	    K_minus_i = which(sz > 0)

	    # --- Grouped per-cluster sums via collapse::fsum ------------------------
	    # The two candidate branches below both need, for every non-empty cluster
	    # t, the sums sum(D[i, clusts==t]) and sum(logD[i, clusts==t]). Computing
	    # them one cluster at a time is O(K*n) work per candidate; fsum gets all
	    # of them in a single O(n) grouped pass.
	    #
	    # The trick: point i was just given the sentinel label -1 above, so it is
	    # the sole member of group -1. fsum returns groups in ascending order, so
	    # -1 sorts first and [-1] drops it -- removing i's self-distance, which
	    # must not enter any cluster sum. What remains are exactly the distinct
	    # non-sentinel labels in ascending order, i.e. K_minus_i = which(sz > 0),
	    # so sumD_K[j] corresponds to cluster K_minus_i[j].
	    sumD_K    = collapse::fsum(D[i, ],    clusts)[-1]
	    sumLogD_K = collapse::fsum(logD[i, ], clusts)[-1]

	    # Vectorised repulsion term: term_k[j] is cluster K_minus_i[j]'s
	    # contribution to Log(L_ik2). Summing once and subtracting the candidate's
	    # own term is equivalent to the "skip t == candidate" loop it replaces.
	    szk    = sz[K_minus_i]
	    zeta_k = zeta + delta2 * szk
	    term_k = lgamma(zeta_k) - lgamma(zeta) + zeta * log(gamma) -
	             zeta_k * log(gamma + sumD_K) +
	             (delta2 - 1) * sumLogD_K - szk * lgamma(delta2)
	    total_L2 = sum(term_k)
	    pos_of = match(candidate_clusts, K_minus_i)   # candidate position within K_minus_i
	    # An exact-zero off-diagonal distance puts -Inf in logD and hence in
	    # term_k, making total_L2 -Inf; the subtraction below would then be
	    # -Inf - (-Inf) = NaN where the loop this replaces gave -Inf. One check
	    # per reallocation buys the original's degenerate behaviour back.
	    total_L2_finite = is.finite(total_L2)

	    # calculate logprobs here
	    logprobs = numeric(2)
	    for (count in 1:2) {
	      cc = candidate_clusts[count]
	      if (sz[cc] > 0) { # likelihood has both Lik1 and Lik2
	        # prior component
	        prior_prob = log(sz[cc] + 1) + log(p) + log(sz[cc] - 1 + r) - log(sz[cc])
	        # Calculate Log(L_ik1)
	        alpha_ik = alpha + delta1 * sz[cc]
	        beta_ik  = beta + sumD_K[pos_of[count]]
	        sum_log_D = sumLogD_K[pos_of[count]]
	        log_L_ik1 = lgamma(alpha_ik) - lgamma(alpha) + alpha * log(beta) - alpha_ik * log(beta_ik) + (delta1-1) * sum_log_D - sz[cc] * lgamma(delta1)
	        # Calculate Log(L_ik2), excluding the candidate's own term
	        log_L_ik2 = if (total_L2_finite) {
	          total_L2 - term_k[pos_of[count]]      # exclude the candidate's own term
	        } else {
	          sum(term_k[-pos_of[count]])           # same sum, spelled out
	        }
	      } else { # likelihood has only L_ik2 (candidate is empty, so not in K_minus_i)
	        # prior component
	        prior_prob = log(length(K_minus_i) + 1) + r * log(1 - p)
	        # L_ik1 not included
	        log_L_ik1 = 0
	        # Calculate Log(L_ik2) over all of K_minus_i
	        log_L_ik2 = total_L2
	      }
	      logprobs[count] = prior_prob + log_L_ik1 + log_L_ik2
	    }
	    ci.new = sample.logprobs(logprobs) # returns either 1 or 2
	    ci.new = candidate_clusts[ci.new]
	    clusts[i]  = ci.new
	    sz[ci.new] = sz[ci.new] + 1

	    #Update for next iteration
	    z1 = clusts[chaperones[1]]
	    z2 = clusts[chaperones[2]]
	    if (z1 == z2) { z2 = which(sz==0)[1] } # if both chaperones are together, make a new empty cluster
	    candidate_clusts = c(z1, z2)
	    c1 = which(clusts == z1)
	    c2 = which(clusts == z2)
	  }
  }
  return (list(clusts = clusts, clustsizes=sz))
}


## Chaperone sample clustering allocation labels
sample.zi.chaperone.alg <- function(D, logD, #sims, dataI, dataJ,
            clusts, sz, delta1, delta2,
					  r, p,
					  alpha, beta, zeta, gamma,
					  repulsion=T, max_K=0) {
	# repulsion = whether or not to use the repulsive term
	# max_K = maximum number of clusters to allow
	n = length(clusts) # number of data points

	# Pick chaperones
	chaperones = sample(1:n,2,replace=F)
	##############################
	##version 1: rejection sampling
	##############################
	#temp = runif(1, 0, 1) # unif sample one value from [0,1]
	#while (expD[chaperones[1],chaperones[2]] < temp){
	#  chaperones = sample(1:n,2,replace=F)
	#  temp = runif(1, 0, 1)
	#}


	########################################
	##version2:
	########################################
	#numPairs = n*(n-1)/2
	#idx = matrix(0, nrow = numPairs, ncol=2)
	#c = 1
	#for (i in 2:n) {
	#  for (j in 1:(i-1)) {
	#    idx[c, 1] = j
	#    idx[c, 2] = i
	#    c = c + 1
	#  }
	#}
	#probs = upper_tri_part(expD)
	#tt = sample(1:numPairs, 1, prob = probs)
	#chaperones = numeric(2)
	#chaperones[1] = idx[tt, 1]
	#chaperones[2] = idx[tt, 2]


	###########################################
	##version 3:
	##########################################
	#numPairs = n*(n-1)/2
	#tt = sample(1:numPairs,size=1, prob = sims)
	#chaperones = numeric(2)
	#chaperones[1] = dataI[tt]
	#chaperones[2] = dataJ[tt]





#	maxsz = 25


	z1 = clusts[chaperones[1]]
	z2 = clusts[chaperones[2]]
	c1 = which(clusts == z1)
	c2 = which(clusts == z2)

	for (i in c(c1, c2)){


		# Forbidden moves
		if (i %in% chaperones) { # if i is a chaperone
			if (z1 == z2) { # if both chaperones are together, then i can stay in the same cluster or move to a new singleton cluster
			  #if (max_K > 0 && which(sz > 0) >= max_K) {next} #?? Don't allow more than max_K clusters!!!!!!!!!!!!!!
				candidate_clusts = c(z1, max(clusts) + 1)
			}
			else { # if i has children and no other chaperone in its cluster, it cannot move
				if (i == chaperones[1] && length(c1) > 1) {next}
				if (i == chaperones[2] && length(c2) > 1) {next}
			  if (i %in% c1 && length(c2) > maxsz) {next}
			  if (i %in% c2 && length(c1) > maxsz) {next}
				candidate_clusts = c(z1, z2)
			}
		}
		else { # if i is a child
			if (z1 == z2) {next} # if both chaperones are together i cannot move
		  if (i %in% c1 && length(c2) > maxsz) {next}
		  if (i %in% c2 && length(c1) > maxsz) {next}
			candidate_clusts = c(z1, z2)
		}
		# Remove i from its cluster
		sz[clusts[i]] = sz[clusts[i]]-1
		clusts[i] = -1

		K_minus_i = which(sz > 0)
		zeta_i  = numeric(length(K_minus_i))
		gamma_i = numeric(length(K_minus_i))

		# calculate logprobs here
		logprobs = numeric(2)
		for (count in 1:2) {
			c_current = (clusts == candidate_clusts[count])
			if (sz[candidate_clusts[count]] > 0) { # likelihood has both Lik1 and Lik2
				# prior component
				prior_prob = log(sz[candidate_clusts[count]] + 1) + log(p) + log(sz[candidate_clusts[count]] - 1 + r) - log(sz[candidate_clusts[count]])
			  # Calculate Log(L_ik1)
				alpha_ik = alpha + delta1 * sz[candidate_clusts[count]]
				beta_ik  = beta + sum(D[i, c_current])
				sum_log_D = sum(logD[i, c_current])
				log_L_ik1 = lgamma(alpha_ik) - lgamma(alpha) + alpha * log(beta) - alpha_ik * log(beta_ik) + (delta1-1) * sum_log_D - sz[candidate_clusts[count]] * lgamma(delta1)
				# Calculate Log(L_ik2)
				log_L_ik2 = 0
				for (t in K_minus_i) {
					if (t == candidate_clusts[count]) {next}
					c_t = (clusts == t)
					zeta_i[t]  = zeta + delta2 * sz[t]
					gamma_i[t] = gamma + sum(D[i, c_t])
					sum_log_D = sum(logD[i, c_t])
					log_L_ik2 = log_L_ik2 + lgamma(zeta_i[t]) - lgamma(zeta) + zeta * log(gamma) - zeta_i[t] * log(gamma_i[t]) + (delta2 - 1) * sum_log_D - sz[t] * lgamma(delta2)
				}

			}
			else { # likelihood has only L_ik2
				# prior component
				prior_prob = log(length(K_minus_i) + 1) + r * log(1 - p)
				# L_ik1 not included
				log_L_ik1 = 0
				# Calculate Log(L_ik2)
				log_L_ik2 = 0
				for (t in K_minus_i) {
					if (t == candidate_clusts[count]) {next}
					c_t = (clusts == t)
					zeta_i[t]  = zeta + delta2 * sz[t]
					gamma_i[t] = gamma + sum(D[i, c_t])
					sum_log_D = sum(logD[i, c_t])
					log_L_ik2 = log_L_ik2 + lgamma(zeta_i[t]) - lgamma(zeta) + zeta * log(gamma) - zeta_i[t] * log(gamma_i[t]) + (delta2 - 1) * sum_log_D - sz[t] * lgamma(delta2)
				}
			}
			logprobs[count] = prior_prob + log_L_ik1 + log_L_ik2
		}
		ci.new = sample.logprobs(logprobs) # returns either 1 or 2
		ci.new = candidate_clusts[ci.new]
		clusts[i]  = ci.new
		sz[ci.new] = sz[ci.new] + 1
	}
	return (list(clusts = clusts, clustsizes=sz))
}

## Sample from categorical distribution with log-probabilities
## using the Gumbel-max trick
sample.logprobs <- function(logprobs) {
	u = runif(length(logprobs))
	g = -log(-log(u))
	x = g + logprobs
	return(which.max(x))
}






























# ## Sample clustering allocation labels
# sample.zi.chaperone.alg <- function(D, expD, logD, clusts, sz, delta1, delta2,
#                                     r, p,
#                                     alpha, beta, zeta, gamma,
#                                     repulsion=T, max_K=0) {
#   # repulsion = whether or not to use the repulsive term
#   # max_K = maximum number of clusters to allow
#   n = length(clusts) # number of data points
#
#   # Pick chaperones
#   chaperones = sample(1:n,2,replace=F)
#   # temp = runif(1, 0, 1) # unif sample one value from [0,1]
#   # while (expD[chaperones[1],chaperones[2]] < temp){
#   # 	chaperones = sample(1:n,2,replace=F)
#   # 	temp = runif(1, 0, 1)
#   # }
#
#   z1 = clusts[chaperones[1]]
#   z2 = clusts[chaperones[2]]
#   c1 = which(clusts == z1)
#   c2 = which(clusts == z2)
#
#
#   for (i in c(c1, c2)){
#     # Forbidden moves
#     if (i %in% chaperones) { # if i is a chaperone
#       if (z1 == z2) { # if both chaperones are together, then i can stay in the same cluster or move to a new singleton cluster
#         candidate_clusts = candidate_clusts = c(z1, max(clusts)+1)
#       }
#       else { # if i has children and no other chaperone in its cluster, it cannot move
#         if (i == chaperones[1] && length(c1) > 1) {next}
#         if (i == chaperones[2] && length(c2) > 2) {next}
#         candidate_clusts = c(z1, z2)
#       }
#     }
#     else { # if i is a child
#       if (z1 == z2) {next} # if both chaperones are together i cannot move
#       candidate_clusts = c(z1, z2)
#     }
#     # Remove i from its cluster
#     sz[clusts[i]] = sz[clusts[i]]-1
#     clusts[i] = -1
#     # calculate logprobs here
#     logprobs = numeric(2)
#     for (count in 1:2) {
#       c_current = (clusts == candidate_clusts[count])
#       if (sz[candidate_clusts[count]] > 0) { # likelihood has both Lik1 and Lik2
#         # prior component
#         prior_prob = log(sz[candidate_clusts[count]] + 1) + log(p) + log(sz[candidate_clusts[count]] - 1 + r) - log(sz[candidate_clusts[count]])
#         # Calculate Log(L_ik1)
#         alpha_ik = alpha + delta1 * sz[candidate_clusts[count]]
#         beta_ik  = beta + sum(D[i, c_current])
#         sum_log_D = sum(logD[i, c_current])
#         log_L_ik1 = lgamma(alpha_ik) - lgamma(alpha) + alpha * log(beta) - alpha_ik * log(beta_ik) + (delta1-1) * sum_log_D - sz[candidate_clusts[count]] * lgamma(delta1)
#         # Calculate Log(L_ik2)
#         log_L_ik2 = 0
#         K_minus_i = which(sz > 0)
#         zeta_i  = numeric(length(K_minus_i))
#         gamma_i = numeric(length(K_minus_i))
#         for (t in K_minus_i) {
#           if (t == candidate_clusts[count]) {next}
#           c_t = (clusts == t)
#           zeta_i[t] = zeta + delta2 * sz[t]
#           gamma_i[t] = gamma + sum(D[i, c_t])
#           sum_log_D = sum(logD[i, c_t])
#           log_L_ik2 = log_L_ik2 + lgamma(zeta_i[t]) - lgamma(zeta) + zeta * log(gamma) - zeta_i[t] * log(gamma_i[t]) + (delta2 - 1) * sum_log_D - sz[t] * lgamma(delta2)
#         }
#
#       }
#       else { # likelihood has only Lik2
#         # prior component
#         K_minus_i = which(sz > 0)
#         prior_prob = log(length(K_minus_i)) + r * log(1 - p)
#         # L_ik1 not included
#         log_L_ik1 = 0
#         # Calculate Log(L_ik2)
#         log_L_ik2 = 0
#         zeta_i  = numeric(length(K_minus_i))
#         gamma_i = numeric(length(K_minus_i))
#         for (t in K_minus_i) {
#           if (t == candidate_clusts[count]) {next}
#           c_t = (clusts == t)
#           zeta_i[t] = zeta + delta2 * sz[t]
#           gamma_i[t] = gamma + sum(D[i, c_t])
#           sum_log_D = sum(logD[i, c_t])
#           log_L_ik2 = log_L_ik2 + lgamma(zeta_i[t]) - lgamma(zeta) + zeta * log(gamma) - zeta_i[t] * log(gamma_i[t]) + (delta2 - 1) * sum_log_D - sz[t] * lgamma(delta2)
#         }
#       }
#
#       logprobs[count] = prior_prob + log_L_ik1 + log_L_ik2
#     }
#
#     ci.new = sample.logprobs(logprobs) # returns either 1 or 2
#     ci.new = candidate_clusts[ci.new]
#
#     clusts[i]  = ci.new
#     sz[ci.new] = sz[ci.new] + 1
#   }
#   return (list(clusts = clusts, clustsizes=sz))
# }
