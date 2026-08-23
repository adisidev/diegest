#!/usr/bin/env Rscript
#
# MCMC Clustering Script with Checkpoint Support
#
# Usage:
#   Rscript diegest_cluster.R <data.csv> <data_labels.csv> [hyperparameters.csv] [flags]
#
# Flags:
#   --resume   : (Default) Resume from checkpoint if it exists, otherwise start fresh
#   --restart  : Delete existing checkpoint and start from the beginning
#
# The script runs MCMC in chunks of 100,000 iterations, saving checkpoints after each chunk.
# If the script crashes or is interrupted, simply re-run the same command to resume.
#
# Checkpoint file: <output_directory>/<input_name>_checkpoint.RData
# Intermediate results: <output_directory>/<input_name>_prediction_<iter>iter.csv
#
# Environment variables:
#   DIEGEST_SALSO_LOSS : VI (default) or binder -- see diegest_point_estimate()
#

source("utility.r")
source("MCMC_functions.r")
import::from(Rtsne, Rtsne)
import::from(bmixture, bmixgamma)
import::from(optimx, optimx)
import::from(salso, salso)
import::from(readr, read_csv)
import::from(aricode, NMI)

########################################
## Point estimate from the posterior   #
########################################
#
# Default: salso() with VI loss on the retained draws.
#
# The alternative -- binder loss on the mean co-clustering matrix S -- inflates
# the cluster count on a posterior that has not tightened: across our test
# datasets it reported up to 48% more clusters than VI on the same draws, and
# the gap grows with how diffuse the posterior is. VI on the raw draws lands
# closer to the number of dies actually present, with equal-or-better ARI and
# NMI unchanged to the third decimal. On runs that have reached their plateau
# the two agree exactly, so this costs nothing where the chain is converged and
# helps where it is not.
#
# Set DIEGEST_SALSO_LOSS=binder to get the previous estimator back verbatim.
#
# VI reads the whole draws matrix, and its cost grows with the number of draws
# and the number of coins together: uncapped, a 2,464-coin run reached 32 GB
# resident. The draws are therefore thinned evenly to at most the cap below
# before being handed to salso. This is a memory ceiling rather than a tuning
# knob, so it is a fixed internal constant and deliberately not configurable.
DIEGEST_MAX_SALSO_DRAWS <- 10000L

diegest_point_estimate <- function(result) {
	requested <- Sys.getenv("DIEGEST_SALSO_LOSS", "VI")
	loss <- tolower(trimws(requested))

	if (loss == "binder") {
		return(list(
			prediction = salso(result$S, loss = "binder"),
			label = "binder loss on the co-clustering matrix (DIEGEST_SALSO_LOSS=binder)"
		))
	}
	if (loss != "vi") {
		stop("DIEGEST_SALSO_LOSS must be 'VI' or 'binder'; got '", requested, "'")
	}

	draws <- result$clusts
	n_draws <- nrow(draws)
	if (n_draws < 1) {
		stop("No retained draws to summarise; the chain recorded no samples.")
	}
	# Even thinning, not a random subsample: the point estimate should not
	# depend on the state of the random stream.
	if (n_draws > DIEGEST_MAX_SALSO_DRAWS) {
		draws <- draws[round(seq(1, n_draws, length.out = DIEGEST_MAX_SALSO_DRAWS)), , drop = FALSE]
	}
	list(
		prediction = salso(draws, loss = "VI"),
		label = paste0("VI loss on ", nrow(draws), " of ", n_draws, " retained draws",
		               if (nrow(draws) < n_draws) paste0(" (thinned to the ", DIEGEST_MAX_SALSO_DRAWS, "-draw cap)") else "")
	)
}

# Get the command line arguments
args <- commandArgs(trailingOnly = TRUE)

# Parse command-line flags
# --resume  : Resume from checkpoint (default behavior, skips pre-MCMC setup if checkpoint exists)
# --restart : Delete checkpoint and start fresh
# --resume-full : Resume from checkpoint but re-run all pre-MCMC setup (use if script crashed before MCMC)
flag_restart <- "--restart" %in% args
flag_resume_full <- "--resume-full" %in% args
flag_resume <- "--resume" %in% args || (!flag_restart && !flag_resume_full)

# Remove flags from args for file detection
args <- args[!args %in% c("--resume", "--restart", "--resume-full")]

# Name of input that we are running the data for
# input_name <- "reverses_ric_i2_55"

# Identify which argument ends with "_labels.csv"
labels_csv <- args[grepl("_labels.csv$", args)]

# Identify data CSV by excluding labels and hyperparameters CSV files
data_csv <- args[!grepl("_labels.csv$|hyperparameters.csv$", args)]

# Identify which argument ends with "hyperparameters.csv"
hyperparams_csv <- args[grepl("hyperparameters.csv$", args)]

# Ensure only one data CSV is selected
if (length(data_csv) != 1) {
	stop("Please provide exactly one data CSV file and one _labels CSV file, both outputted from MATLAB model. Optionally, you may provide a hyperparameters CSV file.")
}

output_directory <- dirname(data_csv)
input_name <- tools::file_path_sans_ext(basename(data_csv))

# Where the checkpoint lives, and whether this invocation is going to resume
# from it. Both are known this early so the prior fitting below can be skipped
# on a resume: the checkpoint carries model.params and max_cluster_size, and
# load() overwrites whatever was computed here anyway, so refitting the two
# gamma mixtures on every chunk is pure wasted wall clock -- 20+ minutes per
# resume at obverse scale. --resume-full forces the setup to run again, for a
# run that crashed before the MCMC started.
checkpoint_file <- paste0(output_directory, "/", input_name, "_checkpoint.RData")
resuming <- !flag_restart && !flag_resume_full && file.exists(checkpoint_file)

# Default values for hyperparameters

# Expected number of coins per cluster
e_nk <- 1.5

# Max cluster size (often 5 * e_nk is a good starting value)
max_cluster_size <- 5 * e_nk
# max_cluster_size <- 10

# Expected variance between clusters (can usually be left alone)
var_nk <- e_nk * 3

distM <- data.matrix(read_csv(data_csv, col_names = FALSE ))
n_coins <- nrow(distM)

# Number of iterations for the MCMC
# Lower values also return similar results, thus if in a crunch, these numbers
# can be reduced, for instance, to 300,000 and 150,000 respectively.
# n_iter <- 500000
# burnin <- 250000

n_iter <- 0

# Read the hyperparameters if the file is provided
if (length(hyperparams_csv) == 1) {
	tryCatch({
		hyperparams <- read_csv(hyperparams_csv)
		e_nk <- hyperparams$e_nk
		max_cluster_size <- hyperparams$max_cluster_size
		var_nk <- hyperparams$var_nk
		n_iter <- hyperparams$n_iter
	}, error = function(e) {
		message("Error in reading hyperparameters CSV: ", e)
		message("Using default values for e_nk, max_cluster_size, and var_nk.")
	})
} else {
	message("No hyperparameters CSV provided. Using default values.")
}

if (n_iter == 0) {
	cat("\n\nUsing default value for n_iter.\n")
  n_iter <- max(250000, n_coins * 500)
}

# Print the values to verify
cat("\n\ne_nk:", e_nk, "\n")
cat("max_cluster_size:", max_cluster_size, "\n")
cat("var_nk:", var_nk, "\n\n")
cat("n_iter:", n_iter, "\n\n")

# Start PDF device driver and create a PDF file 'Rplots.pdf' in the output directory
pdf(file = paste0(output_directory, "/", input_name, ".pdf"))

## READ MATRIX

# Make final result csv file
burnin <- (n_iter / 2)
z <- read_csv(labels_csv)

# Print the names and values
# cat("labels_csv: ", labels_csv, "\n")
# cat("data_csv: ", data_csv, "\n")
#
# stop("read csv files")

# var_nk <- e_nk * 2

#  if ((1 - ((e_nk - 1) / var_nk)) < 0) {
#   print("please change e_nk and var_nk so that the above condition holds")
#   print(paste("current value:", (1 - ((e_nk - 1) / var_nk))))
# }

# These parameters can be left alone, they help with diagnostic plots
A_iter <- 1000000
A_burnin <- 250000

# You can reduce this to 25000 and 6250 respectively if the data set is
# larger and thus too slow to run.

# B_iter <- 25000
# B_burnin <- 6250

B_iter <- 50000
B_burnin <- 12500

#########################################################
delete_images <- FALSE
# to_delete <- FALSE

# if (delete_images) {
#   to_delete <- read_csv("data/to_delete.csv")
#   imgs_to_keep <- is.na(to_delete[6])
#   distM <- distM[imgs_to_keep, imgs_to_keep]
# }

N <- nrow(distM)
colnames(distM) <- NULL
nrow(distM)
diag(distM) <- 0
distM[lower.tri(distM)] <- 0
distM[is.na(distM)] <- 0
distM <- distM + t(distM)
# matrixplot(distM)

# Why is this here?
# distM <- distM - 1

# Pairs with no usable match get an infinite dissimilarity from the MATLAB
# stage. Replace them with 1.01 -- just above the normalised maximum of 1 --
# and then scale everything by 10, so an unmatched pair ends up at exactly
# 10.1 against a maximum finite distance of 10. It is a single value, not a
# spread: on the bundled 125-coin reverse matrix, 880 of the 7,750 pairs
# (11.4%) sit at 10.1.
distM[distM == Inf] <- 1.01
distM <- distM * 10
matrixplot(distM)

#########################################################
## INFO ABOUT TRUTH, IF KNOWN
trueLabels <-
  read_csv(labels_csv)$Group
if (delete_images) {
  trueLabels <- trueLabels[imgs_to_keep]
}

K <- length(unique(trueLabels)) # Number of clusters
trueAdj <- adj_matrix(trueLabels) * 1 # True adjacency matrix

#########################################################

# View distance matrix (and true adj matrix, if available)
# matrixplot(distM, trueAdj)
dist.df <- data.frame("dist" = lower_tri_part(distM), "label" = factor(lower_tri_part(trueAdj)))
dists <- lower_tri_part(distM)

plot_histogram(
  "Same die" = dist.df$dist[dist.df$label == 1],
  "Different dies" = dist.df$dist[dist.df$label == 0],
  xlabel = "Dissimilarity", type = c("counts", "density")[2],
  mean_line = F, binwidth = 0.1
)
plot_histogram(dist.df$dist, binwidth = 0.1)

# If unknown data
plot_histogram(dists, binwidth = 0.1)

###############################################################################
# There used to be a block here that spread the unmatched (former Inf) pairs
# over runif(n_inf, diff_die_mode, 10) instead of leaving them stacked on the
# single value 10.1. It never ran: `idx.inf <- lower_tri_part(distM) == Inf`
# was evaluated *after* `distM[distM == Inf] <- 1.01` above, so idx.inf was
# always all-FALSE, n_inf was always 0, and `replace()` was a no-op. Every
# published result therefore has its unmatched pairs at exactly 10.1, which is
# what the comments above now describe.
#
# The dead code is removed rather than repaired: making it work would inject
# randomness into the distance matrix that no published run ever had, and
# would need the lower bound eyeballed per dataset. Removing it changes
# nothing numerically -- runif(0, ...) draws no random numbers, so even the
# random stream is untouched.

# View the distance distribution below the unmatched-pair spike at 10.1
plot_histogram(dists[dists < 10.1], binwidth=0.1)

# Rebuild distM from its own lower triangle. A no-op on the values (max
# absolute difference 0), kept because everything downstream reads distM.
mat = matrix(0, nrow = N, ncol = N)
mat[lower.tri(mat, diag = FALSE)] = dists
distM=mat+t(mat)
plot_histogram(dist.df$dist, binwidth=0.1)

# The prior fitting below is the expensive, once-per-run part: two bmixgamma
# fits (1,000,000 and 50,000 iterations) plus a 50,000-draw diagnostic
# simulation. On a resume the checkpoint already carries the model.params they
# produce, and load() overwrites anything recomputed here, so refitting is pure
# waste. Skipping it also removes a latent trap: a checkpoint written without
# model.params would otherwise let a fresh, different refit survive into a
# chain that started from the original one.
if (!resuming) {

	############################
	## Prior setting for r, p ##
	######################################################
	# Set an initial guess for r and p (by manually entering)
	# e_nk   : guess for the avearge cluster size, and
	# var_nk : guess for the cluster variance
	######################################################

	# remove plots after this, not relevant to prof mayer or minwoo
	# if condition on plots, with debug
	# collate debug plots and put in separate file

	# Do K-means clustering for expected size and variance
	# e_nk           = 5   #4.5 # guess for expected size of clusters
	e_nk_unshifted <- e_nk - 1

	# guess for variance of the cluster size (used factor 3 for 645 example)
	# var_nk         = 3

	p.guess <- 1 - e_nk_unshifted / var_nk

	if (p.guess > 0) {
	  print("p.guess is okay")
	} else {
	  print("please change e_nk and var_nk")
	}

	r.guess <- e_nk * (1 - p.guess) / p.guess

	# Plot conditional distribution on K (the number of clusters) with these values
	# plot_graph(pi_K_conditional(r.guess, p.guess, N))
	# Use a guess on K to solve for r and p
	K.mean <- N / e_nk # or 290 on latter experiments
	K.var <- K.mean * 0.1
	# low variance because the variance in r and p will also contribute

	# This may lead to an error; in such a case please run line 186, 189
	# TODO: Add try-catch block here

	rp.soln <- tryCatch(
		expr = {
		  optimx(
		    par = c(r.guess, p.guess),
		    fn = moments_K_for_optimx, method = "L-BFGS-B",
		    # Search the open interval. pi_K_conditional() is degenerate at p = 0
		    # and p = 1 (and at r = 0), so a closed box lets L-BFGS-B evaluate the
		    # objective at NaN and abandon the search -- which is exactly what it
		    # did at p = 1, dropping the whole fit to the fallback guesses below.
		    lower = c(1e-6, 1e-6),
		    upper = c(Inf, 1 - 1e-9),
		    itnmax = 100,
		    parms = c(N, K.mean, K.var)
		  )
		},

	# Catch error
		error = function(e){
			message(e)
			message("\noptimx failed, defaulting to guesses.")
			return(NA)
		}
	)

	if (length(rp.soln) == 1 || is.na(rp.soln$p1) || is.na(rp.soln$p2)) {
		# Default to guess
		r.mean <- r.guess
	  p.mean <- p.guess
	} else {
		r.mean <- rp.soln$p1
		p.mean <- rp.soln$p2
	}

	# Plot conditional distribution on K with these values
	# plot_graph(pi_K_conditional(r.mean, p.mean , N))
	# Use method of moments to set priors for r and p
	r.variance <- r.mean^2 * 0.1 # * 0.1 # ~30% sdev from the mean
	p.variance <- p.mean^2 * 0.05 # * 0.05 # ~20% sdev from the mean
	eta.r <- r.mean^2 / r.variance
	sig.r <- r.mean / r.variance
	temp <- p.mean * (1 - p.mean) / p.variance - 1
	u.p <- p.mean * temp
	v.p <- (1 - p.mean) * temp
	# Plot marginal distribution of K using the values set for the priors
	# plot_graph(pi_K_marginal(eta.r, sig.r, u.p, v.p, N, iters=100000), xlabel="K")


	###########################################################################
	## Set the prior parameters delta1, delta2, alpha, beta, zeta, and gamma ##
	###########################################################################

	# Split distances into sets A and B
	mA <- floor(e_nk * (e_nk - 1) / 2 * (N / e_nk))
	A <- dists[order(dists)][1:mA]
	mB <- floor((N * (N - 1) / 2 - mA) * 0.9)
	B <- dists[order(dists, decreasing = T)][1:mB]
	# Plot sets A and B
	plot_histogram("A" = A, "B" = B)

	# Make sure the following delta1 and delta2 are greater than one.
	# Fit a Gamma to A (within cluster)

	# customise iterations for gammaA and B
	# and burnin = (1/4) * iterations

	gamma_fit_A <- bmixgamma(
	  A,
	  k = 1,
	  iter = A_iter,
	  # mu = 300, nu = 50, kesi=3, tau=5,
	  burnin = A_burnin
	)

	delta1 <- mean(gamma_fit_A$alpha_sample) # Should be above 1

	if (delta1 > 1) {
	  print("delta1 is okay")
	} else {
	  print("please adjust parameters")
	}

	lambda_mean <- mean(gamma_fit_A$beta_sample)
	lambda_variance <- var(gamma_fit_A$beta_sample)

	# Fit a Gamma to B (cross-cluster)
	gamma_fit_B <- bmixgamma(B, k = 1, iter = B_iter, burnin = B_burnin)
	# kesi=1.25, tau=0.25

	delta2 <- mean(gamma_fit_B$alpha_sample) # Should be above 1

	if (delta2 > 1) {
	  print("delta2 is okay.")
	} else {
	  print("please adjust parameters")
	}

	theta_mean <- mean(gamma_fit_B$beta_sample)
	theta_variance <- var(gamma_fit_B$beta_sample)

	# Set alpha, beta, zeta, and gamma using Method of Moments
	alpha <- lambda_mean^2 / lambda_variance
	beta <- lambda_mean / lambda_variance
	zeta <- theta_mean^2 / theta_variance
	gamma <- theta_mean / theta_variance

	# Debug plots no need to customise
	# Diagnostic plots

	# Plot simulated distances
	temp.lambda <- rgamma(50000, alpha, beta)
	temp.theta <- rgamma(50000, zeta, gamma)
	temp.same <- numeric(50000)
	temp.diff <- numeric(50000)

	for (i in 1:50000) {
	  temp.same[i] <- rgamma(1, delta1, temp.lambda[i])
	  temp.diff[i] <- rgamma(1, delta2, temp.theta[i])
	}

	# The Bases of these plots should be similar (even if height is not)
	# plot_histogram("simulated" = temp.same, "A" = A, type = "density", xlabel = "Within cluster distances")
	# plot_histogram("simulated" = temp.diff, "B" = B, type = "density", xlabel = "Cross cluster distances")

	# Rerun if necessary (varying iteration and burnin number, maybe adding
	# hyperparameters) for gamma_fit_A and gamma_fit_B
	# until simulated fits are satisfactory for A and B (ideally, peaks should align and range for simulation should cover true range)

}

# Store all plots to diagnose
dev.off()

############################
# Run the MCMC algorithm

source("MCMC_functions.r")

# Note: there is an option of setting a maximum cluster size maxsz
# in the sample.zi.chaperone.alg.dbg function in the MCMC_function file

# Set model parameters (no input needed). On a resume these come straight from
# the checkpoint, loaded below.
if (!resuming) {
	model.params <- model.param.list(
	  delta1, delta2,
	  alpha, beta, zeta, gamma, eta.r,
	  sig.r, sqrt(r.variance),
	  u.p, v.p,
	  repulsion = T, max_K = 0, init.K = K.mean
	)
} else {
	model.params <- NULL
}

# Run the MCMC in chunks of 100k iterations
# Script exits after each chunk - restart to continue from checkpoint
# First half of total iterations = burnin, second half = real samples

chunk_size <- 100000
total_iters <- n_iter
burnin_iters <- burnin  # This is n_iter / 2 from line 89
# checkpoint_file and `resuming` were set right after input_name, above.

# Handle checkpoint based on command-line flags
if (flag_restart && file.exists(checkpoint_file)) {
  message("--restart flag: Deleting existing checkpoint and starting fresh...")
  file.remove(checkpoint_file)
  result <- NULL
  completed_iters <- 0
} else if (file.exists(checkpoint_file)) {
  message("Loading existing checkpoint...")
  load(checkpoint_file)  # Loads: result, completed_iters, model.params, max_cluster_size, total_iters, burnin_iters
  if (is.null(model.params)) {
    stop("Checkpoint ", checkpoint_file, " carries no model.params. It predates ",
         "the checkpoint format this script writes; re-run with --resume-full ",
         "to refit the priors, or with --restart to start over.")
  }
  message(paste0("Resuming from iteration ", completed_iters, " / ", total_iters))
} else {
  if (flag_resume) {
    message("No checkpoint file found. Starting from beginning...")
  }
  result <- NULL
  completed_iters <- 0
}

# Check if already completed
if (completed_iters >= total_iters) {
  message("MCMC already completed. Use --restart flag to start fresh.")
} else {
  # Calculate iterations for this chunk
  remaining_iters <- total_iters - completed_iters
  this_chunk_iters <- min(chunk_size, remaining_iters)
  
  # Determine burnin for this chunk:
  # - If we haven't yet reached burnin_iters, we're still in burnin phase
  # - Burnin for this chunk = how many iters of this chunk fall within burnin phase
  if (completed_iters >= burnin_iters) {
    # Already past burnin phase, no burnin needed
    chunk_burnin <- 0
  } else {
    # Some or all of this chunk is in burnin phase
    burnin_remaining <- burnin_iters - completed_iters
    chunk_burnin <- min(this_chunk_iters, burnin_remaining)
  }
  
  message(paste0("\n=== Running chunk: iterations ", completed_iters + 1, " to ", completed_iters + this_chunk_iters, " ==="))
  message(paste0("Chunk burnin: ", chunk_burnin, ", Chunk samples: ", this_chunk_iters - chunk_burnin))
  message(paste0("Total burnin phase: ", burnin_iters, ", Total iterations: ", total_iters, "\n"))
  
  # Set chain parameters for this chunk
  chunk_mcmc.params <- mcmc.param.list(niter = this_chunk_iters, burnin = chunk_burnin, thin = 10)
  
  # Run the MCMC chunk
  result <- microclustering(distM,
    model.params = model.params,
    mcmc.params = chunk_mcmc.params,
    init.chain = result,
    max_size = max_cluster_size
  )
  
  # Update completed iterations
  completed_iters <- completed_iters + this_chunk_iters
  
  # Save checkpoint (include model.params and max_cluster_size for robust resume)
  message(paste0("\nSaving checkpoint at ", completed_iters, " / ", total_iters, " iterations..."))
  save(result, completed_iters, model.params, max_cluster_size, total_iters, burnin_iters, file = checkpoint_file)
  message("Checkpoint saved.")
  
  # Calculate and save intermediate results if we have samples (past burnin)
  if (!is.null(result$S) && length(result$S) > 0) {
    message("\nCalculating intermediate prediction using SALSO...")
    intermediate_estimate <- diegest_point_estimate(result)
    intermediate_prediction <- intermediate_estimate$prediction

    # Save intermediate prediction
    z_intermediate <- z
    z_intermediate$Prediction <- as.vector(intermediate_prediction)
    z_intermediate$Truth <- as.vector(trueLabels)
    intermediate_output_name <- paste0(input_name, "_prediction_", completed_iters, "iter.csv")
    write.csv(z_intermediate, paste(output_directory, intermediate_output_name, sep = "/"))
    message(paste0(intermediate_output_name, " written."))

    # Say which estimator produced it, so a log is self-describing
    message(paste0("Intermediate point estimate: ", intermediate_estimate$label,
                   "; clusters = ", length(unique(as.vector(intermediate_prediction)))))

    # Calculate NMI if truth is known
    if (length(unique(trueLabels)) > 1) {
      intermediate_nmi <- NMI(as.vector(trueLabels), as.vector(intermediate_prediction), variant = "sqrt")
      message(paste0("Intermediate NMI at ", completed_iters, " iterations: ", intermediate_nmi))
    }

    # Clean up intermediate objects
    rm(intermediate_estimate, intermediate_prediction, z_intermediate)
  } else {
    message("No samples yet (still in burnin phase), skipping intermediate prediction.")
  }
  
  # Exit if more iterations remain
  if (completed_iters < total_iters) {
    message(paste0("\n=== Chunk complete. ", total_iters - completed_iters, " iterations remaining. ==="))
    message("Restart script to continue from checkpoint.")
    message("Exiting to clear memory...\n")
    quit(save = "no", status = 0)
  } else {
    message(paste0("\n=== MCMC completed: ", completed_iters, " total iterations ===\n"))
  }
}

########################################
# Obtain a pointestimate using SALSO
# (this is the final result we are interested in)

# Actual point estimate, what cluster each coin belongs to
# Final result, save this
final_estimate <- diegest_point_estimate(result)
prediction <- final_estimate$prediction

#######################################################
# Save everything

# Save R workspace
# save.image(file = paste("output/", input_name, ".Rdata", sep = ""))
# load(file = paste("output/", input_name, ".Rdata", sep = ""))

# Save point estimate result only, if desired
# save(resultObv3, file = "nero_260.RData")

# if (delete_images) {
#   z <- z[imgs_to_keep, ]
# }

z$Prediction <- as.vector(prediction)
z$Truth <- as.vector(trueLabels)
output_name <- paste(input_name, "_prediction.csv", sep = "")
write.csv(z, paste(output_directory, output_name, sep = "/"))
message(paste(output_name, "written."))

# Copy python command to clipboard
# image_file_name <- stringr::word(input_name, 1 ,sep = "_\\(")
# python_command <- paste("python cluster_to_folder.py ../coin-images/", image_file_name, " predictions/", output_name, sep = "")
# clipr::write_clip(python_command)
# message(python_command)
# message("Python command written to clipboard.")

beepr::beep("mario")

# Say which estimator produced the prediction, so a log is self-describing.
# Report the cluster count alongside: NMI barely moves when a partition
# over-segments, so the count is the diagnostic that actually catches it.
message(paste0("Point estimate: ", final_estimate$label,
               "; clusters = ", length(unique(as.vector(prediction)))))

# If truth actually known, calculate NMI
if (length(unique(trueLabels)) > 1) {
  nmi <- NMI(as.vector(trueLabels), as.vector(prediction), variant = "sqrt")
  message(paste0("NMI: ", nmi))
}

# Sys.sleep(600)
# quit()
