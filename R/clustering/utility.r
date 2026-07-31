library(ggplot2)
library(viridisLite)
library(viridis)
import::from(rootSolve, multiroot)

############# Plotting #############

## Plot histograms of multiple datasets
## The histograms are overlaid on each other
plot_histogram <- function(..., xlabel="x", type=c("counts", "density")[1],
						   mean_line=F, binwidth=NULL, plt=NULL) {
	# ...  to be supplied as "name1" = set1 <,"name2" = set2, ...> where set<n> is a vector
	# and "name" is the name displayed in the legend
	# xlabel = label for x-axis
	# type = whether to display raw or normalised frequencies
	# mean_line = whether to display a vertical line at the mean of each set
	# binwidth = custom bin width
	# plt = existing ggplot object to draw onto
	args   = list(...)
	ntypes = length(args)
	x      = numeric(0)
	labels = numeric(0)
	if (is.null(names(args))) {
		name_list = list(1:ntypes)
	}
	else {
		name_list = names(args)
	}
	for (i in 1:ntypes){
		x = c(x, args[[i]])
		labels = c(labels, rep(name_list[[i]], length(args[[i]])))
	}
	df = data.frame(x = x, labels = as.factor(labels))
	if (is.null(plt)) {
		plt <- ggplot()
	}
	if (type == "density") {
		plt <- plt +
			geom_histogram(data = df,
						   aes(x=x, y= ..density..,
						   fill=labels),
						   alpha=0.3, position="identity",
						   color="black", binwidth=binwidth) +
			geom_density(data = df,
						 aes(x=x, fill=labels),
						 alpha=0.3) +
			labs(x = xlabel, y = "Density")
	}
	else {
		plt <- plt +
			geom_histogram(data = df,
						   aes(x=x,
						   fill=labels),
						   alpha=0.4, position="identity",
						   color="black", binwidth=binwidth) +
			labs(x = xlabel, y = "Counts")
	}
	if (mean_line) {
		for (i in levels(df$labels)) {
			xint = mean(df$x[df$labels == i])
			plt = plt + geom_vline(xintercept=eval(xint),
								   color="black", linetype="dashed", size=1)
		}
	}
	if (ntypes > 1) {
		plt <- plt + guides(fill=guide_legend(title=NULL)) +
		  scale_color_manual(values=c("#003C7D","#FDE725FF"))+   # "#003C7D", "#EF7C00"  #238A8DFF
		  scale_fill_manual(values=c("#003C7D","#FDE725FF"))+
		  theme(legend.position=c(.8, .9))
	}
	else {
		plt <- plt + theme(legend.position = "none")
	}
	plt <- plt + theme(legend.title = element_text(size=25),
					   legend.text = element_text(size=22),
					   axis.title.x = element_text(size=22),
					   axis.title.y = element_text(size=22),
					   axis.text.x = element_text(size=22),
					   axis.text.y = element_text(size=22))
	print(plt)
}

## Plot labelled points
plot_points <- function(..., pnt_sz=5) {
	args = list(...)
	nplots = length(args)/2
	plots = list()
	for (i in 1:nplots){
		X = as.data.frame(cbind(args[[2*i - 1]], args[[2*i]]))
		names(X)=c('x', 'y', 'cluster')
		X$cluster = as.factor(X$cluster)
		plots[[i]] = ggplot(X, aes(x=x, y=y, color=cluster)) +
			geom_point(size=pnt_sz) + scale_color_brewer(palette = "Paired") +
			theme(legend.title = element_text(size=25),
				  legend.text = element_text(size=22),
				  axis.title.x = element_text(size=22),
				  axis.title.y = element_text(size=22),
				  axis.text.x = element_text(size=22),
				  axis.text.y = element_text(size=22))
	}
	do.call(cowplot::plot_grid, plots)
}

## Plot matrix heat maps of matrices side by side
matrixplot <- function(...){
	# supply arguments as matrices, e.g. matrixplot(X, Y, Z)
	args = list(...)
	nplots = length(args)
	plots = list()
	for (i in 1:nplots){
		df <- reshape2::melt(args[[i]])
		plots[[i]] = ggplot(data=df, aes(x=Var1, y=Var2, fill=value))+geom_tile()+scale_fill_distiller(trans="reverse")
	}
	do.call(cowplot::plot_grid, plots)
}

## Line plot
plot_graph <- function(..., xlabel="x", ylabel="y", style=c("l", "o", "lo")[1], vline=NULL, hline=NULL, plt=NULL){
	# ... is either a vector of values to be plotted, or
	# 2 vectors containing the x and y coordinates of points to be plotted
	# xlabel = label for x-axis
	# ylabel = label for y-axis
	# style: "l" is a line plot, o" is a scatter plot, "lo" is a lineplot with points marked with a dot
	# vline = value at which to display a vertical line
	# hline = value at which to display a horizontal line
	# plt = existing ggplot object to draw onto
	args = list(...)
	if (length(args) == 1) {
		y = args[[1]]
		x = 1:length(y)
	}
	else {
		x = args[[1]]
		y = args[[2]]
	}
	df = data.frame(x=x, y=y)
	if (is.null(plt)) {
		plt = ggplot()
	}
	if (length(grep("l", style)) > 0) {
		plt <- plt + geom_line(data=df, aes(x=x, y=y), size=0.5)
	}
	if (length(grep("o", style)) > 0) {
		plt <- plt+geom_point(data=df, aes(x=x, y=y))
	}
	if (!is.null(vline)) {
		plt = plt + geom_vline(color="blue", linetype="dashed", size=1, xintercept=eval(vline))
	}
	if (!is.null(hline)) {
		plt = plt + geom_hline(color="blue", linetype="dashed", size=1, yintercept=eval(hline))
	}
	plt <- plt + xlab(xlabel) + ylab(ylabel) +
		theme(legend.title = element_text(size=22),
			  legend.text = element_text(size=18),
			  axis.title.x = element_text(size=18),
			  axis.text.x = element_text(size=18),
			  axis.title.y = element_text(size=18),
			  axis.text.y = element_text(size=18))

	print(plt)
	return (plt)
}


############# Utility functions #############

## Sample points from a mixture of normal kernels
## whose centres are the vertices of a scaled standard simplex
## The size of each mixture component is drawn
## from a shifted negative binomial
microclustering_mixture = function(K, e_nk, v_nk, dim, radius, sigma) {
	# K = number of kernels, must be <= dim
	# e_nk = expected size of the clusters
	# v_nk = variance of the cluster size
	# dim = dimension of Euclidean space to sample from
	# radius = side length of the simplex along the standard axes
	# sigma = variance of the kernels

	e_nk = e_nk - 1 # mean of unshifted negative binomial is mean of the shifted version minus one
	p = 1 - e_nk / v_nk
	r = e_nk * (1-p)/p
	# generate cluster sizes
	clust_sizes = rnbinom(K, size=r, prob=1-p) + 1
	n = sum(clust_sizes)
	clusts = numeric(0)
	# assign cluster labels sequentially
	for (i in 1:K) {
		clusts = c(clusts, numeric(clust_sizes[i]) + i)
	}
	# generate cluster centres
	clust_centres = matrix(nrow=K, ncol=dim)
	for (i in 1:K) {
		clust_centres[i,] = c(rep(0, i-1), radius, rep(0, dim-i))
	}
	# generate points
	data = matrix(nrow=n, ncol = dim)
	pi = clust_sizes/sum(clust_sizes)
	oracle_posterior = matrix(nrow=n, ncol=K)
	for (i in 1:n) {
		data[i,] = mvtnorm::rmvnorm(n=1, mean=clust_centres[clusts[i],], sigma = diag(dim)*sigma)
		# generate oracle estimate of cluster assignment probabilities
		# for the current point
		for (j in 1:K) {
			oracle_posterior[i, j] = pi[j] * mvtnorm::dmvnorm(data[i,]-clust_centres[j,], sigma = diag(dim)*sigma)
		}
		oracle_posterior[i,] = normalise(oracle_posterior[i,])
	}
	S = oracle_posterior %*% t(oracle_posterior) #oracle coclustering matrix
	return (list(x = data, clusts = clusts, clust_sizes=clust_sizes, oracle=S))
}

## Compute adjacency matrix of cluster labels
adj_matrix <- function(clusts){
	# clusts = vector of cluster labels
	M <- outer(clusts, clusts, FUN="==")
	return (M)
}

## Vector of lower triangular values of matrix
lower_tri_part <- function(x) {return (x[lower.tri(x)])}

## Vector of upper triangular values of matrix
upper_tri_part <- function(x) {return (x[upper.tri(x)])}

## Canonicalise cluster labels
sort_labels <- function(clusts) {
	# clusts = vector of integer cluster labels
	n = length(clusts)
	t <- numeric(max(clusts))
	c = 1
	for (i in 1:n) {
		if (t[clusts[i]] == 0) {
			t[clusts[i]] = c
			c = c + 1
		}
	}
	newclusts <- numeric(n)
	for (i in 1:n) {newclusts[i] = t[clusts[i]]}
	return (newclusts)
}
