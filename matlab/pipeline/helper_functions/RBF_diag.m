% single kernel for "diagonal"
function RBF2 = RBF_diag(l,c)
    x    = 0:2*c;
    RBF  = exp( (-2/(2*l^2)) .* (x - c).^2 );  %Extra factor 2 since prod of two exp kernels in KWtrace, substract c to center RBF around c
    RBF2 = RBF' * RBF;  %create two-dim kernel from one-dimensional
end