% mixed kernels for substraction
function RBF_mix = RBF_mix(sx,sy,l,c)
    x    = 0:2*c;
    RBF1d_0  = exp( (-1/(2*l^2)) .* (x - c).^2 );
    RBF2d_0 = RBF1d_0' * RBF1d_0;  
    
    RBF1d_sx = exp( (-1/(2*l^2)) .* (x - c - sx).^2 );
    RBF1d_sy = exp( (-1/(2*l^2)) .* (x - c - sy).^2 );
    RBF2d_s = RBF1d_sx' * RBF1d_sy;

    RBF_mix =  RBF2d_0 .* RBF2d_s;     
end