% Denoise an image using the total variation flow. The thresh_scale parameter
% determines the relative reduction in TV, i.e. TV(output) = thresh_scale * TV(input). 
% The flow is terminated after maxiter iterations even if the target TV has not
% been reached. 
function out = adaptTVdenoise(im, thresh_scale)
    out = im;
    tvn_i = tv_norm(im);
    tvn_target = tvn_i*thresh_scale;
    eps = 0.01; %Andreas: I changed this from 0.001 to 0.01
    step = eps/4;
    iters = 100;
    while (tvn_i > tvn_target && iters > 0)
        out = out + step * divergence_of_normalised_gradient(out, eps);
        tvn_i = tv_norm(out);
        iters = iters - 1;
    end
end
    
    