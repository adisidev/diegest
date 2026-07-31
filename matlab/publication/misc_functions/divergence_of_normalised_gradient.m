% Laplacian normalised by the magnitude of the gradient
function d = divergence_of_normalised_gradient(im, eps)
    [gx, gy] = normalised_gradient(im, eps);
    d = divergence(gx, gy);
end

% Normalises the gradient with a small amount of white noise to compensate
% for edge cases when the gradient has small or 0 magnitude. 
function [dx, dy] = normalised_gradient(im, eps)
    [dx, dy] = gradient(im);
    Gnorm = sqrt(dx.^2 + dy.^2 + eps^2);
    dx = dx ./ Gnorm;
    dy = dy ./ Gnorm;
end