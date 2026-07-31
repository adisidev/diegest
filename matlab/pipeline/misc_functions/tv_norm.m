function tvn = tv_norm(im)
    im1 = im + min(im(:));
    im1 = im1/max(im(:));
    [gx, gy] = gradient(im1);
    gnorm = sqrt(gx.^2 + gy.^2);
    tvn = sum(gnorm(:));