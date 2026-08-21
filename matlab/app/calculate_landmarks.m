function prepared = calculate_landmarks(prepared, n_images, no_of_lms, c, RBF2, R, rad_cut, inner_rad, outer_rad, console, pbar)
% CALCULATE_LANDMARKS  Greedy Gaussian-process keypoint construction (app variant).
%
% Fills the `landmarks` field of a struct array already pre-processed by the app's prepare_images.m. In matlab/pipeline/main.m the equivalent code lives inside prepare_images.m; the app separates it so keypoints can be recomputed and previewed for new parameter values without re-reading the images.
%
% rad_cut removes a border of rad_cut/2 pixels of radius from the weight image, so keypoints are not placed on the coin edge and outer legend.
%
% inner_rad and outer_rad are an APP-ONLY extension with no counterpart in main.m. When both are strictly positive, the admissible region becomes an annulus: the weights are kept only inside the rad_cut disc AND outside the outer_rad radius OR inside the inner_rad radius, which lets a user exclude a mid-radius band (for instance a worn ring or a die crack) from keypoint placement. When either is zero the behaviour reduces exactly to the published rad_cut disc used for the paper's results.

    % Items required to track progress
    % fprintf('Begin preparing images and computing landmarks.\n');
    q = parallel.pool.DataQueue;
    p = textProgressBar(pbar, n_images);
    afterEach(q, @(x)(p.updateProgress(x)));
   
    % Parallel loop
    parfor i = 1:n_images
        im = prepared(i).im;
        prepared(i).landmarks = get_lms(im, no_of_lms, c, RBF2, R, rad_cut, inner_rad, outer_rad);
        send(q, 1);
    end
    delete(p);
    console.Text = sprintf('Calculated %d landmarks per image.\n', no_of_lms);

end

% laplace weights (using highpass wavelet coeffis gives virtually same
% results (see diagnostic script))
function w = get_w_laplace(im)
    w = 10*abs(conv2(im, [1, 1, 1; 1,-8, 1; 1, 1, 1], 'valid'));     
end

% get prior covariance matrix (with radius_cut)
function KWtrace = get_KWtrace(w,RBF2,rad_cut, inner_rad, outer_rad)
    [j, k]    = meshgrid(1:size(w,2),1:size(w,1));
    radius    = (min(size(w,1),size(w,2)) - rad_cut)/2;
    kw_circle = (j-size(w,2)/2).^2 + (k-size(w,1)/2).^2;
    if inner_rad > 0 && outer_rad > 0
        radius_inner    = (min(size(w,1),size(w,2)) - inner_rad)/2;
        radius_outer    = (min(size(w,1),size(w,2)) - outer_rad)/2;
        w_cut     = w.* ((kw_circle <= radius^2) & ((kw_circle >= radius_outer^2) | (kw_circle <= radius_inner^2)));
    else
        w_cut = w.*(kw_circle <= radius^2);
    end
    KWtrace   = conv2(w_cut, RBF2, 'same');
end

% Greedy keypoint choosing function/loop: output is 2times(no_of_lms) vector; each column 
% contains row and col indices of one keypoint/landmark
function P = get_lms(im, no_of_lms, c, RBF2, R, rad_cut, inner_rad, outer_rad)
    im = double(im);
    w       = get_w_laplace(im);
    KWtrace = get_KWtrace(w,RBF2, rad_cut, inner_rad, outer_rad);

    [new_x,new_y] = find( KWtrace == max(max(KWtrace)), 1, 'first');  % indices of maximum matrix element
    lm_idx_x = [new_x];
    lm_idx_y = [new_y];
    
    %treat boundary issues:
    w_pad    = padarray(w,[c c],0);
    K        = KWtrace(new_x,new_y);
    S_no_pad = KWtrace;

    KW_s = zeros(2*c+1, 2*c+1);

    for i = 0:no_of_lms-2
        for j = -c:c
            for k = -c:c
                KW_s(c+j+1,c+k+1) = sum( w_pad(new_x:new_x+2*c,new_y:new_y+2*c).*R(:,:,(j+c)*(2*c+1)+k+c+1),'all');
            end
        end

        S = padarray(S_no_pad,[c c],0);
        % get posterior uncertainty matrix      
        S(new_x:new_x+2*c,new_y:new_y+2*c) = S(new_x:new_x+2*c,new_y:new_y+2*c) - (1/K)*KW_s.^2;
    
        S_no_pad = S(c+1:end-c,c+1:end-c);
        % find next landmark
        [new_x,new_y] = find(S_no_pad == max(max(S_no_pad)), 1, 'first');
        % append next landmark to the list
        lm_idx_x = [lm_idx_x new_x];
        lm_idx_y = [lm_idx_y new_y];
        % update for "inverse matrix"
        K = KWtrace(new_x,new_y);

    end
    P = vertcat(lm_idx_x,lm_idx_y);
end