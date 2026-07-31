function [proc, n_matches] = get_proc_and_n_matches(n_images, i, fN, dN, K, thresh, img_width, img_height, filter_thresh, use_bd_match)
% PAPER CROSS-REF (Sec. "Dissimilarities and microclustering"):
% For a fixed image i this returns, for every j>i, the two raw dissimilarity
% ingredients of the manuscript:
%   n_matches(j) = n_{ij}  : number of matched keypoint pairs surviving filtering
%   proc(j)      = p_{ij}  : Procrustes distance, Eq. (procrustes), between the
%                            matched keypoint sets (MATLAB `procrustes`, no reflection;
%                            scaling+rotation+translation, normalized by the dispersion
%                            of image i's points -- exactly the standardized statistic d).
% Pipeline per pair: prematches_for_descriptors (Lowe ratio test, Eq. (ratio))
%   -> filter_matches / BDMatch (geometric filtering) -> procrustes.
% The n_{ij} <= 2 and large-rotation special cases (paper) are handled at the bottom.

% parameter for BDmatch
pnorm      = 0.0001; 

% for each predictor (Proc and NumMatches) this function calculates the value between the
% first image in source and the remaining images in source. Namely one
% row of the upper-triangular data matrix
% j indicates the position we are at on the diagonal
% nhd_sz, K, thresh are parameters for pre- and BD-matching
proc      = zeros(1,n_images);
n_matches = zeros(1,n_images);

fI = fN{i};
dI = dN{i};

% do for the first image in source against all other images in source
for j = (i + 1):n_images

    % Calculate pre-matched landmark pairs and return their
    % coordinates/positions Pm for the first image and Qm for the second image
    [Pf, Qf, ~] = prematches_for_descriptors(fI, dI, fN{j}, dN{j}, thresh);

    if height(Pf) > 3
        if use_bd_match
        [Pf, Qf, ~, ~, ~, ~] = BDMatch(Pf', Qf', K, pnorm, true, false, false);
        Pf = Pf';
        Qf = Qf';
        else
            [Pf, Qf] = filter_matches(Pf, Qf, img_width, img_height, filter_thresh);
        end
        n_matches(j) = height(Pf);
    end
    

    % p_{ij}: standardized Procrustes dissimilarity, Eq. (procrustes) in the paper.
    [d, ~, tr] = procrustes(Pf, Qf, 'reflection', false);
    proc(j) = d;

    % rotation angle of the procrustes transform
    rotation = atan2(tr.T(1,2),tr.T(1,1));

    % Fill the matrix row
    % If there are at least a couple of pre-matches, so that procrustes has a chance to measure and angle of a rotation,
    % calculate bounded distortion matching
    % If there are at least two or three BD-matches, so that procrustes can measure an angle of a rotation
    % (should definitely be >2, perhaps >3, maybe even >10 (which would mean changing outer loop for efficiency)
    % Procrustes
    % if angle is small enough
    % oterhwise, one or two matches only would misleadingly give zero procrustes distance
    % otherwise the matches are semantically meaningless
    % PAPER CROSS-REF: this is the n_{ij} <= 2 / large-rotation special case.
    % When fewer than three pairs survive (height(Pf) <= 2), Procrustes can drive the
    % residual to 0 and spuriously suggest perfect similarity, so we instead mark the
    % pair as maximally dissimilar: p_{ij} = Inf (later mapped to a large value by the
    % min-max rescaling in main.m / the R clustering script) and n_{ij} = 0. The same
    % treatment is applied when the optimal rotation angle exceeds the threshold pi/3.
    if ~(height(Pf) > 2 && abs(rotation)< pi/3)
        proc(j) = Inf;
        n_matches(j) = 0;
    end
end