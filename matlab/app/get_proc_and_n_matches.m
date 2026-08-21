function [proc, n_matches] = get_proc_and_n_matches(n_images, i, fN, dN, K, thresh, img_width, img_height, filter_thresh, use_bd_match)
% GET_PROC_AND_N_MATCHES  Procrustes distances and match counts for one image row.
%
% App variant, called from diegest.mlapp inside a parfor over i. For a fixed image i it returns, for every j > i, the two raw dissimilarity ingredients of the paper:
%   n_matches(j) = n_{ij}  number of matched keypoint pairs surviving geometric filtering
%   proc(j)      = p_{ij}  standardized Procrustes distance between the matched keypoint sets (MATLAB `procrustes`, no reflection)
%
% Per pair the sequence is: prematches_for_descriptors (Lowe ratio test) -> filter_matches (in-house geometric filtering) -> procrustes.
%
% MATCHER PROVENANCE. The working copy of this file, as shipped alongside the app before it entered this repository, also contained a branch that called a third-party bounded-distortion match filter (an implementation of Lipman et al. 2014, with a YALMIP dependency), selected by the use_bd_match flag. That code carries no redistribution grant, so neither it nor the branch calling it is part of this repository. What remains is exactly the published matching path on which the paper's results were produced and validated: the same vl_ubcmatch pre-matching, in-house filter_matches, and procrustes sequence as matlab/pipeline/helper_functions/get_proc_and_n_matches.m, which is the file main.m uses. diegest.mlapp always called this function with use_bd_match = false, so this is the code path the app actually exercised.
%
% The use_bd_match and K arguments are retained only for signature compatibility with the packaged diegest.mlapp: K parameterised the removed filter and is unused, and use_bd_match must be false.
%
% NOTE: this adaptation has not been executed under MATLAB (no license was available on the machine where the app was added to the repository). It should be smoke-tested against matlab/pipeline/main.m output on a machine with MATLAB before being relied on.

if nargin >= 10 && ~isempty(use_bd_match) && use_bd_match
    error('diegest:bdMatchUnavailable', ...
          ['use_bd_match is not supported in this distribution: the bounded-distortion match filter is ' ...
           'third-party code that cannot be redistributed. Call with use_bd_match = false to use the ' ...
           'published filter_matches path.']);
end

% One row each of the upper-triangular data matrices; j indexes the position along the row.
% thresh is the pre-matching ratio threshold, filter_thresh the geometric filter fraction.
proc      = zeros(1, n_images);
n_matches = zeros(1, n_images);

fI = fN{i};
dI = dN{i};

% Compare image i against every later image in the dataset
for j = (i + 1):n_images

    % Pre-matched landmark pairs, as coordinates Pf in image i and Qf in image j
    [Pf, Qf, ~] = prematches_for_descriptors(fI, dI, fN{j}, dN{j}, thresh);

    if height(Pf) > 3
        [Pf, Qf] = filter_matches(Pf, Qf, img_width, img_height, filter_thresh);
        n_matches(j) = height(Pf);
    end

    % p_{ij}: standardized Procrustes dissimilarity
    [d, ~, tr] = procrustes(Pf, Qf, 'reflection', false);
    proc(j) = d;

    % rotation angle of the procrustes transform
    rotation = atan2(tr.T(1,2), tr.T(1,1));

    % The n_{ij} <= 2 / large-rotation special case. With fewer than three surviving pairs Procrustes can drive the residual to zero and spuriously suggest a perfect match, so the pair is instead marked maximally dissimilar: p_{ij} = Inf (mapped to the top of the range by the min-max rescaling done by the caller) and n_{ij} = 0. The same treatment applies when the optimal rotation exceeds pi/3, where the matches are semantically meaningless.
    if ~(height(Pf) > 2 && abs(rotation) < pi/3)
        proc(j) = Inf;
        n_matches(j) = 0;
    end
end
