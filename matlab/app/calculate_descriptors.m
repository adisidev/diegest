function [fN, dN] = calculate_descriptors(source, n_images, n_landmarks, nhd_size, pbar)
% CALCULATE_DESCRIPTORS  One SIFT descriptor per GP keypoint (app variant).
%
% Identical in method to matlab/pipeline/helper_functions/calculate_descriptors.m; it differs only in taking a uiprogressdlg handle `pbar` instead of printing to the console.
%
% The GP keypoint pixel locations (source(i).landmarks) are supplied to vl_sift as fixed FRAMES, so SIFT is used purely as a local-gradient descriptor at our own keypoints, not as its own keypoint detector. dN{i} holds the 128-dimensional descriptors, fN{i} the frames.

% put in neighborhood size (SIFT support region scale at each GP keypoint)
nhd_sz_vec = repelem(nhd_size, n_landmarks);  

% leave at zero to get the orientation also estimated
est_or_vec = repelem(0     , n_landmarks);    

% Items required to track progress
q = parallel.pool.DataQueue;
% fprintf('Begin calculating descriptors.\n');
p = textProgressBar(pbar, n_images);
afterEach(q, @(x)(p.updateProgress(x)));

% Initialize structure
fN = {};
dN = {};

% Parallel loop
parfor i = 1:n_images
    imgi = source(i).im;
    landmarksi = source(i).landmarks;
    fci = vertcat(landmarksi(2,:), landmarksi(1,:), nhd_sz_vec, est_or_vec);
    [fN{i}, dN{i}] = vl_sift(imgi, 'frames', fci);
    send(q, 1);
end
delete(p)
% fprintf('Descriptors computation complete.\n');