function [fN, dN] = calculate_descriptors(source, n_images, n_landmarks, nhd_size)
% PAPER CROSS-REF (Sec. "Dissimilarities and microclustering", "Keypoint matching"):
% Computes one SIFT descriptor per GP-keypoint, using the VLFeat routine vl_sift.
% The GP-keypoint pixel locations (source(i).landmarks) are supplied to vl_sift as
% fixed FRAMES (fci below), so SIFT is used purely as a local-gradient descriptor at
% our custom keypoints, NOT as its own keypoint detector. The returned dN{i} are the
% 128-dim descriptor vectors (the f_a, g_b of the manuscript), and fN{i} the frames.

% put in neighborhood size (SIFT support region scale at each GP-keypoint)
nhd_sz_vec = repelem(nhd_size, n_landmarks);

% leave at zero to get the orientation also estimated
est_or_vec = repelem(0     , n_landmarks);    

% Items required to track progress
q = parallel.pool.DataQueue;
fprintf('Begin calculating descriptors.\n');
p = textProgressBar(n_images);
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
fprintf('Descriptors computation complete.\n');