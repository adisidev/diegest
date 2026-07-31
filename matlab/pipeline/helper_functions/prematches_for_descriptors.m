function [P, Q, scores] = prematches_for_descriptors(fI, dI, fJ, dJ, thresh)
% PAPER CROSS-REF (Sec. "Dissimilarities and microclustering", "Keypoint matching"):
% This is the pre-matching step. dI, dJ are the SIFT descriptors (the f_a, g_b of
% the paper) computed by vl_sift at the GP-keypoint frames (see calculate_descriptors.m).
% vl_ubcmatch implements the nearest-neighbor + ratio test of Eq. (ratio): keypoint a of
% image i is matched to its nearest descriptor b* in image j only if
%   thresh * d(f_a, g_b*) <= d(f_a, g_b)  for all other b,
% i.e. THRESH == tau in the manuscript (we pass thresh = 1.3 from main.m).

[matches,scores] = vl_ubcmatch(dI,dJ, thresh);
%VL_UBCMATCH(D1, D2, THRESH) a descriptor D1 is matched to  a descriptor D2 only
%if the distance d(D1,D2) multiplied by THRESH is not greater than the distance of D1 to
%all other descriptors. Default THRESH is 1.5.

% order by score (descriptor distance) ascending ...
temp = vertcat(matches,scores)';
temp = sortrows(temp,3);

% ... to keep only the best (smallest-distance) instance when several keypoints
% of image i are matched to the same keypoint of image j (paper: "only the
% strongest match is retained").
[~,ib] = unique(temp(:,2),'rows');
temp = temp(ib,:);
% test what this did for instance on A = [1 2 4 ; 1 2 3 ; 2 1 5; 2 2 5]

matches = [temp(:,1)';temp(:,2)'];
scores = [temp(:,3)];

% Two keypoints lists for img1 and img2
P  = fI(:,matches(1,:))';
P = P(:,1:2);
Q = fJ(:,matches(2,:))';
Q = Q(:,1:2);