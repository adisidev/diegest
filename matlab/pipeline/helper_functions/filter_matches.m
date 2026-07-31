function [Pf, Qf] = filter_matches(Pm, Qm, img_width, img_height, filter_thresh)
% PAPER CROSS-REF (Sec. "Dissimilarities and microclustering", "Geometric filtering"):
% In-house geometric filtering of the pre-matches. Pm, Qm are the matched keypoint
% coordinates in images i and j (the p_a, q_a of the manuscript). This implements the
% displacement bound (a match is dropped if the displacement q_a - p_a exceeds a
% fraction rho = filter_thresh of the image dimensions in either coordinate; we use
% rho = 0.2 from main.m) and the per-quadrant direction-consistency rule. The number of
% surviving pairs height(Pf) is n_{ij} in the paper.

    % Convert matches into displacement vectors q_a - p_a.
    % No x or y component should be greater than
    % filter_thresh * img_width, or filter_thresh * img_height respectively
    % Remove far away matches, that are semantically meaningless
    max_x = img_width * filter_thresh;
    max_y = img_height * filter_thresh;

    indexes = (1:height(Pm))';
    vectors = [indexes, (Qm - Pm)];
    idx = abs(vectors(:, 2)) < max_x & abs(vectors(:, 3)) < max_y;
    vectors = vectors(idx,:);

    % remove leftover long lines
    max_x = 0.5 * max_x; max_y = 0.5 * max_y;
    idx = abs(vectors(:, 2)) < max_x & abs(vectors(:, 3)) < max_y;
    if sum(idx) > 0.5 * height(vectors)
        vectors = vectors(idx,:);
    end

    Pf = Pm(vectors(:, 1), :);
    vectors = [vectors, zeros(height(vectors), 1), zeros(height(vectors), 1)];

    img_x = img_width * 0.5;
    img_y = img_height * 0.5;

    % img quadrants
    vectors(Pf(:, 1) > img_x & Pf(:, 2) >= img_y, 4) = 1;
    vectors(Pf(:, 1) <= img_x &  Pf(:, 2) > img_y, 4) = 2;
    vectors(Pf(:, 1) < img_x &  Pf(:, 2) <= img_y, 4) = 3;
    vectors(Pf(:, 1) >= img_x &  Pf(:, 2) < img_y, 4) = 4;

    % cartesian quadrants
    vectors(vectors(:, 2) > 0 & vectors(:, 3) >= 0, 5) = 1;
    vectors(vectors(:, 2) <= 0 & vectors(:, 3) > 0, 5) = 2;
    vectors(vectors(:, 2) < 0 & vectors(:, 3) <= 0, 5) = 3;
    vectors(vectors(:, 2) >= 0 & vectors(:, 3) < 0, 5) = 4;

    % sum distances
    vectors(:, 6) = abs(vectors(:, 2)) + abs(vectors(:, 3));

    for i = 1:4

        keep = 0;
        max_sum = 0;

        for j = 1:4

            curr_vec = vectors(vectors(:, 4) == i & vectors(:, 5) == j, 6);

            if ~isempty(curr_vec)

                curr_vec = 1./curr_vec;
                curr_sum = sum(curr_vec);

                if curr_sum > max_sum
                    max_sum = curr_sum;
                    keep = j;
                end

            end
        end

        idx = (vectors(:, 4) ~= i) | (vectors(:, 4) == i & vectors(:, 5) == keep);
        vectors = vectors(idx, :);

    end

    Pf = Pm(vectors(:, 1), :);
    Qf = Qm(vectors(:, 1), :);