%% Gaussian hfProccess Landmarking

%% Clear current environment
clc
clear variables
close all

%% Manual paramters:

% Remove rad_cut from the outside, to not consider weights for edge (and inscription)
rad_cut = 150;
configured_rad_cut = str2double(getenv('DIEGEST_RAD_CUT'));
if ~isnan(configured_rad_cut)
    rad_cut = configured_rad_cut;
end

% Number of GP-keypoints/landmarks created by the Gaussian process, the SAME for
% every image of a dataset (PAPER CROSS-REF Sec. "Sensitivity to design choices and
% ablations"). Chosen per dataset by visual inspection on a well-preserved coin,
% increasing it until the GP starts placing keypoints at semantically uninformative
% positions. Reported runs used 300 for the Nero obverses, 190 for the GP-vs-ORB
% match figure, and 160 for the Greek Paphos dataset; results are robust over a broad
% range. Too few -> matching features missed (low n_{ij}); too many -> indiscriminate
% matches in flat regions erode same-die / different-die contrast.
n_landmarks = 50;
configured_n_landmarks = str2double(getenv('DIEGEST_N_LANDMARKS'));
if ~isnan(configured_n_landmarks)
    n_landmarks = configured_n_landmarks;
end

%% Directory

% Portability edit: select either a schema MAT file or grouped image directory.
data_mat = getenv('DIEGEST_DATA_MAT');
image_dir = getenv('DIEGEST_IMAGE_DIR');
dataset_id = getenv('DIEGEST_DATASET_ID');
if isempty(data_mat) && isempty(image_dir)
    error('Set DIEGEST_DATA_MAT or DIEGEST_IMAGE_DIR before running main.m.');
end
if isempty(dataset_id)
    if ~isempty(data_mat)
        [~, dataset_id] = fileparts(data_mat);
    else
        [~, dataset_id] = fileparts(image_dir);
    end
end
output_description = strcat("r", int2str(rad_cut), "-l", int2str(n_landmarks));

output_name = strrep(dataset_id, " ", '_');
output_name = strrep(output_name, '/', '-');
output_name = lower(strcat(output_name, "_(", output_description, ")"));

%% File locations - figure out relative file paths and load libraries to MATLAB

% Figuring out path of main.m
[project_path,~,~] = fileparts(mfilename('fullpath'));
repo_path = fileparts(fileparts(project_path));

addpath(fullfile(project_path, 'misc_functions'))
addpath(fullfile(project_path, 'helper_functions'))
addpath(fullfile(repo_path, 'matlab', 'data'))

%% Other Parameter settings:

% Set length scale/window size for RBF and calculate all kernels
l    =  5;                       % length-scale ("resolution" and subject to change)
c    = 15;                       % kernel window has dimension (2c+1)times(2c+1) (c should depend on l) (c=15 ok for up to l=8)
RBF2 = RBF_diag(l,c);            % kernel for diagonal (ie prior covariance matrix)
R    = stacked_RBF_mixes(l,c);   % mixed kernels

% To pre-process images and calculate landmarks
img_height = 380;      % scale images to this height, keeping aspect ratio
img_width = img_height;
tv1    = 0.8;
clip1  = 0.001;
tv2    = 0.7;

% Remove cut pixels on each side of the images (after scaling)
cut = 0;

% to calculate procrustes and num_matches for all image pairs (dont change)
nhd_size = 3; % for pre-matchng
K      = 1.5; % for BDmatching

%% Saving Files

save_loc = getenv('DIEGEST_OUTPUT_DIR');
if isempty(save_loc)
    save_loc = fullfile(repo_path, 'results', 'matlab');
end

if ~exist(save_loc, 'dir')
        mkdir(save_loc);
end

%% Read images and Create empty 'labels.csv' to be exported to R

if ~isempty(data_mat)
    [images, dataset_metadata] = load_image_dataset(data_mat); %#ok<NASGU>
else
    images = read_grouped_images(image_dir);
end
n_images = length(images);

labels_filename = strcat(output_name, "_labels.csv");

% this is for seeing the order and precise names of read in images in R.
writetable(table((1:n_images).', {images.folder}.', {images.group}.', {images.name}.', ...
                 'VariableNames', ["ImageNumber", "Folder", "Group", "ImageName"]), ...
                 fullfile(save_loc, labels_filename));

fprintf("\n - %s saved to \n   %s\n\n", labels_filename, fullfile(save_loc))

%% Start a parallel pool for parallel processing

% only starts pool if does not already
% best to use local machine settings for number of workers
pool = gcp;

%% Pre-process images, compute landmarks and calculate descriptors

prepared_images = prepare_images(images, img_height, tv1, clip1, tv2, n_landmarks, c, RBF2, R, rad_cut, cut);
clear images;

%% Calculate descriptors

[fN, dN] = calculate_descriptors(prepared_images, n_images, n_landmarks, nhd_size);
% clear prepared_images;

%% Restart Parallel Pool
% delete(pool)
% pool = gcp;

%% Caclulate all procrustes distance (proc) and n_matches
% (Potentially use subset of the images only and piece the data together later, including next block. But that is only necessary if the server is weak.)

errorIdx = [];
errors   = [];
q = parallel.pool.DataQueue;
fprintf('Begin calculating procrustes distance and n_matches.\n');
p = textProgressBar((n_images * (n_images - 1))/2);
afterEach(q, @(x)(p.updateProgress(x)));

% Fill upper triangular part of these two matrices
proc = zeros(n_images);
n_matches = zeros(n_images);
thresh = 1.3;
filter_thresh = 0.2;

parfor i = 1:n_images

    % this function uses
    % (i)  prematches_for_descriptors :
    % (ii) BDmatch : Yaron Lipman's implementation of his bounded distortion correspondence filtering
    % (ii) filter_matches : in-house prematches filtering
    % and returns the number of matched landmarks after BDmatching and their procrustes distance
    [proc(i,:), n_matches(i,:)] = get_proc_and_n_matches(n_images, i, fN, dN, K, thresh, img_width, img_height, filter_thresh, false);
    send(q, (n_images - i));

end
delete(p);
fprintf('Calculation of procrustes distance and n_matches complete.\n');

%% Save proc and n_matches

% fprintf("\nSaving files to %s\n", fullfile(save_loc));

% save(fullfile(save_loc, 'output.mat'));
% fprintf("- output.mat saved.\n")

% writematrix(n_matches, fullfile(save_loc,'n_matches.csv'));
% fprintf("- n_matches.csv saved.\n")
%
% writematrix(proc, fullfile(save_loc, 'proc.csv'));
% fprintf("- proc.csv saved.\n")

%% Save matrix

% n_matches only
% T1 = matches;
% T1 = n_matches;
% T1min = min(min(T1));
% T1max = max(max(T1));
% T1N   = (T1 - T1min)/(T1max - T1min);
% T1N(T1N < 0) = 0;
% T1N = 1 - T1N;
% data = T1N;

%  Combine the two raw dissimilarities log p_{ij} and 1/n_{ij} into the final image
%  distance d_{ij}. PAPER CROSS-REF (Sec. "Dissimilarities and microclustering",
%  "Combined distance", Eq. (rescale)): each measure is brought to the common range
%  [0,1] by an affine min-max transform over the finite-valued pairs, then summed
%  (here divided by 2, i.e. averaged -- an irrelevant global scale for clustering).
T1    = log(proc + 0.00001);   % log p_{ij}
T2    = 1./n_matches;          % 1 / n_{ij}  (Inf where n_{ij} = 0, see get_proc_and_n_matches)

% min-max normalization to [0,1]; max taken over finite entries only, so the
% "maximally dissimilar" pairs (Inf) map to the upper end of the range.
T1min = min(min(T1));
T1max = max(T1(T1 ~= Inf));
T1N   = (T1 - T1min)/(T1max - T1min);

T2min = min(min(T2));
T2max = max(T2(T2 ~= Inf));
T2N   = (T2 - T2min)/(T2max - T2min);

% d_{ij}: combined image distance used for clustering
data = (T1N + T2N)/2; %average (1-norm)
% data.norm = sqrt(T1N.^2 + T2N.^2); %and also a column with 2-norm

% Save everything
fprintf("\nSaving files to %s\n", fullfile(save_loc));

% save(fullfile(save_loc, 'output_data.mat'));
% fprintf("- output_data.mat saved.\n")

output_csv_name = strcat(output_name, ".csv");

% Save everything
writematrix(data, fullfile(save_loc, output_csv_name));
fprintf("- %s saved.\n", output_csv_name)

% Write name to clipboard
clipboard("copy", output_name)
fprintf("Output name written to clipboard")
