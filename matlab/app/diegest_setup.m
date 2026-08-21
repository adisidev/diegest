function diegest_setup()
% DIEGEST_SETUP  Put the diegest GUI and the helpers it needs on the MATLAB path.
%
% Adds three directories, in the order the app requires:
%   matlab/pipeline/misc_functions    TV denoising helpers (adaptTVdenoise and friends)
%   matlab/pipeline/helper_functions  shared helpers: RBF kernels, prematches_for_descriptors, filter_matches, GetFullPath
%   matlab/app                        the app-specific variants of read_grouped_images, prepare_images, calculate_descriptors, textProgressBar, get_proc_and_n_matches, plus calculate_landmarks
%
% Order matters. Several app helpers share a name with a pipeline helper but take different arguments, so matlab/app must take precedence. addpath prepends to the path, so adding matlab/app last puts it in front and its versions win.
%
% Because of that shadowing, matlab/pipeline/main.m should be run in a fresh MATLAB session rather than after this function. (The only shadowed function main.m itself calls with a compatible signature is get_proc_and_n_matches, whose app variant is behaviourally identical for use_bd_match = false, which is what main.m passes; the others would fail loudly on the argument count rather than compute something wrong.)
%
% VLFeat is an external dependency and is not vendored. Run its vl_setup before starting the app:
%   run('/path/to/vlfeat-0.9.21/toolbox/vl_setup.m')

app_path      = fileparts(mfilename('fullpath'));
repo_path     = fileparts(fileparts(app_path));
pipeline_path = fullfile(repo_path, 'matlab', 'pipeline');

addpath(fullfile(pipeline_path, 'misc_functions'))
addpath(fullfile(pipeline_path, 'helper_functions'))
addpath(app_path)

% Verify the app variants actually won the shadowing contest. Three of these would
% fail loudly on the argument count if the pipeline version were picked instead, but
% textProgressBar would silently treat the progress-dialog handle as a work total, so
% check all of them rather than trusting the addpath order.
shadowed = {'read_grouped_images', 'prepare_images', 'calculate_descriptors', ...
            'textProgressBar', 'get_proc_and_n_matches'};
for kk = 1:numel(shadowed)
    resolved = which(shadowed{kk});
    if isempty(resolved)
        error('diegest:helperNotFound', ...
              '%s was not found on the MATLAB path after setup.', shadowed{kk});
    end
    if ~strcmp(fileparts(resolved), app_path)
        error('diegest:pathShadowing', ...
              ['%s resolves to\n  %s\ninstead of the app variant in\n  %s\nRemove the conflicting ' ...
               'directory from the path, or restart MATLAB, and run diegest_setup again.'], ...
              shadowed{kk}, resolved, app_path);
    end
end

if isempty(which('vl_sift'))
    warning('diegest:noVLFeat', ...
            'VLFeat was not found on the MATLAB path. Run vl_setup from your VLFeat 0.9.21 installation before using the app.');
end

fprintf('diegest app path configured. Start the GUI with:  diegest\n');
end
