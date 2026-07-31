function ok = verify_reproducibility(strict)
%VERIFY_REPRODUCIBILITY Check package structure and available publication data.
arguments
    strict (1,1) logical = false
end

script_dir = fileparts(mfilename('fullpath'));
repo = fileparts(script_dir);
addpath(fullfile(repo, 'matlab', 'data'));
required = ["README.md", "config/datasets.json", ...
    "config/publication_hyperparameters.csv", ...
    "matlab/publication/main.m", "matlab/data/export_grouped_images.m", ...
    "R/publication/diegest_cluster.R", "R/publication/MCMC_functions.r", ...
    "R/publication/utility.r"];
errors = strings(0, 1);
for item = required
    if ~isfile(fullfile(repo, item))
        errors(end + 1) = "Missing package file: " + item;
    end
end

manifest = jsondecode(fileread(fullfile(repo, 'config', 'datasets.json')));
datasets = manifest.datasets;
pending = strings(0, 1);
for i = 1:numel(datasets)
    dataset = datasets(i);
    path = fullfile(repo, dataset.mat_path);
    if ~isfile(path)
        pending(end + 1) = string(dataset.id);
        fprintf('[MISSING] %s: %s\n', dataset.id, dataset.mat_path);
        continue
    end
    report = validate_image_dataset(path, dataset.expected_images, dataset.expected_dies);
    if report.valid
        fprintf('[OK] %s: %d images, %d groups\n', dataset.id, ...
            report.image_count, report.group_count);
    else
        fprintf('[INVALID] %s: %s\n', dataset.id, join(report.errors, '; '));
        errors = [errors; string(dataset.id) + ": " + report.errors(:)]; %#ok<AGROW>
    end
end

if ~isempty(pending)
    fprintf('%d dataset(s) missing: %s\n', numel(pending), join(pending, ', '));
end
if strict && ~isempty(pending)
    errors(end + 1) = "Strict mode: missing datasets are failures.";
end
ok = isempty(errors);
if ok
    fprintf('Package verification passed%s.\n', ternary(isempty(pending), '', ' with missing data'));
else
    error('diegest:VerificationFailed', '%s', join(errors, newline));
end
end

function value = ternary(condition, when_true, when_false)
if condition
    value = when_true;
else
    value = when_false;
end
end
