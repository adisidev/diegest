function [images, dataset_metadata] = load_image_dataset(mat_path)
%LOAD_IMAGE_DATASET Load schema pixels into the publication pipeline struct.
report = validate_image_dataset(mat_path);
if ~report.valid
    error('diegest:InvalidDataset', 'Invalid dataset MAT file: %s', mat_path);
end

data = load(mat_path, 'image_data', 'filenames', 'folders', ...
    'group_labels', 'dataset_metadata', 'sha256');
n = numel(data.image_data);
images = struct('im', cell(n, 1), 'landmarks', cell(n, 1), ...
    'size', cell(n, 1), 'name', cell(n, 1), 'folder', cell(n, 1), ...
    'group', cell(n, 1), 'sha256', cell(n, 1));
for i = 1:n
    images(i).im = double(data.image_data{i}) ./ 255;
    images(i).size = size(data.image_data{i});
    images(i).name = char(data.filenames(i));
    images(i).folder = char(data.folders(i));
    images(i).group = data.group_labels(i);
    images(i).sha256 = char(data.sha256(i));
end
dataset_metadata = data.dataset_metadata;
end
