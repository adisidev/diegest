function export_grouped_images(source_dir, output_mat, dataset_id)
%EXPORT_GROUPED_IMAGES Export recursively grouped images to the diegest schema.
arguments
    source_dir (1,1) string
    output_mat (1,1) string
    dataset_id (1,1) string
end

source_dir = string(GetFullPath(char(source_dir)));
if ~isfolder(source_dir)
    error('diegest:SourceNotFound', 'Source directory does not exist: %s', source_dir);
end

entries = dir(fullfile(source_dir, '**', '*'));
entries = entries(~[entries.isdir]);
extensions = lower(string(cellfun(@(x) get_extension(x), {entries.name}, ...
    'UniformOutput', false)));
accepted = [".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"];
entries = entries(ismember(extensions, accepted));
if isempty(entries)
    error('diegest:NoImages', 'No supported images found under %s.', source_dir);
end

full_paths = string(fullfile({entries.folder}, {entries.name}));
relative_paths = erase(full_paths, source_dir + filesep);
[~, order] = sortrows([lower(relative_paths(:)), relative_paths(:)], [1 2]);
entries = entries(order);
relative_paths = relative_paths(order);

% Skip byte-identical duplicate files, keeping the first in sorted order.
all_sha = strings(numel(entries), 1);
for i = 1:numel(entries)
    all_sha(i) = file_sha256(fullfile(entries(i).folder, entries(i).name));
end
[~, first_idx] = unique(all_sha, 'stable');
skipped = setdiff((1:numel(entries)).', first_idx);
for i = skipped(:).'
    original = relative_paths(find(all_sha == all_sha(i), 1));
    fprintf('Skipping %s: byte-identical to %s\n', relative_paths(i), original);
end
entries = entries(first_idx);
relative_paths = relative_paths(first_idx);
all_sha = all_sha(first_idx);

n = numel(entries);
image_data = cell(n, 1);
filenames = strings(n, 1);
folders = strings(n, 1);
sha256 = strings(n, 1);
for i = 1:n
    path = fullfile(entries(i).folder, entries(i).name);
    [im, map] = imread(path);
    if ~isempty(map)
        im = ind2gray(im, map);
    elseif ndims(im) == 3
        im = rgb2gray(im);
    elseif ndims(im) ~= 2
        error('diegest:UnsupportedImage', 'Expected 2-D or RGB image: %s', path);
    end
    image_data{i} = im2uint8(im);
    filenames(i) = string(entries(i).name);
    folder = string(entries(i).folder);
    folder = erase(folder, source_dir + filesep);
    if folder == source_dir
        folder = ".";
    end
    folders(i) = folder;
    sha256(i) = all_sha(i);
end

group_names = unique(folders, 'sorted');
[~, group_labels] = ismember(folders, group_names);
group_labels = double(group_labels);
dataset_metadata = struct( ...
    'schema_name', 'diegest.image-dataset', ...
    'schema_version', '1.0.0', ...
    'dataset_id', char(dataset_id), ...
    'created_utc', char(datetime('now', 'TimeZone', 'UTC', ...
        'Format', 'yyyy-MM-dd''T''HH:mm:ss''Z''')), ...
    'image_count', n, ...
    'group_count', numel(group_names), ...
    'group_names', group_names, ...
    'relative_paths', relative_paths, ...
    'grayscale_conversion', 'MATLAB rgb2gray or ind2gray; im2uint8', ...
    'pixel_storage', 'grayscale uint8 at source resolution');

output_parent = fileparts(output_mat);
if strlength(output_parent) > 0 && ~isfolder(output_parent)
    mkdir(output_parent);
end
save(output_mat, 'image_data', 'filenames', 'folders', 'group_labels', ...
    'dataset_metadata', 'sha256', '-v7.3');
report = validate_image_dataset(output_mat);
if ~report.valid
    error('diegest:ExportValidationFailed', '%s', join(report.errors, newline));
end
fprintf('Exported %d images in %d groups to %s\n', n, numel(group_names), output_mat);
end

function extension = get_extension(name)
[~, ~, extension] = fileparts(name);
end

function value = file_sha256(path)
stream = java.io.FileInputStream(java.io.File(path));
cleanup = onCleanup(@() stream.close()); %#ok<NASGU>
digest = java.security.MessageDigest.getInstance('SHA-256');
buffer = zeros(1, 1024 * 1024, 'int8');
while true
    count = stream.read(buffer, 0, numel(buffer));
    if count < 0
        break
    end
    digest.update(buffer(1:count));
end
value = lower(string(reshape(dec2hex(typecast(digest.digest(), 'uint8'), 2).', 1, [])));
end
