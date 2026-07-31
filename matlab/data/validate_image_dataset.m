function report = validate_image_dataset(mat_path, expected_images, expected_groups)
%VALIDATE_IMAGE_DATASET Perform lightweight structural checks on a schema MAT.
arguments
    mat_path (1,1) string
    expected_images (1,1) double = NaN
    expected_groups (1,1) double = NaN
end

report = struct('valid', false, 'image_count', 0, 'group_count', 0, ...
    'errors', strings(0, 1));
if ~isfile(mat_path)
    report.errors(end + 1) = "File not found: " + mat_path;
    return
end

fid = fopen(mat_path, 'r');
file_cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
header = char(fread(fid, 128, '*char').');
if ~contains(header, 'MATLAB 7.3 MAT-file')
    report.errors(end + 1) = "File is not MATLAB v7.3 format.";
end

required = ["image_data", "filenames", "folders", "group_labels", ...
    "dataset_metadata", "sha256"];
info = whos('-file', mat_path);
missing = setdiff(required, string({info.name}));
if ~isempty(missing)
    report.errors(end + 1) = "Missing variables: " + join(missing, ", ");
    return
end

required_cells = cellstr(required);
data = load(mat_path, required_cells{:});
n = numel(data.image_data);
lengths = [numel(data.filenames), numel(data.folders), ...
    numel(data.group_labels), numel(data.sha256)];
if ~iscell(data.image_data) || any(lengths ~= n)
    report.errors(end + 1) = "Image and metadata arrays must have equal lengths.";
end
for i = 1:n
    if ~isa(data.image_data{i}, 'uint8') || ndims(data.image_data{i}) ~= 2
        report.errors(end + 1) = "image_data{" + i + "} is not 2-D uint8.";
        break
    end
end
if any(data.group_labels < 1) || any(mod(data.group_labels, 1) ~= 0)
    report.errors(end + 1) = "group_labels must be positive integers.";
end
hashes = string(data.sha256);
if any(strlength(hashes) ~= 64) || any(cellfun(@isempty, ...
        regexp(cellstr(hashes), '^[0-9a-f]{64}$', 'once')))
    report.errors(end + 1) = "sha256 values must be 64 lowercase hexadecimal characters.";
end
report.image_count = n;
report.group_count = numel(unique(data.group_labels));
if ~isnan(expected_images) && n ~= expected_images
    report.errors(end + 1) = sprintf('Expected %d images, found %d.', expected_images, n);
end
if ~isnan(expected_groups) && report.group_count ~= expected_groups
    report.errors(end + 1) = sprintf('Expected %d groups, found %d.', ...
        expected_groups, report.group_count);
end
if ~isstruct(data.dataset_metadata) || ...
        ~isfield(data.dataset_metadata, 'schema_name') || ...
        ~strcmp(data.dataset_metadata.schema_name, 'diegest.image-dataset') || ...
        ~isfield(data.dataset_metadata, 'schema_version') || ...
        ~strcmp(data.dataset_metadata.schema_version, '1.0.0')
    report.errors(end + 1) = "Invalid or missing dataset schema metadata.";
end
report.valid = isempty(report.errors);
end
