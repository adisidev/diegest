%% Function definitions #####################################
%  ##########################################################

% imList is cell array whose each element is a cell array of images from
% one folder. numImages is an array containing the number of images in each folder.
function [images, errors] = read_grouped_images(readDirectory)
    fprintf('Reading images...\n');
    % Initialise group names and filenames
    imNames = dir(fullfile(readDirectory, '**/*.jpg')); 
    directoryNameToErase = [GetFullPath(readDirectory), filesep];
    imGroups = erase({imNames(:).folder}.', directoryNameToErase);
    %ByName = erase({imNames(:).name}.', wildcardPattern + "\"); %this also erases all the directory information
    %ByName = erase(ByName, ".jpg");

    numImages = length(imNames);
    
    % Initialise list of images
    images = struct('im', cell(numImages, 1), 'landmarks', cell(numImages, 1), ...
                    'size', cell(numImages, 1), 'name', cell(numImages, 1), ...
                    'folder', cell(numImages, 1), 'group', cell(numImages, 1));
    errors = [];
    p = textProgressBar(numImages); % Progress bar
    for k = 1:numImages 
        im = imread(fullfile(imNames(k).folder, imNames(k).name));
           
        if (ndims(im) == 3) % Convert image to grayscale if necessary
            im = rgb2gray(im);
        end

        % convert image to floating point
        im = double(im)./255; 
        images(k).im = im;
        images(k).size = size(im);
        images(k).name = imNames(k).name;
        images(k).folder = char(imGroups(k));
        %images(k).byname = char(ByName(k));
        p.updateProgress();

    end

    delete(p);
    [~, ~, ic] = unique({images.folder});
    ic = num2cell(ic);
    [images.group] = ic{:};
    fprintf('Read %d images.\n', numImages);

end
