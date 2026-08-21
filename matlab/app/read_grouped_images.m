function [images, errors] = read_grouped_images(readDirectory, console, pbar)
% READ_GROUPED_IMAGES  Read a directory of grouped coin photographs (app variant).
%
% Recursively reads every *.jpg under readDirectory, converts to grayscale floating point, and records the containing subfolder as the group. Same method as matlab/pipeline/helper_functions/read_grouped_images.m; it differs in taking a uilabel `console` and a uiprogressdlg `pbar` for GUI progress reporting instead of printing, and in the ImageMagick fallback for JPEGs that imread refuses.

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
    p = textProgressBar(pbar, numImages); % Progress bar
    for k = 1:numImages 
        try 
            im = imread(fullfile(imNames(k).folder, imNames(k).name));
        catch
            % A few JPEGs (unusual colour profiles, CMYK) cannot be read directly by imread.
            % If ImageMagick is available on the system PATH, convert a copy to sRGB and read that.
            % The index is recorded in `errors` so the caller can see which images needed this.
            fname = fullfile(imNames(k).folder, imNames(k).name);
            [fdir, fbase] = fileparts(fname);
            newfname = fullfile(fdir, sprintf('%s_rgb.jpg', fbase));
            converted = false;
            for cmd = ["magick", "convert"]
                status = system(sprintf('%s "%s" -colorspace "sRGB" "%s"', cmd, fname, newfname));
                if status == 0 && isfile(newfname)
                    converted = true;
                    break
                end
            end
            if ~converted
                error('diegest:unreadableImage', ...
                      ['Could not read %s, and no ImageMagick executable (magick or convert) was found ' ...
                       'on the system PATH to convert it to sRGB.'], fname);
            end
            im = imread(newfname);
            errors = [errors k]; %#ok<AGROW>
        end
           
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
    console.Text = sprintf('Read %d images.\n', numImages);

end