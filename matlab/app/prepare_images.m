% pre-process images (app variant: does NOT compute landmarks; see calculate_landmarks.m)
function prepared = prepare_images(images,width,tv1,clip1,tv2, cut, console, pbar)
    % Accepts a struct array of images in the format output by read_grouped_images, resizes to a fixed height (keeping aspect ratio), and applies TV denoising, CLAHE, and TV denoising again. Output format is like read_grouped_images, with the images replaced by their TV-smoothed versions and an empty `landmarks` field for calculate_landmarks.m to fill.
    % This differs from matlab/pipeline/helper_functions/prepare_images.m, which also computes the GP keypoints in the same parfor. The app splits the two so the user can re-run keypoint construction with new n_landmarks / rad_cut / inner_rad / outer_rad values without re-reading and re-preprocessing the images.

    n_images = length(images);
    % Initialize structure
    prepared = struct('im', cell(n_images, 1), 'landmarks', cell(n_images, 1));
    
    % Items required to track progress
    % fprintf('Begin preparing images and computing landmarks.\n');
    q = parallel.pool.DataQueue;
    p = textProgressBar(pbar, n_images);
    afterEach(q, @(x)(p.updateProgress(x))); 
   
    % Parallel loop
    parfor i = 1:n_images
        % im = im_cut(images(i).im); 
        im = images(i).im;
        im = single(im);  % vl_sift requires single precision input
        im = im_to_width(im,width);
        im = im(1+cut:end-cut,1+cut:end-cut);
        im = adaptTVdenoise(im, tv1);
        im = adapthisteq(im, 'ClipLimit', clip1);
        im = adaptTVdenoise(im,tv2);
        prepared(i).im = im;
        send(q, 1);
    end
    delete(p);
    console.Text = sprintf('%d images pre-processed.\n', n_images);
end

% cut image to touch coin edges
% Kept for reference and deliberately not called: the call is commented out in the parfor above because the app expects images that are already cropped to the coin, and the heuristic below misfires on some backgrounds. The pipeline version (matlab/pipeline/helper_functions/prepare_images.m) does apply it.
function out = im_cut(im) %#ok<DEFNU>
    im_temp = im;
    im_temp( im_temp > 200 ) = 255;    %since for some images the white outside is not really white
    im  = im(any(diff(im_temp,1,2) ~= 0, 2),:);
    im  = im(:,any(diff(im_temp,1,1) ~= 0, 1));
    out = im;
end

%(resize image to equal prescribed width) 
%function out = im_to_width(im,width)
%    height  = round(size(im,1) * (width/size(im,2)));
%    out = imresize(im, [height,width]);
%end
% Achtung, I changed to prescribed equal height for easier visualization, but still call it im_to_width
function out = im_to_width(im,height)
    width  = round(size(im,2) * (height/size(im,1)));
    out = imresize(im, [height,width]);
end