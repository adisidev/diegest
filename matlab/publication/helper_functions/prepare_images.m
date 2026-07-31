% pre-process images and calculate landmarks (shorter structure version of
% the function; used at the moment)
function prepared = prepare_images(images,width,tv1,clip1,tv2, no_of_lms, c, RBF2, R, rad_cut, cut)
    % Accepts a struct array of images in the format output by readImages,
    % cuts, resize to height (keeping aspect ratio) and does 
    % clahe and tv, and calculates the GP landmarks. Output format like readGroupedImages 
    % but replace images with TV-smoothed images and fill the landmarks field

    n_images = length(images);
    % Initialize structure
    prepared = struct('im', cell(n_images, 1), 'landmarks', cell(n_images, 1));
    
    % Items required to track progress
    fprintf('Begin preparing images and computing landmarks.\n');
    q = parallel.pool.DataQueue;
    p = textProgressBar(n_images);
    afterEach(q, @(x)(p.updateProgress(x))); 
   
    % Parallel loop
    parfor i = 1:n_images
        im = im_cut(images(i).im); 
        im = single(im);  %BDmatch wants single?
        im = im_to_width(im,width);
        im = im(1+cut:end-cut,1+cut:end-cut);
        im = adaptTVdenoise(im, tv1);
        im = adapthisteq(im, 'ClipLimit', clip1);
        im = adaptTVdenoise(im,tv2);
        prepared(i).im = im;
        prepared(i).landmarks = get_lms(im, no_of_lms, c, RBF2, R, rad_cut);
        send(q, 1);
    end
    delete(p);
    fprintf('Preparing images and landmark computation complete.\n');
end

% cut image to touch coin edges
function out = im_cut(im)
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

% laplace weights (using highpass wavelet coeffis gives virtually same
% results (see diagnostic script))
function w = get_w_laplace(im)
    w = 10*abs(conv2(im, [1, 1, 1; 1,-8, 1; 1, 1, 1], 'valid'));     
end

% get prior covariance matrix (with radius_cut)
function KWtrace = get_KWtrace(w,RBF2,rad_cut)
    [j, k]    = meshgrid(1:size(w,2),1:size(w,1)); 
    radius    = (min(size(w,1),size(w,2)) - rad_cut)/2;
    w_cut     = w.*((j-size(w,2)/2).^2 + (k-size(w,1)/2).^2 <= radius^2);
    KWtrace   = conv2(w_cut, RBF2, 'same');
end

% Greedy keypoint choosing function/loop: output is 2times(no_of_lms) vector; each column 
% contains row and col indices of one keypoint/landmark
function P = get_lms(im, no_of_lms, c, RBF2, R, rad_cut)
    im = double(im);
    w       = get_w_laplace(im);
    KWtrace = get_KWtrace(w,RBF2, rad_cut);

    [new_x,new_y] = find( KWtrace == max(max(KWtrace)));  % indices of maximum matrix element
    lm_idx_x = [new_x];
    lm_idx_y = [new_y];
    
    %treat boundary issues:
    w_pad    = padarray(w,[c c],0);
    K        = KWtrace(new_x,new_y);
    S_no_pad = KWtrace;

    for i = 0:no_of_lms-2
        for j = -c:c
            for k = -c:c
                KW_s(c+j+1,c+k+1) = sum( w_pad(new_x:new_x+2*c,new_y:new_y+2*c).*R(:,:,(j+c)*(2*c+1)+k+c+1),'all');
            end
        end
    
    S = padarray(S_no_pad,[c c],0);
    % get posterior uncertainty matrix      
    S(new_x:new_x+2*c,new_y:new_y+2*c) = S(new_x:new_x+2*c,new_y:new_y+2*c) - (1/K)*KW_s.^2;

    S_no_pad = S(c+1:end-c,c+1:end-c);
    % find next landmark
    [new_x,new_y] = find( S_no_pad == max(max(S_no_pad)));
    % append next landmark to the list
    lm_idx_x = [lm_idx_x new_x];
    lm_idx_y = [lm_idx_y new_y];
    % update for "inverse matrix"
    K = KWtrace(new_x,new_y);
    end
    P = vertcat(lm_idx_x,lm_idx_y);
end