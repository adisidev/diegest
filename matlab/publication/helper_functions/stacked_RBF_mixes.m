% store all mixed kernel matrices that will be needed in a 3d matrix
function R = stacked_RBF_mixes(l,c)
    % Python starts vector indexing at 0, Matlab starts at 1.
    % Matlab does not need to creata a zero matrix first, like for the below 
    % assignment any R = zeros(2*c+1,2*c+1,(2*c+1)^2);
    for j = -c:c
        for k = -c:c
            R(:,:,(j+c)*(2*c+1)+k+c+1) = RBF_mix(j,k,l,c);
        end
    end
end
