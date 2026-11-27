%% Lab 8: Hybrid Traditional + AI Image Classification
close all; clear; clc;
rng(42);

lab8Folder = fileparts(mfilename('fullpath'));
outputDir = fullfile(lab8Folder, 'screenshots');
if ~isfolder(outputDir)
    mkdir(outputDir);
end

%% 1) Load the sample image
targetImage = imread('peppers.png');

fig = figure('Position', [100 100 700 500]);
imshow(targetImage);
title('Original peppers image');
exportgraphics(fig, fullfile(outputDir, '01-original.png'));

%% 2) Traditional preprocessing: k-means color segmentation
labImage = rgb2lab(targetImage);
ab = single(labImage(:, :, 2:3));
numClusters = 2;
pixelLabels = imsegkmeans(ab, numClusters);

% Higher a* values indicate a shift toward red.
aChannel = labImage(:, :, 2);
meanA = zeros(numClusters, 1);
for cluster = 1:numClusters
    meanA(cluster) = mean(aChannel(pixelLabels == cluster));
end

[~, redCluster] = max(meanA);
mask = pixelLabels == redCluster;

% Keep the selected colors and set the other pixels to black.
isolatedImage = targetImage;
isolatedImage(repmat(~mask, 1, 1, 3)) = 0;
retainedPixelsPct = 100 * nnz(mask) / numel(mask);

fig = figure('Position', [100 100 1100 420]);
subplot(1,2,1); imshow(mask);
title(sprintf('Selected cluster, %.1f%% of pixels', retainedPixelsPct));
subplot(1,2,2); imshow(isolatedImage);
title('Image after color masking');
exportgraphics(fig, fullfile(outputDir, '02-segmentation.png'));

%% 3) AI classification: same network for both inputs
disp('Loading pretrained SqueezeNet...');
[net, classNames] = imagePretrainedNetwork('squeezenet');
inputSize = net.Layers(1).InputSize;

originalInput = imresize(targetImage, inputSize(1:2));
hybridInput = imresize(isolatedImage, inputSize(1:2));

originalScores = predict(net, single(originalInput));
hybridScores = predict(net, single(hybridInput));

[originalConfidence, originalIndex] = max(originalScores(:));
[hybridConfidence, hybridIndex] = max(hybridScores(:));

classNames = string(classNames);
originalLabel = classNames(originalIndex);
hybridLabel = classNames(hybridIndex);

%% 4) Save the comparison and print the results
pipeline = ["AI only"; "K-means + AI"];
topLabel = [originalLabel; hybridLabel];
confidencePct = 100 * [originalConfidence; hybridConfidence];

results = table(pipeline, topLabel, confidencePct, ...
    'VariableNames', {'Pipeline', 'TopLabel', 'ConfidencePct'});
disp(results);
writetable(results, fullfile(lab8Folder, 'lab8_results.csv'));

fig = figure('Position', [100 100 1050 480]);
subplot(1,2,1); imshow(originalInput);
title({'AI only: original image', ...
    sprintf('%s (%.1f%%)', char(originalLabel), confidencePct(1))}, ...
    'Interpreter', 'none');

subplot(1,2,2); imshow(hybridInput);
title({'Hybrid: segmented image', ...
    sprintf('%s (%.1f%%)', char(hybridLabel), confidencePct(2))}, ...
    'Interpreter', 'none');

exportgraphics(fig, fullfile(outputDir, '03-classification-comparison.png'));

fprintf('Top-label confidence change: %+.2f percentage points\n', ...
    confidencePct(2) - confidencePct(1));
fprintf('Figures saved to %s\n', outputDir);