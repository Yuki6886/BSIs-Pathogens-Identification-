%% ===============================================
% FNN vs 1D-CNN vs 1D-ResNet
% for SERS / Raman spectra analysis
% ===============================================
clear; clc; rng(42);


%% X: cell (N×1),  5075×1 double
% Y: categorical(N×1)
load('Xtrain_comb.mat');  
load('labels.mat');
labels = categorical(strtrim(lower(string(labels))));
X=Xtrain_comb
Y=labels
numSamples = size(X,1);
Xcell = cell(numSamples,1);
for i = 1:numSamples
    Xcell{i} = X(i,:);   %  [5075×1]
end

X = Xcell;
numClasses = numel(categories(Y));

% 5-fold
k = 5;
cvp = cvpartition(Y,'KFold',k);

% Initializes the result store
acc_FCN = zeros(k,1);
acc_CNN = zeros(k,1);
acc_ResNet = zeros(1, k);

%% ========== (1) FNN ==========
for fold = 1:k
    fprintf('===== Fold %d / %d =====\n', fold, k);
    trainIdx = training(cvp,fold);
    valIdx   = test(cvp,fold);

    XTrain = X(trainIdx);
    YTrain = Y(trainIdx);
    XVal   = X(valIdx);
    YVal   = Y(valIdx);
    layers_FCN = [
        featureInputLayer(5075)
        fullyConnectedLayer(256)
        batchNormalizationLayer
        reluLayer
        dropoutLayer(0.4)
        fullyConnectedLayer(128)
        reluLayer
        dropoutLayer(0.3)
        fullyConnectedLayer(numClasses)
        softmaxLayer
        classificationLayer];

    opts = trainingOptions('adam', ...
        'InitialLearnRate',1e-3, ...
        'MaxEpochs',40, ...
        'MiniBatchSize',32, ...
        'Shuffle','every-epoch', ...
        'Verbose',false, ...
        'ExecutionEnvironment','auto');

    %  cell to dlarray 
    XTrainMat = cell2mat(XTrain); % 5075×Ntrain
    XValMat = cell2mat(XVal); 

    net_FCN = trainNetwork(XTrainMat, YTrain, layers_FCN, opts);
    YPred = classify(net_FCN, XValMat);
    acc_FCN(fold) = mean(YPred == YVal);
    fprintf('FCN acc: %.2f%%\n', acc_FCN(fold)*100);
end
   %% ========== (2) 1D-CNN ==========
   for fold = 1:k
    fprintf('===== Fold %d / %d =====\n', fold, k);
    trainIdx = training(cvp,fold);
    valIdx   = test(cvp,fold);

    XTrain = X(trainIdx);
    YTrain = Y(trainIdx);
    XVal   = X(valIdx);
    YVal   = Y(valIdx);

    % 1D-CNN
    layers_CNN = [
        sequenceInputLayer(1,"MinLength",5075,"Name","input")
        
        convolution1dLayer(7,64,"Padding","same","Name","conv1")
        batchNormalizationLayer("Name","bn1")
        reluLayer("Name","relu1")
        maxPooling1dLayer(2,"Stride",2,"Name","pool1")

        convolution1dLayer(5,128,"Padding","same","Name","conv2")
        batchNormalizationLayer("Name","bn2")
        reluLayer("Name","relu2")
        maxPooling1dLayer(2,"Stride",2,"Name","pool2")

        convolution1dLayer(3,256,"Padding","same","Name","conv3")
        batchNormalizationLayer("Name","bn3")
        reluLayer("Name","relu3")
        globalAveragePooling1dLayer("Name","gap")

        fullyConnectedLayer(256,"Name","fc1")
        reluLayer("Name","relu_fc1")
        dropoutLayer(0.4,"Name","dropout1")

        fullyConnectedLayer(numClasses,"Name","fc_out")
        softmaxLayer("Name","softmax")
        classificationLayer("Name","classout")];

   
    opts = trainingOptions('rmsprop', ...
        'InitialLearnRate',3e-4, ...       
        'MaxEpochs',100, ...
        'MiniBatchSize',32, ...
        'Shuffle','every-epoch', ...
        'ValidationData',{XVal,YVal}, ...
        'ValidationFrequency',20, ...
        'ExecutionEnvironment','auto', ...
        'Verbose',false, ...
        'Plots','training-progress', ...
        'OutputNetwork','best-validation-loss');  % early stopping

    net_CNN = trainNetwork(XTrain, YTrain, layers_CNN, opts);
    YPred = classify(net_CNN, XVal);
    acc_CNN(fold) = mean(YPred == YVal);
    fprintf('CNN acc: %.2f%%\n', acc_CNN(fold)*100);
end

    %% ========== (3) 1D-ResNet =========
for fold = 1:k
    fprintf('===== Fold %d / %d =====\n', fold, k);

    trainIdx = training(cvp,fold);
    valIdx   = test(cvp,fold);

    XTrain = X(trainIdx);
    YTrain = Y(trainIdx);
    XVal   = X(valIdx);
    YVal   = Y(valIdx);

    % --- 1D ResNet ---
    numFilters = 32;   
    filterSize = 3;

    layers = [
        sequenceInputLayer(1,"MinLength",5075,"Name","input")
        convolution1dLayer(filterSize,numFilters,"Padding","same","Name","convInput")
        batchNormalizationLayer("Name","bnInput")
        reluLayer("Name","reluInput")
    ];

    % === Res 1 ===
    blk1 = [
        convolution1dLayer(filterSize,numFilters,"Padding","same","Name","conv1_1")
        batchNormalizationLayer("Name","bn1_1")
        reluLayer("Name","relu1_1")
        convolution1dLayer(filterSize,numFilters,"Padding","same","Name","conv1_2")
        batchNormalizationLayer("Name","bn1_2")
        additionLayer(2,"Name","add1")
        reluLayer("Name","relu1_2")
    ];

    % === Res 2 ===
    blk2 = [
        convolution1dLayer(filterSize,numFilters,"Padding","same","Name","conv2_1")
        batchNormalizationLayer("Name","bn2_1")
        reluLayer("Name","relu2_1")
        convolution1dLayer(filterSize,numFilters,"Padding","same","Name","conv2_2")
        batchNormalizationLayer("Name","bn2_2")
        additionLayer(2,"Name","add2")
        reluLayer("Name","relu2_2")
    ];

    % === Head ===
    head = [
        globalAveragePooling1dLayer("Name","gap")
        fullyConnectedLayer(128,"Name","fc1")
        reluLayer("Name","relu_fc")
        dropoutLayer(0.4,"Name","dropout")
        fullyConnectedLayer(numClasses,"Name","fc_out")
        softmaxLayer("Name","softmax")
        classificationLayer("Name","classoutput")
    ];

    % === layerGraph ===
    lgraph = layerGraph([layers; blk1; blk2; head]);

    lgraph = connectLayers(lgraph,"reluInput","add1/in2");
    lgraph = connectLayers(lgraph,"relu1_2","add2/in2");

    
    opts_ResNet = trainingOptions('adam', ...
        'InitialLearnRate',5e-4, ...
        'MaxEpochs',40, ...
        'MiniBatchSize',32, ...
        'Shuffle','every-epoch', ...
        'Verbose',false);

    
    net_ResNet = trainNetwork(XTrain,YTrain,lgraph,opts_ResNet);

    
    [YPred,~] = classify(net_ResNet,XVal);
    acc_ResNet(fold) = mean(YPred == YVal);
    fprintf('Fold %d ResNet acc: %.2f%%\n', fold, acc_ResNet(fold)*100);
end


%% 
meanAcc = [mean(acc_FCN), mean(acc_CNN), mean(acc_ResNet)];
stdAcc  = [std(acc_FCN), std(acc_CNN), std(acc_ResNet)];
models = {'FCN','1D-CNN','1D-ResNet'};

fprintf('\n===== Mean Accuracy =====\n');
for i = 1:numel(models)
    fprintf('%s: %.2f%% ± %.2f%%\n', models{i}, meanAcc(i)*100, stdAcc(i)*100);
end


