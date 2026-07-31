classdef textProgressBar < handle
    properties (SetAccess = private)
        totalWork
        currentWork
        lastWork
        Msg
        barLen
    end
    properties (SetAccess = private, Dependent)
        MsgLen
    end
    properties (Access = private)
        printInterval
        workInterval
        lastPrintTime
        startTime
    end
    methods
        function obj = textProgressBar(total, workInterval, barLen)
            if ~exist('total', 'var')
                total = 100;
            end
            if ~exist('workInterval', 'var')
                workInterval = total/100;
            end
            if ~exist('barLen', 'var')
                barLen = 30;
            end
            obj.totalWork = total;
            obj.workInterval = workInterval; % threshold for refresh
            obj.barLen = barLen; % length of the progress bar
            obj.currentWork = 0;
            obj.lastWork=0;
            obj.printInterval = 0.01; % minimum time interval between printing
            obj.Msg = ['[' repmat(' ', 1, obj.barLen) '] (' ...
                        num2str(0, '%.2f') '%%), (' num2str(0) '/' num2str(obj.totalWork) '), '...
                        'elapsed 00:00:00, remaining Inf'];
            fprintf(obj.Msg);
            obj.startTime = tic;
            obj.lastPrintTime = obj.startTime;
        end
        function delete(~)
            fprintf('\n');
        end
        function l = get.MsgLen(obj)
            l = length(obj.Msg);
        end
        function updateProgress(obj, n)
            if (nargin==1)
                n=1;
            end
            if (isnumeric(n))
                obj.currentWork = obj.currentWork+n;
                newProgress = ceil(obj.currentWork/obj.totalWork*obj.barLen);                
                if ((toc(obj.lastPrintTime) > obj.printInterval && abs(obj.lastWork-obj.currentWork) >= obj.workInterval) || obj.currentWork == obj.totalWork)
                    obj.lastWork=obj.currentWork;
                    elapsed = toc(obj.startTime);
                    remaining = (obj.totalWork/obj.currentWork - 1) * elapsed;
                    elapsed = seconds(elapsed);
                    elapsed.Format = 'hh:mm:ss';
                    remaining = seconds(remaining);
                    remaining.Format = 'hh:mm:ss';
                    fprintf(repmat('\b', 1, obj.MsgLen-1)); %-1 because %% prints as 1 character
                    obj.Msg = ['[' repmat('*', 1, newProgress) repmat(' ', 1, obj.barLen-newProgress) '] (' ...
                        num2str(obj.currentWork/obj.totalWork*100, '%.2f') '%%), (' ...
                        num2str(obj.currentWork) '/' num2str(obj.totalWork) '), ' ...
                        'elapsed ' char(elapsed) ', remaining ' char(remaining)];
                    fprintf(obj.Msg);
                    obj.lastPrintTime = tic;
                end
            end
        end
    end
end