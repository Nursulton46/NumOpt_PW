function plot_final_top_view(run_dir,show_figures)
%PLOT_FINAL_TOP_VIEW Create the two n=2 figures from run_final_assignment.
%   plot_final_top_view                       newest run with saved 2D data
%   plot_final_top_view(final_run_dir)        a specific output directory
%   plot_final_top_view(final_run_dir,false)  files only, no windows
% The solver histories come from disk. Only the contour grid is evaluated.
    if nargin<1 || isempty(run_dir)
        root = fullfile(fileparts(mfilename('fullpath')),'final_runs');
        files = dir(fullfile(root,'run_*','top_view_data.mat'));
        assert(~isempty(files),'Run run_final_assignment with n=2 enabled first.');
        folders = sort({files.folder});
        run_dir = folders{end};
    end
    if nargin<2, show_figures = usejava('desktop'); end
    run_dir = char(run_dir);
    datafile = fullfile(run_dir,'top_view_data.mat');
    assert(isfile(datafile),'Missing saved paths: %s',datafile);
    S = load(datafile,'paths','settings');
    out = fullfile(run_dir,'figures');
    if ~isfolder(out), mkdir(out); end
    fprintf('Plot data: %s\n',datafile);
    for problem = [14 16]
        if problem==14
            f = pr14_functions();
            methods = {'PR-CG','TNM'};
        else
            f = pr16_functions(S.settings.p_param);
            methods = {'FR-CG','TNM'};
        end
        R = S.paths([S.paths.problem]==problem & [S.paths.n]==2);
        assert(numel(R)==12,'Expected 12 paths for Problem %d.',problem);
        [x,y,z,levels] = contour_grid(R,f);
        fig = figure('Visible','off','Color','w','MenuBar','none', ...
            'ToolBar','none','NumberTitle','off','Units','pixels', ...
            'Name',sprintf('Problem %d top view',problem),'Position',[40 40 1560 1050]);
        tl = tiledlayout(fig,2,3,'TileSpacing','compact','Padding','compact');
        title(tl,sprintf('Problem %d   |   Optimization paths in two dimensions',problem), ...
            'FontWeight','bold','FontSize',17);
        xlabel(tl,'Circle = start     Diamond = CG endpoint     Cross = TNM endpoint', ...
            'FontSize',11);
        starts = {'Prescribed','Random'};
        modes = {'Exact derivatives','Exact gradient, FD Hessian','FD derivatives'};
        colors = [0.00 0.32 0.64; 0.83 0.27 0.04];
        styles = {'-','--'};
        markers = {'d','x'};
        for row = 1:2
            for mode = 1:3
                ax = nexttile(tl);
                hold(ax,'on');
                if isprop(ax,'Toolbar') && ~isempty(ax.Toolbar)
                    ax.Toolbar.Visible = 'off';
                end
                if numel(levels)>1
                    contour(ax,x,y,z,levels,'LineColor',[0.76 0.79 0.82], ...
                        'LineWidth',0.65,'HandleVisibility','off');
                end
                handles = gobjects(1,2);
                labels = cell(1,2);
                ends = zeros(2,2);
                for m = 1:2
                    index = strcmp({R.start_type},starts{row}) & [R.mode]==mode & ...
                            strcmp({R.method},methods{m});
                    assert(nnz(index)==1,'Missing or duplicate path for %s.',methods{m});
                    a = R(index);
                    X = a.xseq;
                    if m==1, x0 = X(:,1); end
                    assert(isequal(X(:,1),x0),'Methods have different starting points.');
                    ends(:,m) = X(:,end);
                    handles(m) = plot(ax,X(1,:),X(2,:),'Color',colors(m,:), ...
                        'LineStyle',styles{m},'LineWidth',2.1);
                    labels{m} = path_label(a);
                end
                plot(ax,x0(1),x0(2),'ko','MarkerFaceColor','white', ...
                    'LineWidth',1.6,'MarkerSize',8,'HandleVisibility','off');
                for m = 1:2
                    plot(ax,ends(1,m),ends(2,m),markers{m},'Color',colors(m,:), ...
                        'LineWidth',1.8,'MarkerSize',11-2*(m-1),'HandleVisibility','off');
                end
                axis(ax,'equal');
                xlim(ax,[x(1) x(end)]); ylim(ax,[y(1) y(end)]);
                set(ax,'FontSize',10,'Box','on','TickDir','out');
                xlabel(ax,'x_1'); ylabel(ax,'x_2');
                title(ax,sprintf('%s start  /  %s',starts{row},modes{mode}), ...
                    'FontSize',11,'FontWeight','bold');
                legend(ax,handles,labels,'Location','southoutside','Box','off', ...
                    'Interpreter','tex','FontSize',10,'AutoUpdate','off');
            end
        end
        base = fullfile(out,sprintf('problem%d_top_view',problem));
        export_files(fig,base);
        if show_figures && isgraphics(fig,'figure')
            set(fig,'Visible','on');
            movegui(fig,'onscreen');
        elseif isgraphics(fig,'figure')
            close(fig);
        end
    end
end

function [x,y,z,levels] = contour_grid(R,f)
    % All six panels use identical limits and levels for this problem.
    all_xy = cell(1,numel(R));
    for j = 1:numel(R)
        X = R(j).xseq;
        assert(isequal(size(X),[2 R(j).iterations+1]) && all(isfinite(X(:))), ...
            'Invalid path in run %d.',R(j).run_id);
        all_xy{j} = X;
    end
    points = [all_xy{:}];
    lo = min(points,[],2);
    hi = max(points,[],2);
    center = (lo+hi)/2;
    half = 0.59*max([hi-lo; 0.25]);
    x = linspace(center(1)-half,center(1)+half,200);
    y = linspace(center(2)-half,center(2)+half,200);
    z = NaN(numel(y),numel(x));
    for i = 1:numel(x)
        for j = 1:numel(y)
            z(j,i) = f([x(i);y(j)]);
        end
    end
    v = sort(z(isfinite(z)));
    assert(~isempty(v),'No finite objective values on the contour grid.');
    levels = unique(v(1+round((numel(v)-1)*linspace(0,1,24).^2)));
end

function label = path_label(a)
    label = sprintf('%s, k=%d',a.method,a.iterations);
    if isfinite(a.h_gradient)
        label = [label sprintf(', h_g=10^{%d}',round(log10(a.h_gradient)))];
    end
    if isfinite(a.h_hessian)
        label = [label sprintf(', h_H=10^{%d}',round(log10(a.h_hessian)))];
    end
    if ~a.success
        if a.flag==3
            label = [label ', exact check failed'];
        else
            label = [label sprintf(', flag %d',a.flag)];
        end
    end
end

function export_files(fig,base)
    % Save editable data first. Export while hidden so the mouse cannot
    % activate an axes toolbar or accidentally close the figure mid-print.
    set(fig,'PaperUnits','inches');
    set(fig,'PaperSize',[15.6 10.5],'PaperPosition',[0 0 15.6 10.5], ...
        'PaperPositionMode','manual','InvertHardcopy','off');
    drawnow;
    figfile = [base '.fig'];
    savefig(fig,figfile);
    fprintf('Saved %s\n',figfile);
    for ext = {'png','pdf'}
        outfile = [base '.' ext{1}];
        try
            if isgraphics(fig,'figure')
                active = fig;
            else
                active = openfig(figfile,'new','invisible');
            end
            print(active,outfile,['-d' ext{1}],'-r300');
            fprintf('Saved %s\n',outfile);
        catch err
            warning('FinalPlots:PrintFailed','Unable to print %s: %s',outfile,err.message);
        end
        if ~isgraphics(fig,'figure') && exist('active','var') && isgraphics(active,'figure')
            close(active);
        end
    end
end
