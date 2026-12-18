clc;
clear;
close all;

%% Load previously saved experiments (no solver reruns)
results_file = 'assignment_results.mat';
output_dir = 'figures';
assert(isfile(results_file), 'Missing %s. Run main first.', results_file);
S = load(results_file);
assert(isfield(S,'results') && isfield(S,'settings') && ...
       isfield(S,'starting_points'), 'Incomplete results MAT file.');
R = S.results;

% Load only the prescribed configurations chosen for the report.
% New main2 stores the indices; older main2 files store the selected table.
if isfield(S,'selected_indices')
    prescribed_idx = S.selected_indices;
elseif isfield(S,'prescribed_selected')
    T = S.prescribed_selected;
    prescribed_idx = zeros(1,height(T));
    for a = 1:height(T)
        mask = [R.problem] == T.problem(a) & [R.n] == T.n(a) & ...
            strcmp({R.method},T.method(a)) & ...
            strcmp({R.start_type},'Prescribed') & [R.mode] == T.mode(a);
        cand = find(mask);
        match = arrayfun(@(b) isequaln(R(b).h_gradient,T.h_gradient(a)) && ...
                              isequaln(R(b).h_hessian,T.h_hessian(a)),cand);
        idx = cand(match);
        assert(numel(idx) == 1,'Cannot uniquely match selected prescribed run.');
        prescribed_idx(a) = idx;
    end
else
    error('Missing selected prescribed configurations in results file.');
end

random_idx = find(strcmp({R.start_type},'Random'));
idx = [prescribed_idx(:); random_idx(:)];
idx = unique(idx,'stable');
idx = idx([R(idx).n] == 2);
assert(~isempty(idx),'No n=2 experiment results were saved.');

[f14,~,~,~,~] = pr14_functions();
[f16,~,~,~,~] = pr16_functions(S.settings.p_param);
objectives = {f14,f16};
problems = [14,16];
methods = {{'PR-CG','TNM'},{'FR-CG','TNM'}};
start_types = {'Prescribed','Random'};
mode_names = {'Exact derivatives','Exact gradient / FD Hessian', ...
              'FD gradient / FD Hessian'};
colors = [0.00 0.45 0.74; 0.85 0.33 0.10];
styles = {'-','--'};
if ~isfolder(output_dir), mkdir(output_dir); end

%% One figure per problem; rows are starting points, columns derivative modes
for pp = 1:numel(problems)
    problem = problems(pp);
    f = objectives{pp};
    allowed = methods{pp};
    chosen = idx([R(idx).problem] == problem & ...
                 ismember({R(idx).method},allowed));
    assert(~isempty(chosen),'No selected n=2 paths for problem %d.',problem);

    st = S.starting_points([S.starting_points.problem] == problem & ...
                           [S.starting_points.n] == 2);
    assert(isscalar(st),'Expected one starting-point record per problem.');
    all_pts = [st.x0(:),st.xr(:)];
    for a = chosen(:)'
        path = R(a).xseq;
        assert(size(path,1)==2 && size(path,2)==R(a).iterations+1, ...
               'Missing or invalid iterate history for run %d.',a);
        all_pts = [all_pts, path(:,all(isfinite(path),1))]; %#ok<AGROW>
    end
    lo = min(all_pts,[],2);
    hi = max(all_pts,[],2);
    span = hi-lo;
    pad = 0.10*max(span,0.25);
    lo = lo-pad;
    hi = hi+pad;

    % Evaluate objective on a grid (not an optimization run).
    v1 = linspace(lo(1),hi(1),180);
    v2 = linspace(lo(2),hi(2),180);
    [X1,X2] = meshgrid(v1,v2);
    Z = NaN(size(X1));
    for q = 1:numel(X1)
        val = f([X1(q);X2(q)]);
        if isreal(val) && isfinite(val), Z(q)=val; end
    end
    % Concentrate some contour levels near the lowest objective values.
    finite_z = sort(Z(isfinite(Z)));
    assert(~isempty(finite_z),'Cannot evaluate finite contour values.');
    fractions = linspace(0,1,24).^2;
    levels = unique(finite_z(1+round(fractions*(numel(finite_z)-1))));

    fig = figure('Visible','off','Color','w','Name',sprintf('Problem %d top view',problem), ...
                 'Position',[80 80 1450 850]);
    tl = tiledlayout(fig,2,3,'TileSpacing','compact','Padding','compact');
    title(tl,sprintf('Problem %d: optimization paths (n = 2)',problem));

    for ss = 1:2
        for mode = 1:3
            ax = nexttile(tl);
            if isprop(ax,'Toolbar') && ~isempty(ax.Toolbar)
                ax.Toolbar.Visible = 'off';
            end
            hold(ax,'on');
            if numel(levels)>1
                contour(ax,X1,X2,Z,levels,'LineColor',[0.78 0.78 0.78], ...
                        'HandleVisibility','off');
            end
            for mm = 1:2
                id = chosen(strcmp({R(chosen).start_type},start_types{ss}) & ...
                    [R(chosen).mode] == mode & ...
                    strcmp({R(chosen).method},allowed{mm}));
                assert(isscalar(id),'Expected one selected path for each configuration.');
                run = R(id);
                path = run.xseq;
                label = allowed{mm};
                if run.flag ~= 3
                    label = sprintf('%s (flag %d)',label,run.flag);
                end
                % Show the chosen FD step sizes in the legend where applicable.
                if isfinite(run.h_gradient)
                    label = sprintf('%s, h_g=%g',label,run.h_gradient);
                end
                if isfinite(run.h_hessian)
                    label = sprintf('%s, h_H=%g',label,run.h_hessian);
                end
                plot(ax,path(1,:),path(2,:),'Color',colors(mm,:), ...
                     'LineStyle',styles{mm},'LineWidth',1.6,'DisplayName',label);
                if all(isfinite(path(:,end)))
                    plot(ax,path(1,end),path(2,end),'x','Color',colors(mm,:), ...
                         'LineWidth',1.7,'MarkerSize',9,'HandleVisibility','off');
                end
            end
            if ss == 1, start = st.x0; else, start = st.xr; end
            plot(ax,start(1),start(2),'ko','MarkerFaceColor','w', ...
                 'LineWidth',1.4,'MarkerSize',7,'DisplayName','Start');
            xlabel(ax,'x_1'); ylabel(ax,'x_2');
            title(ax,{start_types{ss},mode_names{mode}},'FontSize',10);
            xlim(ax,[lo(1),hi(1)]); ylim(ax,[lo(2),hi(2)]);
            axis(ax,'equal');
            xlim(ax,[lo(1),hi(1)]); ylim(ax,[lo(2),hi(2)]);
            box(ax,'on');
            legend(ax,'Location','best','Interpreter','none','FontSize',8);
        end
    end
    % Circle = starting point, crosses = final iterates (not necessarily minima).
    base = fullfile(output_dir,sprintf('problem%d_top_view',problem));
    drawnow;
    % Save the editable figure before attempting either export.
    fig_file = [base '.fig'];
    set(fig,'PaperUnits','inches');
    set(fig,'PaperSize',[14.5 8.5], ...
            'PaperPosition',[0 0 14.5 8.5], ...
            'PaperPositionMode','manual');
    savefig(fig,fig_file);
    fprintf('Saved %s\n',fig_file);

    % Use print rather than exportgraphics to avoid the exporter cleanup bug.
    % If MATLAB invalidates a figure, reopen the saved copy for the next format.
    formats = {'png','pdf'};
    devices = {'-dpng','-dpdf'};
    for ee = 1:numel(formats)
        outfile = [base '.' formats{ee}];
        try
            if ~isgraphics(fig,'figure')
                fig = openfig(fig_file,'invisible');
            end
            print(fig,outfile,devices{ee},'-r300');
            fprintf('Saved %s\n',outfile);
        catch ME
            warning('Could not save %s: %s',outfile,ME.message);
            % The FIG file is already safe. Use a fresh figure for the next export.
            if isgraphics(fig,'figure'), close(fig); end
        end
    end
    if isgraphics(fig,'figure'), close(fig); end
end
