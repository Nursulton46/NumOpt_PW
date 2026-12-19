%% Assignment 1.1 | fixed experiments for Problems 14 and 16
% Place beside the solvers in Nursulton46/NumOpt_PW (checked at 76da3596).
% Run this file, then run plot_final_top_view. No grid search or patching.
% Each new run gets a separate folder. To resume, set resume_folder to
% the printed path, leaving all numerical settings and dependencies unchanged.
% Full run: 60 timed solves for the assignment + 12 optional note variants.
% Tables 1-4 have 12, 12, 24 and 36 rows. The reused_exact column marks
% CG entries copied from the same timed solve because CG ignores H.
% as_written.csv reproduces the notes for both starts. Use table1_exact,
% table2_parameters, table3_fd and table4_random for the report.
n_values = [2 1000 100000];          % use [2] for a quick graphics check
min_student_id = 359220;             % smallest ID in the team
p_param = 2;                         % penultimate digit of the largest ID
include_note_variants = false;        % also time the differing FD settings
resume_folder = '';                  % e.g. 'C:\...\final_runs\run_...'

%% Fixed solver parameters from results_conclusion.txt
% First P14 block interpreted as n=2 (the notes label two blocks n=1000).
% Each row fixes the exact solver settings for all report cases.
% Last three columns: h_H with exact g, h_g with FD g, h_H with FD g.
% NaN means inapplicable. CG uses a gradient only.
%     P    n     method   rho  btmax  c1    kmax    tol   alpha0   H|exactG  g|FD  H|FD
cfg = [
    spec(14,     2,'PR-CG',0.7,  70, 1e-4,  2500,  1e-8,   2,       NaN,  1e-8, NaN)
    spec(14,     2,'TNM',  0.7, 100, 1e-5,  2500,  1e-8,   1,      1e-4,  1e-4, 1e-4)
    spec(14,  1000,'PR-CG',0.7,  70, 1e-4,  2500,  1e-6,   2,       NaN,  1e-4, NaN)
    spec(14,  1000,'TNM',  0.7, 200, 1e-4,  2000,  1e-8,   1,    1e-8,  1e-4, 1e-8)
    spec(14,100000,'PR-CG',0.7,  50, 1e-4,  3500,  1e-10,  2,       NaN,  1e-4, NaN)
    spec(14,100000,'TNM',  0.7, 100, 1e-4,  2000,  1e-10,  1,      1e-8,  1e-8, 1e-12)
    spec(16,     2,'FR-CG',0.7, 100, 1e-4,  2500,  1e-8,   1,       NaN,  1e-4, NaN)
    spec(16,     2,'TNM',  0.7,  50, 1e-4,  2500,  1e-8,   1,      1e-4,  1e-4, 1e-4)
    spec(16,  1000,'FR-CG',0.7, 100, 1e-3,  2500,  1e-8,   0.01,    NaN,  1e-4, NaN)
    spec(16,  1000,'TNM',  0.7,  50, 1e-4,  2500,  1e-8,   1,      1e-4,  1e-4, 1e-4)
    spec(16,100000,'FR-CG',0.7,  70, 1e-4,  3500,  1e-8,   2,       NaN,  1e-4, NaN)
    spec(16,100000,'TNM',  0.6,  60, 1e-4,  3000,  1e-8,   1,      1e-4,  1e-8, 1e-4)
];
settings = struct('n_values',n_values,'p_param',p_param, ...
    'min_student_id',min_student_id,'include_note_variants',include_note_variants);
final_run_dir = run_suite(fileparts(mfilename('fullpath')),cfg,settings,resume_folder);

%% Local functions
function c = spec(problem,n,method,rho,btmax,c1,kmax,tol,alpha0,h2,hg,h3)
    c = struct('problem',problem,'n',n,'method',method,'rho',rho, ...
        'btmax',btmax,'c1',c1,'max_iterations',kmax,'tolerance',tol, ...
        'alpha0',alpha0,'cgmaxit',NaN,'h2',h2,'hg',hg,'h3',h3);
    if strcmp(method,'TNM'), c.cgmaxit = min(n,1000); end
end

function q = note_settings(q)
    % These four groups differ from the exact-run parameters in the notes.
    % They are additional measurements, never substituted into Tables 1-4.
    if q.mode == 1, return; end
    if q.problem == 14 && q.n == 100000 && strcmp(q.method,'TNM')
        q.rho = 0.3;
    elseif q.problem == 16 && q.n == 1000 && strcmp(q.method,'FR-CG')
        q.alpha0 = 1;
    elseif q.problem == 16 && q.n == 100000 && strcmp(q.method,'FR-CG')
        q.c1 = 1e-4;
    elseif q.problem == 16 && q.n == 100000 && strcmp(q.method,'TNM')
        q.rho = 0.7;
    end
end

function plan = make_plan(cfg,settings)
    plan = struct([]);
    for start = {'Prescribed','Random'}
        for i = 1:numel(cfg)
            c = cfg(i);
            if ~ismember(c.n,settings.n_values), continue; end
            for mode = 1:3
                if mode == 2 && ~strcmp(c.method,'TNM'), continue; end
                q = rmfield(c,{'h2','hg','h3'});
                q.start_type = start{1};
                q.mode = mode;
                q.h_gradient = NaN;
                q.h_hessian = NaN;
                if mode == 2
                    q.h_hessian = c.h2;
                elseif mode == 3
                    q.h_gradient = c.hg;
                    q.h_hessian = c.h3;
                end
                other = note_settings(q);
                same = isequaln(other,q);
                q.for_report = true;
                q.as_written = same;
                if isempty(plan), plan = q; else, plan(end+1) = q; end
                if settings.include_note_variants && ~q.as_written
                    other.for_report = false;
                    other.as_written = true;
                    plan(end+1) = other;
                end
            end
        end
    end
    % Finish the report before spending time on additional trials.
    report = [plan.for_report];
    first = [plan.mode] == 1 & strcmp({plan.start_type},'Prescribed');
    plan = [plan(first), plan(report & ~first), plan(~report)];
    for k = 1:numel(plan), plan(k).run_id = k; end
    assert(nnz(report)==20*numel(settings.n_values),'Incomplete report plan.');
end

function out = run_suite(root,cfg,settings,resume)
    dims = settings.n_values;
    assert(isrow(dims) && ~isempty(dims) && all(ismember(dims,[2 1000 100000])) ...
        && numel(unique(dims))==numel(dims),'Choose unique dimensions from [2 1000 100000].');
    validateattributes(settings.min_student_id,{'numeric'}, ...
        {'scalar','real','finite','integer','nonnegative','<=',2^32-1});
    validateattributes(settings.p_param,{'numeric'},{'scalar','integer','>=',0,'<=',9});
    deps = {'pr_cg','fr_cg','tnm','pr14_functions','pr16_functions', ...
            'generate_xr','experimental_order'};
    inputs = [9 9 11 0 1 2 2];
    outputs = [6 6 6 5 5 2 2];
    source = cell(size(deps));
    for j = 1:numel(deps)
        name = deps{j};
        assert(exist(name,'file')==2 && nargin(name)==inputs(j) && ...
            nargout(name)>=outputs(j),'Check the repository version: which %s -all',name);
        source{j} = fileread(which(name));
    end
    plan = make_plan(cfg,settings);
    if isempty(resume)
        stamp = char(datetime('now','Format','yyyyMMdd_HHmmss_SSS'));
        out = fullfile(root,'final_runs',['run_' stamp]);
        assert(~isfolder(out),'Run folder already exists.');
        [ok,msg] = mkdir(fullfile(out,'runs'));
        assert(ok,'%s',msg);
        save(fullfile(out,'plan.mat'),'plan','settings','source','deps');
    else
        out = char(resume);
        prev = load(fullfile(out,'plan.mat'),'settings','plan','source');
        assert(isequaln(prev.settings,settings) && isequaln(prev.plan,plan) && ...
            isequal(prev.source,source),'Settings or repository functions changed. Start a new folder.');
    end
    fprintf('Output folder: %s\n',out);
    writetable(struct2table(plan(:)),fullfile(out,'run_plan.csv'));
    nExact = nnz([plan.mode]==1 & strcmp({plan.start_type},'Prescribed'));
    nReport = nnz([plan.for_report]);
    fprintf('%d solver calls for the report, %d additional calls from the notes.\n', ...
        nReport,numel(plan)-nReport);
    old_rng = rng;
    cleanup = onCleanup(@() rng(old_rng)); %#ok<NASGU>
    rng(settings.min_student_id,'twister');
    completed = cell(1,numel(plan));
    for j = 1:numel(plan)
        q = plan(j);
        if j == nExact+1
            % One seed and one shared random start per (problem,n).
            starting_points = generate_starts([completed{1:nExact}],settings);
            save(fullfile(out,'starting_points.mat'),'starting_points','settings');
        end
        if strcmp(q.start_type,'Prescribed')
            x0 = prescribed(q.problem,q.n);
        else
            s = starting_points([starting_points.problem]==q.problem & ...
                                [starting_points.n]==q.n);
            x0 = s.xr;
        end
        file = fullfile(out,'runs',sprintf('run_%03d.mat',j));
        fprintf('[%d/%d] P%d n=%d %s %s mode=%d hg=%g hH=%g | ', ...
            j,numel(plan),q.problem,q.n,q.method,q.start_type,q.mode,q.h_gradient,q.h_hessian);
        if isfile(file)
            cached = load(file,'trial','initial_point');
            assert(isequaln(cached.initial_point,x0),'Start changed for run %d.',j);
            trial = cached.trial;
            fprintf('cached | ');
        else
            trial = solve_case(q,x0,settings.p_param);
            initial_point = x0;
            tmp = fullfile(out,'runs','pending.mat');
            save(tmp,'trial','initial_point');
            movefile(tmp,file);
        end
        completed{j} = trial;
        fprintf('k=%d, exact ||g||=%.3e, flag=%d, %s, %.4g s\n', ...
            trial.iterations,trial.exact_gradient_norm,trial.flag,trial.result,trial.time);
        % Rewrite the small log to avoid duplicate rows after a resume.
        measured = [completed{1:j}];
        run_log = scalar_table(measured);
        writetable(run_log,fullfile(out,'all_results.csv'));
        if j == nReport
            write_report(out,measured,starting_points,settings);
            fprintf('Report tables and histories are saved.\n');
        end
    end
    if settings.include_note_variants
        by_case = {'start_type','problem','n','method','mode'};
        from_notes = sortrows(run_log(run_log.as_written,:),by_case);
        assert(height(from_notes)==20*numel(dims),'Incomplete notes coverage.');
        writetable(from_notes,fullfile(out,'as_written.csv'));
        writetable(run_log(~run_log.for_report,:),fullfile(out,'extra_trials.csv'));
    end
    fprintf('Finished. Output folder: %s\n',out);
end

function x0 = prescribed(problem,n)
    if problem==14
        t = (1:n)'/(n+1);
        x0 = t.*(1-t);
    else
        x0 = ones(n,1);
    end
end

function [f,g,H,gFD,HFD] = functions_for(problem,p)
    if problem==14
        [f,g,H,gFD,HFD] = pr14_functions();
    else
        [f,g,H,gFD,HFD] = pr16_functions(p);
    end
end

function points = generate_starts(exact,settings)
    % Reproduce the previous problem-major order, independent of pool startup.
    rng(settings.min_student_id,'twister');
    points = struct([]);
    for problem = [14 16]
        [~,~,H] = functions_for(problem,settings.p_param);
        for n = sort(settings.n_values)
            x0 = prescribed(problem,n);
            group = exact([exact.problem]==problem & [exact.n]==n);
            assert(numel(group)==2,'Expected two exact runs.');
            best = Inf;
            xhat = [];
            reference = 'Unit-vector fallback';
            for j = 1:numel(group)
                a = group(j);
                if ~a.success || a.exact_gradient_norm>=best, continue; end
                % Screen for negative curvature using the sparse exact Hessian.
                B = sparse(H(a.x_final));
                if any(~isfinite(nonzeros(B))), continue; end
                shift = 100*eps*max(1,norm(B,inf));
                [~,fail] = chol((B+B')/2 + shift*speye(n));
                if fail==0
                    best = a.exact_gradient_norm;
                    xhat = a.x_final;
                    reference = a.method;
                end
            end
            [xr,xhat] = generate_xr(x0,xhat);
            assert(isequal(size(xr),[n 1]) && all(isfinite(xr)),'Invalid random start.');
            s = struct('problem',problem,'n',n,'x0',x0,'x_hat',xhat, ...
                'xr',xr,'reference_method',reference);
            if isempty(points), points = s; else, points(end+1) = s; end
            fprintf('P%d n=%d: reference = %s, ||x0-xhat|| = %.6g\n', ...
                problem,n,reference,norm(x0-xhat));
        end
    end
end

function r = solve_case(q,x0,p)
    [f,gExact,HExact,gFD,HFD] = functions_for(q.problem,p);
    g = gExact;
    H = HExact;
    if q.mode==3, g = @(x) gFD(x,q.h_gradient); end
    if isfinite(q.h_hessian), H = @(x) HFD(x,q.h_hessian); end
    isTNM = strcmp(q.method,'TNM');
    % Initial diagnostics and derivative warm-up are outside the timer.
    r = q;
    r.initial_objective = f(x0);
    r.initial_exact_gradient_norm = norm(gExact(x0));
    g(x0);
    if isTNM, H(x0); end
    timer = tic;
    switch q.method
        case 'PR-CG'
            [x,~,k,path,flag,steps] = pr_cg(x0,f,g,q.alpha0,q.tolerance, ...
                q.max_iterations,q.c1,q.rho,q.btmax);
        case 'FR-CG'
            [x,~,k,path,flag,steps] = fr_cg(x0,f,g,q.alpha0,q.tolerance, ...
                q.max_iterations,q.c1,q.rho,q.btmax);
        case 'TNM'
            [x,~,k,path,flag,steps] = tnm(x0,f,g,H,q.alpha0,q.tolerance, ...
                q.max_iterations,q.cgmaxit,q.c1,q.rho,q.btmax);
        otherwise
            error('Unknown solver %s.',q.method);
    end
    r.time = toc(timer);
    assert(numel(steps)==k,'Inconsistent step history for run %d.',q.run_id);
    if q.n==2
        assert(isequal(size(path),[2 k+1]) && isequaln(path(:,1),x0) && ...
            isequaln(path(:,end),x),'Invalid 2D path for run %d.',q.run_id);
    end
    r.iterations = k;
    r.objective = f(x);
    r.gradient_norm = norm(g(x));
    r.exact_gradient_norm = norm(gExact(x));
    r.flag = flag;
    r.success = flag==3 && isfinite(r.objective) && all(isfinite(x)) && ...
        isfinite(r.exact_gradient_norm) && r.exact_gradient_norm<=q.tolerance;
    reasons = {'Iteration limit','Stagnation','Gradient check failed', ...
               'Line search or nonfinite data'};
    if r.success
        r.result = 'Converged';
    else
        r.result = reasons{flag};
    end
    [rate,orders] = experimental_order(steps,r.success);
    r.rate_of_convergence = rate;
    r.gradient_type = 'True';
    if q.mode==3, r.gradient_type = 'FD'; end
    r.hessian_type = '-';
    if isTNM
        if q.mode==1, r.hessian_type = 'True'; else, r.hessian_type = 'FD'; end
    end
    r.derivative = [r.gradient_type '/' r.hessian_type];
    r.reused_exact = false;
    r.x_final = x;
    r.xseq = path;
    r.sseq = steps;
    r.pseq = orders;
end

function T = scalar_table(R)
    T = struct2table(rmfield(R(:),{'x_final','xseq','sseq','pseq'}));
    % Keep canonical names used by the CSV-to-LaTeX scripts.
    first = {'problem','method','n','start_type','mode','gradient_type', ...
        'h_gradient','hessian_type','h_hessian','gradient_norm','iterations', ...
        'max_iterations','result','rate_of_convergence','time', ...
        'exact_gradient_norm','objective','flag','success','run_id'};
    T = T(:,[first,setdiff(T.Properties.VariableNames,first,'stable')]);
end

function write_report(out,raw,starting_points,settings)
    % Expand each 5-solve group to the 6 rows of the assignment template.
    % The CG method never uses H. Mode 2 explicitly points to mode 1's
    % solver run and time. No second timing or Hessian step is invented.
    results = struct([]);
    for start = {'Prescribed','Random'}
        for problem = [14 16]
            if problem==14, cg='PR-CG'; else, cg='FR-CG'; end
            for n = sort(settings.n_values)
                for mode = 1:3
                    for method = {cg,'TNM'}
                        reuse = mode==2 && strcmp(method{1},cg);
                        actual = mode;
                        if reuse, actual = 1; end
                        use = strcmp({raw.start_type},start{1}) & [raw.problem]==problem ...
                            & [raw.n]==n & [raw.mode]==actual & strcmp({raw.method},method{1});
                        assert(nnz(use)==1,'Missing or duplicated report configuration.');
                        row = raw(use);
                        row.mode = mode;
                        row.reused_exact = reuse;
                        if isempty(results), results = row; else, results(end+1) = row; end
                    end
                end
            end
        end
    end
    summary = scalar_table(results);
    selected_indices = find(strcmp({results.start_type},'Prescribed'));
    prescribed_selected = summary(selected_indices,:);
    t1 = prescribed_selected(prescribed_selected.mode==1,:);
    t2 = t1(:,{'problem','method','n','alpha0','rho','c1','btmax', ...
        'max_iterations','tolerance','cgmaxit'});
    t2.preconditioner = repmat({'None'},height(t2),1);
    for j = 1:height(t2)
        if strcmp(t2.method(j),'TNM')
            t2.preconditioner{j} = 'Automatic above condition estimate 200 (ichol or Jacobi)';
        end
    end
    t3 = prescribed_selected(prescribed_selected.mode~=1,:);
    t4 = summary(strcmp({results.start_type},'Random'),:);
    count = 4*numel(settings.n_values);
    assert(isequal([height(t1) height(t2) height(t3) height(t4)],count*[1 1 2 3]));
    fields = {'problem','method','n','mode','h_gradient','h_hessian', ...
        'alpha0','rho','c1','btmax','max_iterations','tolerance','cgmaxit'};
    assert(isequaln(prescribed_selected(:,fields),t4(:,fields)), ...
        'Parameters or ordering differ between prescribed and random starts.');
    save(fullfile(out,'assignment_results.mat'),'results','summary','starting_points', ...
        'settings','selected_indices','prescribed_selected','-v7.3');
    writetable(t1,fullfile(out,'table1_exact.csv'));
    writetable(t2,fullfile(out,'table2_parameters.csv'));
    writetable(t3,fullfile(out,'table3_fd.csv'));
    writetable(t4,fullfile(out,'table4_random.csv'));
    if ismember(2,settings.n_values)
        paths = results([results.n]==2);
        assert(numel(paths)==24,'Expected 24 paths including reused CG paths.');
        save(fullfile(out,'top_view_data.mat'),'paths','settings');
    end
    fprintf('Verified convergence in %d of %d distinct report solves.\n', ...
        nnz([raw.success]),numel(raw));
end
