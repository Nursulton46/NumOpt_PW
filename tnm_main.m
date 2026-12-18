%% TNM grid search on Problems 14 and 16, prescribed starting points
% Run with the updated eleven-input tnm.m and experimental_order.m.
% For all problem sizes use problems = [14 16] and n_values = [2 1e3 1e5].



%% Problems and derivative choices
problems = [16];
n_values = [1e+5];
p_param = 2;

% Set any switch to false to skip that case.
run_exact      = true;   % 1. Exact gradient and exact Hessian
run_fd_hessian = true;   % 2. Exact gradient and FD Hessian
run_all_fd     = true;   % 3. FD gradient and FD Hessian

% Each setting accepts a scalar or a vector, e.g. [1e-4 1e-8 1e-12].
% Each step gives one run in its own case. The two lists are independent.
h_fd_hessian = [1e-4];
h_all_fd_gradient = [1e-4, 1e-12];
h_all_fd_hessian  = [1e-4];

%% Edit any of these six sets to search their full Cartesian product
rho_values = [0.7];
btmax_values = 200;
c1_values = [1e-5 ];
alpha0_values = [ 1];
kmax_values = 3000;
tolerance_values = 1e-8;

% With vectors, true tests every combination. False pairs entries by index
% and repeats a scalar if only one of the two settings is a vector.
all_fd_combinations = true;
save_details = false;

%% Build [gradient step, Hessian step] rows. NaN means exact.
assert(run_exact || run_fd_hessian || run_all_fd, ...
    'Enable at least one derivative case.');
cases = NaN(nnz(run_exact),2);  % One exact row when enabled, zero otherwise.
if run_fd_hessian
    validateattributes(h_fd_hessian,{'numeric'}, ...
        {'vector','nonempty','real','finite','positive'},mfilename,'h_fd_hessian');
    steps_H = double(h_fd_hessian(:));
    cases = [cases; NaN(size(steps_H)) steps_H];
end
if run_all_fd
    step_rules = {'vector','nonempty','real','finite','positive'};
    validateattributes(h_all_fd_gradient,{'numeric'},step_rules,mfilename,'h_all_fd_gradient');
    validateattributes(h_all_fd_hessian,{'numeric'},step_rules,mfilename,'h_all_fd_hessian');
    grad_steps = double(h_all_fd_gradient(:));
    hess_steps = double(h_all_fd_hessian(:));
    make_grid = all_fd_combinations || isscalar(grad_steps) || isscalar(hess_steps);
    assert(make_grid || numel(grad_steps) == numel(hess_steps), ...
        'For paired FD steps, use equal-length vectors or one scalar.');
    if make_grid
        [grad_steps,hess_steps] = ndgrid(grad_steps,hess_steps);
    end
    cases = [cases; grad_steps(:) hess_steps(:)];
end
h_values = unique(cases(~isnan(cases)),'stable').';

%% Check inputs before starting a long search
assert(exist('tnm','file') == 2 && nargin('tnm') == 11 && nargout('tnm') >= 6, ...
    'Use the updated tnm.m ending in (..., cgmaxit, c1, rho, btmax).');
assert(exist('experimental_order','file') == 2,'Add experimental_order.m to the path.');
sets = {rho_values,btmax_values,c1_values,alpha0_values,kmax_values,tolerance_values};
names = {'rho','btmax','c1','alpha0','kmax','tolerance'};
for j = 1:numel(sets)
    validateattributes(sets{j},{'numeric'},{'vector','nonempty','real','finite','positive'}, ...
        mfilename,names{j});
    assert(numel(unique(sets{j})) == numel(sets{j}), ...
        'Remove duplicate values from %s.',names{j});
end
assert(all(rho_values < 1) && all(c1_values < 1),'Use 0 < rho,c1 < 1.');
validateattributes(btmax_values,{'numeric'},{'integer'});
validateattributes(kmax_values,{'numeric'},{'integer'});
validateattributes(n_values,{'numeric'},{'vector','nonempty','integer','>=',2});
assert(numel(unique(n_values)) == numel(n_values),'Remove duplicate dimensions.');
assert(~isempty(problems) && isvector(problems) && all(ismember(problems,[14 16])) && ...
    numel(unique(problems)) == numel(problems),'Choose 14, 16 or [14 16].');
case_keys = cases;
case_keys(isnan(case_keys)) = 0;
assert(size(unique(case_keys,'rows'),1) == size(cases,1),'Duplicate derivative cases.');

for problem = problems(:).'
    helper = sprintf('pr%d_functions',problem);
    assert(exist(helper,'file') == 2,'Add %s.m to the MATLAB path.',helper);
end

axes_grid = cell(size(sets));
[axes_grid{:}] = ndgrid(sets{:});
columns = cellfun(@(a) a(:), axes_grid, 'UniformOutput', false);
params = array2table([columns{:}], 'VariableNames', names);
total = height(params)*numel(problems)*numel(n_values)*size(cases,1);

label = sprintf('Problem %d',problems(1));
folder = sprintf('tnm_p%d_',problems(1));
if numel(problems) > 1
    label = 'Problems 14 and 16';
    folder = 'tnm_p14_p16_';
end
out_dir = fullfile(fileparts(mfilename('fullpath')), ...
    [folder char(datetime('now','Format','yyyyMMdd_HHmmss_SSS'))]);
mkdir(out_dir);
csv_file = fullfile(out_dir,'all_results.csv');
save(fullfile(out_dir,'settings.mat'),'problems','n_values','p_param','cases', ...
    'params','h_values','save_details','run_exact','run_fd_hessian','run_all_fd', ...
    'h_fd_hessian','h_all_fd_gradient','h_all_fd_hessian','all_fd_combinations');
fprintf('%s | TNM | %d tuples | %d runs\n%s\n', label, height(params), total, out_dir);

%% Restart from the prescribed point for every trial
rows = cell(total,1);
run_id = 0;
for problem = problems(:).'
    if problem == 14
        [f,g_exact,H_exact,g_fd,H_fd] = pr14_functions();
    else
        [f,g_exact,H_exact,g_fd,H_fd] = pr16_functions(p_param);
    end
    for n = n_values(:).'
        if problem == 14
            t = (1:n)'/(n+1);
            x0 = t.*(1-t);
        else
            x0 = ones(n,1);
        end
        cgmaxit = min(n,1000);
        for case_id = 1:size(cases,1)
            hg = cases(case_id,1);
            hH = cases(case_id,2);
            if isnan(hH)
                g = g_exact;
                H = H_exact;
                derivative = "Exact";
                step_text = 'h=NaN';
            elseif isnan(hg)
                g = g_exact;
                H = @(x) H_fd(x,hH);
                derivative = "Exact/FD";
                step_text = sprintf('hH=%g',hH);
            else
                g = @(x) g_fd(x,hg);
                H = @(x) H_fd(x,hH);
                derivative = "FD/FD";
                step_text = sprintf('hg=%g hH=%g',hg,hH);
            end
            % Warm up derivatives outside the solver timer.
            g(x0);
            H(x0);

            for j = 1:height(params)
                run_id = run_id + 1;
                par = params(j,:);
                fprintf('[%d/%d] ',run_id,total);
                if numel(problems) > 1, fprintf('P%d ',problem); end
                fprintf('n=%d %s %s tuple=%d | ',n,derivative,step_text,j);

                timer = tic;
                [x_final,~,k,xseq,flag,sseq] = tnm(x0,f,g,H,par.alpha0, ...
                    par.tolerance,par.kmax,cgmaxit,par.c1,par.rho,par.btmax);
                elapsed = toc(timer);
                assert(numel(sseq)==k,'Expected one step norm per outer iteration.');

                objective = f(x_final);
                gradient_norm = norm(g(x_final));
                exact_gradient_norm = norm(g_exact(x_final));
                % An FD stop alone does not establish exact-gradient accuracy.
                success = flag == 3 && isfinite(exact_gradient_norm) && ...
                          exact_gradient_norm <= par.tolerance;
                [rate, pseq] = experimental_order(sseq, success);

                metadata = table(run_id, problem, "TNM", "Prescribed", n, derivative, hg, ...
                    'VariableNames', {'run_id','problem','method','start_type', ...
                                      'n','derivative','h_gradient'});
                row = [metadata, par];
                row.iterations = k;
                row.objective = objective;
                row.gradient_norm = gradient_norm;
                row.exact_gradient_norm = exact_gradient_norm;
                row.time = elapsed;  % solver time in seconds
                row.flag = flag;     % 1 limit, 2 stagnation, 3 stop, 4 failure
                row.success = success;
                row.rate_of_convergence = rate;
                % Keep the PR-CG columns in order, followed by TNM-specific data.
                row.h_hessian = hH;
                row.cgmaxit = cgmaxit;
                rows{run_id} = row;
                if run_id == 1
                    writetable(row, csv_file);
                else
                    writetable(row, csv_file, 'WriteMode','append', ...
                        'WriteVariableNames',false);
                end
                if save_details
                    save(fullfile(out_dir, sprintf('run_%06d.mat',run_id)), ...
                        'row','x_final','xseq','sseq','pseq');
                end
                fprintf('k=%d f=%.5e exact ||g||=%.3e flag=%d success=%d %.3fs\n', ...
                    k, objective, exact_gradient_norm, flag, success, elapsed);
            end
        end
    end
end

%% Select the best trial using the PR-CG ranking within each TNM case
% Keep tolerances, problems and distinct Hessian steps separate.
results = vertcat(rows{:});
best = results([],:);
for problem = problems(:).'
    for n = n_values(:).'
        for case_id = 1:size(cases,1)
            hg = cases(case_id,1);
            hH = cases(case_id,2);
            same_g = results.h_gradient == hg | (isnan(hg) & isnan(results.h_gradient));
            same_H = results.h_hessian == hH | (isnan(hH) & isnan(results.h_hessian));
            match = results.problem == problem & results.n == n & same_g & same_H;
            for tol = tolerance_values(:).'
                group = results(match & results.tolerance == tol,:);
                if any(group.success)
                    group = sortrows(group(group.success,:), ...
                        {'iterations','exact_gradient_norm','run_id'});
                else
                    group = sortrows(group, {'exact_gradient_norm','run_id'}, ...
                        'MissingPlacement','last');
                end
                best = [best; group(1,:)]; %#ok<AGROW>
            end
        end
    end
end
writetable(best, fullfile(out_dir, 'best_results.csv'));
save(fullfile(out_dir, 'results.mat'), 'results','best','params','n_values', ...
    'h_values','problems','cases','p_param','h_fd_hessian', ...
    'h_all_fd_gradient','h_all_fd_hessian','all_fd_combinations', ...
    'run_exact','run_fd_hessian','run_all_fd');
fprintf('\nVerified convergence in %d of %d runs. Results in %s\n', ...
    nnz(results.success), total, out_dir);
disp(best);
