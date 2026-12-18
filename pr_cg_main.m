%% Problem 14 - Polak-Ribiere CG, prescribed starting point
% Put this script beside the nine-input pr_cg.m, pr14_functions.m and
% experimental_order.m. Run the whole script to start a fresh search.
% Each parameter tuple gives 3 dimensions x (1 exact + 3 FD) = 12 runs.

%% Search settings
n_values = [2];
h_values = [1e-8];

% Replace any scalar with a vector. For example, rho_values = [0.5 0.7]
% and btmax_values = [30 50] give 48 runs with the other defaults.
rho_values       = [ 0.7];
btmax_values     = 70;
c1_values        = [1e-4];
alpha0_values    = [2];
kmax_values      = 2500;
tolerance_values = [1e-8];

% Optional: save x_final, xseq (n=2), step norms and orders by run ID.
% Leave off for large grids to keep disk usage low.
options.save_histories = false;

%% Build the Cartesian product of the six parameter sets
assert(exist('pr_cg','file') == 2 && nargin('pr_cg') == 9 && ...
    nargout('pr_cg') >= 6, ...
    'Use the updated nine-input pr_cg.m. Check which pr_cg -all.');
assert(exist('experimental_order','file') == 2, ...
    'Add experimental_order.m from NumOpt_PW to the MATLAB path.');
[f, g_exact, ~, g_fd] = pr14_functions();

sets = {rho_values, btmax_values, c1_values, alpha0_values, ...
        kmax_values, tolerance_values};
names = {'rho','btmax','c1','alpha0','kmax','tolerance'};
for j = 1:numel(sets)
    validateattributes(sets{j}, {'numeric'}, ...
        {'vector','nonempty','real','finite','positive'}, mfilename, names{j});
    sets{j} = unique(double(sets{j}(:)), 'stable');
end
assert(all(sets{1} < 1) && all(sets{3} < 1), ...
    'rho and c1 must be strictly between 0 and 1.');
assert(all(sets{2} == fix(sets{2})) && all(sets{5} == fix(sets{5})), ...
    'btmax and kmax must be positive integers.');

axes_grid = cell(size(sets));
[axes_grid{:}] = ndgrid(sets{:});
columns = cellfun(@(a) a(:), axes_grid, 'UniformOutput', false);
params = array2table([columns{:}], 'VariableNames', names);
steps = [NaN, h_values(:)'];  % NaN denotes the exact gradient.
total = height(params) * numel(n_values) * numel(steps);

% A separate directory protects previous runs and the assignment tables.
out_dir = fullfile(fileparts(mfilename('fullpath')), ...
    ['pr_cg_p14_' char(datetime('now','Format','yyyyMMdd_HHmmss_SSS'))]);
mkdir(out_dir);
csv_file = fullfile(out_dir, 'all_results.csv');
fprintf('Problem 14 | PR-CG | %d tuples | %d runs\n%s\n', ...
    height(params), total, out_dir);

%% Run every case and write each completed row immediately
rows = cell(total,1);
run_id = 0;
for n = n_values(:)'
    t = (1:n)' / (n+1);
    x0 = t .* (1-t);
    for hg = steps
        if isnan(hg)
            g = g_exact;
            derivative = "Exact";
        else
            g = @(x) g_fd(x,hg);
            derivative = "FD";
        end
        % Warm up the gradient (including any parallel pool) outside timing.
        g(x0);

        for j = 1:height(params)
            run_id = run_id + 1;
            par = params(j,:);
            fprintf('[%d/%d] n=%d %s h=%g tuple=%d | ', ...
                run_id, total, n, derivative, hg, j);

            timer = tic;
            [x_final,~,k,xseq,flag,sseq] = pr_cg(x0, f, g, ...
                par.alpha0, par.tolerance, par.kmax, par.c1, par.rho, par.btmax);
            elapsed = toc(timer);

            objective = f(x_final);
            gradient_norm = norm(g(x_final));
            exact_gradient_norm = norm(g_exact(x_final));
            % An FD stop alone does not establish exact-gradient accuracy.
            success = flag == 3 && isfinite(exact_gradient_norm) && ...
                      exact_gradient_norm <= par.tolerance;
            [rate, pseq] = experimental_order(sseq, success);

            metadata = table(run_id, 14, "PR-CG", "Prescribed", n, derivative, hg, ...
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
            rows{run_id} = row;
            if run_id == 1
                writetable(row, csv_file);
            else
                writetable(row, csv_file, 'WriteMode','append', ...
                    'WriteVariableNames',false);
            end
            if options.save_histories
                save(fullfile(out_dir, sprintf('run_%06d.mat',run_id)), ...
                    'row','x_final','xseq','sseq','pseq');
            end
            fprintf('k=%d f=%.5e exact ||g||=%.3e flag=%d success=%d %.3fs\n', ...
                k, objective, exact_gradient_norm, flag, success, elapsed);
        end
    end
end

%% Select one result per dimension, gradient choice and tolerance
% Prefer verified convergence, then fewer iterations, then smaller exact
% gradient norm. If none passed, report the smallest exact norm with
% success=false. Keep tolerances separate so a looser target cannot win.
results = vertcat(rows{:});
best = results([],:);
for n = n_values(:)'
    for hg = steps
        for tol = sets{6}'
            same_h = results.h_gradient == hg | ...
                     (isnan(hg) & isnan(results.h_gradient));
            group = results(results.n == n & same_h & results.tolerance == tol,:);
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
writetable(best, fullfile(out_dir, 'best_results.csv'));
save(fullfile(out_dir, 'results.mat'), 'results','best','params','n_values','h_values');
fprintf('\nVerified convergence in %d of %d runs. Results in %s\n', ...
    nnz(results.success), total, out_dir);
disp(best);
