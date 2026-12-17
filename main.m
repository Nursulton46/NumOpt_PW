clc;
clear;
close all;

%% Parameters

n_values = [2, 1e+3, 1e+5];

alpha0 = 1;
tolerance = 1e-8;
kmax = 2500;

p_param = 2;                       % Verify your assigned p
min_student_id = 359220;
% Include 1e-5 as an additional exploratory test.
h_values = [1e-4, 1e-8, 1e-12];
assignment_h = h_values;

% false: P14 = PR-CG/TNM; P16 = FR-CG/TNM
% true:  test all three methods on both problems
test_all_methods = false;

% Set true to reuse a checkpoint created by this version of main2.
% Keep all experiment settings and solver code unchanged when reusing it.
reuse_prescribed = false;
checkpoint = 'prescribed_results_rates.mat';

%% Load problems

% Run add_step_history.m once before running this script.
assert(nargout('fr_cg') >= 6 && nargout('pr_cg') >= 6 && ...
       nargout('tnm') >= 6, ...
       'Run add_step_history.m to enable convergence tracking first.');

[f14, g14, H14, g14_fd, H14_fd] = pr14_functions();
[f16, g16, H16, g16_fd, H16_fd] = pr16_functions(p_param);

problems = [14, 16];
objectives = {f14, f16};
gradients = {g14, g16};
hessians = {H14, H16};
gradients_fd = {g14_fd, g16_fd};
hessians_fd = {H14_fd, H16_fd};

if test_all_methods
    method_names = {{'FR-CG','PR-CG','TNM'}, ...
                    {'FR-CG','PR-CG','TNM'}};
else
    method_names = {{'PR-CG','TNM'}, {'FR-CG','TNM'}};
end

settings = struct('n_values', n_values, 'p_param', p_param, ...
    'alpha0', alpha0, 'tolerance', tolerance, 'kmax', kmax, ...
    'h_values', h_values, 'assignment_h', assignment_h, ...
    'test_all_methods', test_all_methods, 'rate_version', 1);

%% Stage 1: prescribed starting points -- exact and FD experiments

if reuse_prescribed
    S = load(checkpoint, 'results', 'settings');
    assert(isequaln(S.settings, settings), ...
        'Checkpoint settings differ from the current configuration.');
    results = S.results;
else
    results = struct([]);

    for i = 1:numel(problems)
        problem = problems(i);

        for n = n_values
            x0 = prescribed_x0(problem, n);
            cgmaxit = min(n, 1000);

            for j = 1:numel(method_names{i})
                name = method_names{i}{j};
                is_tnm = strcmp(name, 'TNM');

                % A: exact gradient and exact Hessian
                configs = [1, NaN, NaN];

                % B: exact gradient, FD Hessian
                % CG methods do not use the Hessian: only one row.
                if is_tnm
                    for h = h_values
                        configs(end+1,:) = [2, NaN, h];
                    end
                else
                    configs(end+1,:) = [2, NaN, NaN];
                end

                % C: FD gradient and FD Hessian
                % Use the same h for both derivatives in TNM.
                for h = h_values
                    if is_tnm
                        configs(end+1,:) = [3, h, h];
                    else
                        configs(end+1,:) = [3, h, NaN];
                    end
                end

                for c = 1:size(configs,1)
                    mode = configs(c,1);
                    hg = configs(c,2);
                    hH = configs(c,3);

                    r = run_experiment(problem, name, 'Prescribed', ...
                        x0, objectives{i}, gradients{i}, hessians{i}, ...
                        gradients_fd{i}, hessians_fd{i}, mode, hg, hH, ...
                        alpha0, tolerance, kmax, cgmaxit);

                    if isempty(results)
                        results = r;
                    else
                        results(end+1) = r;
                    end
                end
            end
        end
    end

    save(checkpoint, 'results', 'settings', '-v7.3');
end

%% Stage 2: generate the second starting points

% Set the seed ONCE, before generating all random starting points.
validateattributes(min_student_id, {'numeric'}, ...
    {'scalar','integer','nonnegative','finite','<=',2^32-1});
rng(min_student_id, 'twister');

starting_points = struct([]);
prescribed_results = results;

for i = 1:numel(problems)
    problem = problems(i);

    for n = n_values
        x0 = prescribed_x0(problem, n);

        % Find exact-derivative runs for this problem and dimension.
        idx = find([prescribed_results.problem] == problem & ...
                   [prescribed_results.n] == n & ...
                   [prescribed_results.mode] == 1);

        % Assume flag = 0 denotes successful convergence.
        candidates = idx([prescribed_results(idx).flag] == 3 & ...
            isfinite([prescribed_results(idx).exact_gradient_norm]) & ...
            [prescribed_results(idx).exact_gradient_norm] <= tolerance);

        % Only the two officially assigned methods determine x_hat,
        % even if all three methods were tested for exploration.
        if problem == 14
            allowed = {'PR-CG','TNM'};
        else
            allowed = {'FR-CG','TNM'};
        end
        candidates = candidates(ismember( ...
            {prescribed_results(candidates).method}, allowed));

        % Screen for finite iterates and negative curvature.
        % A successful small-gradient point with numerically PSD Hessian
        % is used as an approximate minimizer, not as a proof of one.
        valid = false(size(candidates));
        for q = 1:numel(candidates)
            candidate = prescribed_results(candidates(q)).x_final;
            valid(q) = all(isfinite(candidate(:))) && ...
                passes_curvature_check(hessians{i}, candidate);
        end
        candidates = candidates(valid);

        if isempty(candidates)
            x_best = [];
            reference_method = 'Random unit vector';
        else
            [~, pos] = min( ...
                [prescribed_results(candidates).exact_gradient_norm]);
            best = prescribed_results(candidates(pos));
            x_best = best.x_final;
            reference_method = best.method;
        end

        % Separate function: [xr, x_hat] = generate_xr(x0, x_best)
        % Passing [] requests the random-unit-vector fallback.
        [xr, x_hat] = generate_xr(x0, x_best);
        xr = xr(:);
        x_hat = x_hat(:);

        assert(numel(xr) == n && numel(x_hat) == n && ...
               all(isfinite(xr)) && all(isfinite(x_hat)), ...
            'generate_xr returned invalid vectors.');

        s = struct('problem', problem, 'n', n, 'x0', x0, ...
                   'x_hat', x_hat, 'xr', xr, ...
                   'reference_method', reference_method);
        if isempty(starting_points)
            starting_points = s;
        else
            starting_points(end+1) = s;
        end

        fprintf('\nP%d, n=%d: reference = %s, ||x0-xhat|| = %.6e\n', ...
            problem, n, reference_method, norm(x0-x_hat));
    end
end

save('starting_points.mat', 'starting_points', 'min_student_id', '-v7.3');

%% Stage 3: random starting points -- repeat selected configurations

selected_indices = [];

for i = 1:numel(problems)
    problem = problems(i);

    for n = n_values
        s = starting_points([starting_points.problem] == problem & ...
                            [starting_points.n] == n);
        xr = s.xr;
        cgmaxit = min(n, 1000);

        for j = 1:numel(method_names{i})
            name = method_names{i}{j};

            for mode = 1:3
                idx = find([prescribed_results.problem] == problem & ...
                    [prescribed_results.n] == n & ...
                    strcmp({prescribed_results.method}, name) & ...
                    [prescribed_results.mode] == mode);

                % Select h using only the professor's required values.
                % NaN means that a step size is not applicable.
                hg = [prescribed_results(idx).h_gradient];
                hH = [prescribed_results(idx).h_hessian];

                keep = (isnan(hg) | ismember(hg, assignment_h)) & ...
                       (isnan(hH) | ismember(hH, assignment_h));
                idx = idx(keep);

                % Prefer successful FD runs, then the smallest exact
                % gradient norm. If none converged, keep the best
                % finite result and report its failure status.
                best_idx = select_configuration(prescribed_results, idx);
                selected_indices(end+1) = best_idx;
                best = prescribed_results(best_idx);

                r = run_experiment(problem, name, 'Random', xr, ...
                    objectives{i}, gradients{i}, hessians{i}, ...
                    gradients_fd{i}, hessians_fd{i}, mode, ...
                    best.h_gradient, best.h_hessian, ...
                    alpha0, tolerance, kmax, cgmaxit);

                results(end+1) = r;
            end
        end
    end
end

%% Summary and saved results

summary = struct2table(rmfield(results, {'x_final','xseq','sseq','pseq'}));

prescribed_selected = struct2table(rmfield( ...
    prescribed_results(selected_indices), {'x_final','xseq','sseq','pseq'}));

table1_exact = prescribed_selected(prescribed_selected.mode == 1,:);
table2_parameters = table1_exact(:, {'problem','method','n', ...
    'alpha0','tolerance','max_iterations','cgmaxit'});
table3_fd = prescribed_selected(prescribed_selected.mode ~= 1,:);
table4_random = summary(strcmp(summary.start_type, 'Random'),:);

disp(summary);

writetable(summary, 'all_results.csv');
writetable(table1_exact, 'table1_exact.csv');
writetable(table2_parameters, 'table2_parameters.csv');
writetable(table3_fd, 'table3_fd.csv');
writetable(table4_random, 'table4_random.csv');

save('assignment_results.mat', 'results', 'summary', ...
     'starting_points', 'prescribed_selected', 'selected_indices', 'settings', ...
     'min_student_id', '-v7.3');

%% Local functions

function x0 = prescribed_x0(problem, n)
    if problem == 14
        i = (1:n)';
        x0 = (i/(n+1)) .* (1-i/(n+1));
    else
        x0 = ones(n,1);
    end
end

function r = run_experiment(problem, name, start_type, x0, ...
    f, g_exact, H_exact, g_fd, H_fd, mode, hg, hH, ...
    alpha0, tolerance, kmax, cgmaxit)

    is_tnm = strcmp(name, 'TNM');
    labels = {'Exact', 'Exact gradient / FD Hessian', ...
              'FD gradient / FD Hessian'};

    g = g_exact;
    H = H_exact;

    if mode == 3
        g = @(x) g_fd(x,hg);
    end
    if mode ~= 1 && is_tnm
        H = @(x) H_fd(x,hH);
    end

    fprintf('\nP%d | n=%d | %s | %s | %s | hg=%g | hH=%g\n', ...
        problem, numel(x0), name, start_type, labels{mode}, hg, hH);

    tic;
    switch name
        case 'FR-CG'
            [x,~,k,xseq,flag,sseq] = fr_cg(x0,f,g,alpha0,tolerance,kmax);
        case 'PR-CG'
            [x,~,k,xseq,flag,sseq] = pr_cg(x0,f,g,alpha0,tolerance,kmax);
        case 'TNM'
            [x,~,k,xseq,flag,sseq] = tnm(x0,f,g,H,alpha0,tolerance,kmax,cgmaxit);
    end
    elapsed_time = toc;

    f_final = f(x);
    grad_norm = norm(g(x));
    exact_grad_norm = norm(g_exact(x));

    % Estimate order from accepted outer steps, not inner CG steps.
    assert(numel(sseq) == k, 'Step history must contain k entries.');
    [rate, pseq] = experimental_order(sseq, flag == 3 && ...
        isfinite(exact_grad_norm) && exact_grad_norm <= tolerance);


    if mode == 2
        h = hH;
    else
        h = hg;
    end

    if ~is_tnm
        cgmaxit = NaN;
    end

    r = struct('problem', problem, 'method', name, ...
        'start_type', start_type, 'mode', mode, ...
        'derivative', labels{mode}, 'h', h, ...
        'h_gradient', hg, 'h_hessian', hH, 'n', numel(x0), ...
        'iterations', k, 'max_iterations', kmax, ...
        'alpha0', alpha0, 'tolerance', tolerance, 'cgmaxit', cgmaxit, ...
        'objective', f_final, 'gradient_norm', grad_norm, ...
        'exact_gradient_norm', exact_grad_norm, ...
        'time', elapsed_time, 'flag', flag, ...
        'rate_of_convergence', rate, ...
        'x_final', x, 'xseq', xseq, 'sseq', sseq, 'pseq', pseq);

    fprintf('Iterations: %d | f: %.12e | ||g||: %.6e\n', ...
        k, f_final, grad_norm);
    fprintf('Exact ||g||: %.6e | Time: %.6f s | Flag: %d\n', ...
        exact_grad_norm, elapsed_time, flag);
    fprintf('Experimental order: %.6g\n', rate);
end

function best_idx = select_configuration(results, idx)
    assert(~isempty(idx), 'No eligible prescribed configuration.');

    scores = [results(idx).exact_gradient_norm];
    scores(~isfinite(scores)) = Inf;

    successful = [results(idx).flag] == 3 & ...
             isfinite(scores) & ...
             scores <= [results(idx).tolerance];
    if any(successful)
        scores(~successful) = Inf;
    end

    % MATLAB min chooses the first index in the event of a tie.
    [~, pos] = min(scores);
    best_idx = idx(pos);
end

function ok = passes_curvature_check(Hfun, x)
    % Check the exact Hessian at a candidate reference point only.
    % The shift accommodates small roundoff-level negative eigenvalues.
    H = sparse(Hfun(x));
    if any(~isfinite(nonzeros(H)))
        ok = false;
        return;
    end
    H = (H + H')/2;
    shift = 100*eps*max(1,norm(H,inf));
    [~,flag] = chol(H + shift*speye(numel(x)));
    ok = (flag == 0);
end
