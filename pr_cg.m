function [x, p, k, xseq, flag, sseq] = pr_cg( ...
    x_arr, f_x, grad_f_x, alpha0, tolerance, kmax)

    % Stopping flags:
    % 1 = maximum iterations
    % 2 = numerical stagnation (no meaningful representable step)
    % 3 = absolute gradient AND (relative gradient OR relative step)
    % 4 = other line-search failure or nonfinite numerical data
    % sseq contains absolute accepted step norms, not relative steps.

    if nargin < 4 || isempty(alpha0)
        alpha0 = 1;
    end

    if nargin < 5 || isempty(tolerance)
        tolerance = 1e-5;
    end

    if nargin < 6 || isempty(kmax)
        kmax = 5000;
    end

    % Initialization
    x = double(x_arr(:));
    n = length(x);

    f_k = f_x(x);
    g = grad_f_x(x);
    g = g(:);

    % Relative stopping criteria (Laboratory Notes, Section 4.1).
    % The initial gradient norm stays fixed throughout the run.
    g0_norm = norm(g);
    g_norm = g0_norm;
    rel_grad = 1;
    rel_step = Inf;  % No accepted increment at iteration zero.

    p = -g;
    k = 0;
    sseq = zeros(kmax,1);

    c1 = 1e-4;
    rho = 0.7;
    btmax = 50;

    flag = 1;

    if n == 2
        xseq = zeros(n, kmax+1);
        xseq(:,1) = x;
    else
        xseq = [];
    end

    % At an exactly stationary initial point the relative gradient
    % ratio is undefined (0/0). Treat it as already converged.
    if ~isfinite(f_k) || ~isfinite(g0_norm) || any(~isfinite(x))
        flag = 4;
    elseif g0_norm == 0
        flag = 3;
    end

    while flag == 1 && k < kmax
        gg = g'*g;

        % Restart if direction is not sufficiently descent.
        if any(~isfinite(p)) || g'*p >= -1e-3*gg
            p = -g;
        end

        % Armijo backtracking.
        [alpha, f_next, stalled] = backtracking_rule( ...
            x, f_k, g, p, f_x, alpha0, c1, rho, btmax);

        % Retry with steepest descent if the first search fails.
        if isnan(alpha)
            p = -g;
            [alpha, f_next, stalled] = backtracking_rule( ...
                x, f_k, g, p, f_x, alpha0, c1, rho, btmax);

            if isnan(alpha)
                if stalled
                    flag = 2;
                else
                    flag = 4;
                end
                break;
            end
        end

        % Compute the accepted iterate and its gradient.
        x_next = x + alpha*p;
        g_next = grad_f_x(x_next);
        g_next = g_next(:);
        g_next_norm = norm(g_next);

        if ~isfinite(g_next_norm)
            flag = 4;
            break;
        end

        % Absolute increment for convergence-order estimation.
        sseq(k+1) = norm(x_next - x);

        % Relative increment as specified in the laboratory notes.
        x_next_norm = norm(x_next);
        if x_next_norm == 0
            rel_step = Inf;  % Undefined ratio; rely on gradient test.
        else
            rel_step = sseq(k+1)/x_next_norm;
        end

        rel_grad = g_next_norm/g0_norm;

        % Update the nonlinear conjugate-gradient direction.
        % Avoid division by zero if the dot product underflows.
        if gg > 0 && isfinite(gg)
            beta = (g_next'*(g_next - g))/gg;
            p = -g_next + beta*p;
        else
            p = -g_next;
        end

        % Commit accepted step.
        x = x_next;
        g = g_next;
        g_norm = g_next_norm;
        f_k = f_next;

        k = k + 1;

        if n == 2
            xseq(:,k+1) = x;
        end

        % Combined absolute AND relative stopping criteria.
        absolute_ok = g_norm < tolerance;
        relative_ok = rel_grad < tolerance || rel_step < tolerance;

        if absolute_ok && relative_ok
            flag = 3;
        end
        % A small accepted relative increment alone does NOT stop us.
    end

    sseq = sseq(1:k);

    if n == 2
        xseq = xseq(:,1:k+1);
    end
end


%% Armijo backtracking
function [alpha, f_next, stalled] = backtracking_rule( ...
    x, f_k, g, p, f_x, alpha0, c1, rho, btmax)

    alpha = alpha0;
    stalled = false;
    slope = g'*p;
    resolution = eps(max(1, norm(x)));

    for j = 1:btmax
        x_next = x + alpha*p;

        % No representable change: smaller steps cannot help.
        if all(x_next == x)
            stalled = true;
            alpha = NaN;
            f_next = NaN;
            return;
        end

        if all(isfinite(x_next))
            f_next = f_x(x_next);

            if isfinite(f_next) && ...
                    f_next <= f_k + c1*alpha*slope
                stalled = false;
                return;
            end

            % Only classify a FAILED trial at numerical resolution
            % as stagnation. A small accepted step does not stop us.
            stalled = isfinite(f_next) && ...
                      norm(x_next - x) <= resolution;
        else
            stalled = false;
        end

        alpha = rho*alpha;
    end

    alpha = NaN;
    f_next = NaN;
end
