function [x, p, k, xseq, flag, sseq] = tnm( ...
    x_arr, f_x, grad_f_x, hess_f_x, alpha0, tolerance, kmax, cgmaxit)

    % Stopping flags:
    % 1 = maximum iterations
    % 2 = numerical stagnation (no meaningful representable step)
    % 3 = absolute gradient AND (relative gradient OR relative step)
    % 4 = other line-search failure or nonfinite numerical data
    % sseq contains absolute accepted step norms, not relative steps.

    if nargin < 5 || isempty(alpha0)
        alpha0 = 1;
    end

    if nargin < 6 || isempty(tolerance)
        tolerance = 1e-5;
    end

    if nargin < 7 || isempty(kmax)
        kmax = 5000;
    end

    x = double(x_arr(:));
    n = length(x);

    if nargin < 8 || isempty(cgmaxit)
        cgmaxit = min(n, 1000);
    end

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
        % Newton equation and adaptive inner tolerance.
        B_k = hess_f_x(x);
        if any(~isfinite(nonzeros(B_k)))
            flag = 4;
            break;
        end

        c_k = -g;
        eta_k = min(0.5, g_norm);

        p = truncated_cg(B_k, c_k, eta_k, cgmaxit);

        % Descent direction safeguard.
        if any(~isfinite(p)) || g'*p >= 0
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


%% Truncated (preconditioned) conjugate gradient
function z = truncated_cg(B, c, eta, cgmaxit)
    % Solve B*z = c approximately; stop on non-positive curvature.
    % The original (unpreconditioned) residual controls termination.

    n = length(c);
    z = zeros(n, 1);
    r = c;
    norm_c = norm(c);

    if norm_c == 0
        return;
    end

    applyM = prepare_preconditioner(B);
    w = applyM(r);
    rw = r'*w;

    if ~isfinite(rw) || rw <= 0
        z = c;
        return;
    end

    d = w;
    inner_tol = eta*norm_c;

    for j = 1:cgmaxit
        Bd = B*d;
        curvature = d'*Bd;

        % Preserve TNM truncation for indefinite Hessians.
        if ~isfinite(curvature) || curvature <= 0
            if j == 1
                z = c;
            end
            return;
        end

        alpha_j = rw/curvature;
        z_next = z + alpha_j*d;
        r_next = r - alpha_j*Bd;

        if any(~isfinite(z_next)) || any(~isfinite(r_next))
            if j == 1
                z = c;
            end
            return;
        end

        z = z_next;

        if norm(r_next) <= inner_tol
            % Verify convergence using the true original residual.
            r_true = c - B*z;
            if norm(r_true) <= inner_tol
                return;
            end

            % Correct residual drift and restart inner CG.
            r = r_true;
            w = applyM(r);
            rw = r'*w;
            if ~isfinite(rw) || rw <= 0
                return;
            end
            d = w;
            continue;
        end

        w_next = applyM(r_next);
        rw_next = r_next'*w_next;

        if ~isfinite(rw_next) || rw_next <= 0
            return;
        end

        % Preconditioned Fletcher-Reeves coefficient.
        beta = rw_next/rw;
        d = w_next + beta*d;

        r = r_next;
        rw = rw_next;
    end
end


%% Choose an SPD preconditioner only when needed
function applyM = prepare_preconditioner(B)
    cond_limit = 200;
    applyM = @(r) r;  % No preconditioning by default.

    diagonal = full(diag(B));
    is_diagonal = nnz(B) == nnz(diagonal);

    if is_diagonal
        % Exact 1-norm (also 2-norm) condition number for diagonal B.
        min_abs = min(abs(diagonal));
        if min_abs == 0
            kappa_est = Inf;
        else
            kappa_est = max(abs(diagonal))/min_abs;
        end
    else
        % Estimate kappa_1(B) without forming inv(B) or a dense Hessian.
        % Restore the RNG state: condest may use random numbers.
        saved_rng = rng;
        try
            kappa_est = condest(B);
        catch
            kappa_est = Inf; % Conservative fallback.
        end
        rng(saved_rng);
    end

    if isfinite(kappa_est) && kappa_est <= cond_limit
        return;
    end

    % Incomplete Cholesky for a sparse, non-diagonal Hessian.
    % A successful factor defines an SPD preconditioner M = L*L'.
    if issparse(B) && ~is_diagonal && all(diagonal > 0)
        try
            L = ichol(B, struct('type', 'nofill'));
            if all(isfinite(nonzeros(L))) && all(diag(L) > 0)
                applyM = @(r) L'\(L\r);
                return;
            end
        catch
            % Indefinite or singular Hessian: use positive Jacobi below.
        end
    end

    % Positive Jacobi scaling, including indefinite/near-singular B.
    % This changes M, NOT the Hessian B in the Newton equation.
    scale = max(1, norm(B, inf));
    if isfinite(scale)
        m = max(abs(diagonal), sqrt(eps)*scale);
        applyM = @(r) r./m;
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
