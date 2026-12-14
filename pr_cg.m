function [x, p, k, xseq, flag, sseq] = pr_cg( ...
    x_arr, f_x, grad_f_x, alpha0, tolerance, kmax)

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

    % Relative stopping criteria (Laboratory Notes, Section 4.1)
    g0_norm = norm(g);
    if g0_norm == 0
        rel_grad = 0;   % Initial point is already stationary
    else
        rel_grad = norm(g)/g0_norm;
    end
    rel_step = Inf;    % No accepted step yet

    p = -g;
    k = 0;
    sseq = zeros(kmax,1);

    % Backtracking parameters
    c1 = 1e-4;
    rho = 0.7;
    btmax = 50;

    flag = 1;

    % Store trajectory only for n = 2
    if n == 2
        xseq = zeros(n, kmax+1);
        xseq(:,1) = x;
    else
        xseq = [];
    end

    % Main PR-CG loop
    while k < kmax && ~(rel_grad < tolerance || rel_step < tolerance)

        gg = g' * g;

        % Check descent direction
        if any(~isfinite(p)) || g'*p >= -1e-3*gg
            p = -g;
        end

        % Armijo backtracking
        alpha = backtracking_rule( ...
            x, f_k, g, p, f_x, alpha0, c1, rho, btmax);

        % Restart if backtracking fails
        if isnan(alpha)

            p = -g;

            alpha = backtracking_rule( ...
                x, f_k, g, p, f_x, alpha0, c1, rho, btmax);

            if isnan(alpha)
                flag = 2;
                break;
            end

        end

        % Update position
        x_next = x + alpha*p;
        sseq(k+1) = norm(x_next - x);

        % Relative increment (keep sseq as absolute step norms)
        x_next_norm = norm(x_next);
        if x_next_norm == 0
            rel_step = Inf; % Ratio undefined at zero: use gradient test
        else
            rel_step = sseq(k+1)/x_next_norm;
        end

        % Compute new gradient
        g_next = grad_f_x(x_next);
        g_next = g_next(:);
        rel_grad = norm(g_next)/g0_norm;

        % Polak-Ribiere coefficient
        beta = (g_next' * (g_next - g)) / gg;

        % Update search direction
        p_next = -g_next + beta*p;

        % Update variables
        x = x_next;
        g = g_next;
        p = p_next;
        f_k = f_x(x);

        k = k + 1;

        % Save trajectory
        if n == 2
            xseq(:,k+1) = x;
        end

    end

    % Check convergence
    sseq = sseq(1:k);

    % Stop successfully if either relative criterion is satisfied.
    if flag ~= 2 && (rel_grad < tolerance || rel_step < tolerance)
        flag = 0;
    end

    % Remove unused columns
    if n == 2
        xseq = xseq(:,1:k+1);
    end

end


%% Armijo backtracking

function alpha = backtracking_rule( ...
    x, f_k, g, p, f_x, alpha0, c1, rho, btmax)

    alpha = alpha0;

    for j = 1:btmax

        x_next = x + alpha*p;
        f_next = f_x(x_next);

        if isfinite(f_next) && any(x_next ~= x) && ...
                f_next <= f_k + c1*alpha*(g'*p)

            return;

        end

        alpha = rho*alpha;

    end

    alpha = NaN;

end
