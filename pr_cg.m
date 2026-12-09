function [x, p, k, xseq, flag] = pr_cg( ...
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

    p = -g;
    k = 0;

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
    while norm(g) > tolerance && k < kmax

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

        % Compute new gradient
        g_next = grad_f_x(x_next);
        g_next = g_next(:);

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
    if norm(g) <= tolerance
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