function [x, p, k, xseq, flag] = tnm( ...
    x_arr, f_x, grad_f_x, hess_f_x, ...
    alpha0, tolerance, kmax, cgmaxit)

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

    p = -g;
    k = 0;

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

    %% Outer Newton loop

    while norm(g) > tolerance && k < kmax
        % Hessian and right-hand side
        B_k = hess_f_x(x);
        c_k = -g;
        % Forcing term
        eta_k = min(0.5, norm(g));
        % Inner truncated CG
        p = truncated_cg(B_k, c_k, eta_k, cgmaxit);
        % Descent direction safeguard
        if any(~isfinite(p)) || g'*p >= 0
            p = -g;
        end

        % Armijo backtracking
        alpha = backtracking_rule( ...
            x, f_k, g, p, f_x, ...
            alpha0, c1, rho, btmax);

        % Retry with steepest descent
        if isnan(alpha)
            p = -g;

            alpha = backtracking_rule( ...
                x, f_k, g, p, f_x, ...
                alpha0, c1, rho, btmax);

            if isnan(alpha)
                flag = 2;
                break;
            end
        end

        % Update position
        x_next = x + alpha*p;
        % Calculate new gradient
        g_next = grad_f_x(x_next);
        g_next = g_next(:);
        % Update variables
        x = x_next;
        g = g_next;
        f_k = f_x(x);

        k = k + 1;

        if n == 2
            xseq(:,k+1) = x;
        end
    end

    if norm(g) <= tolerance
        flag = 0;
    end

    if n == 2
        xseq = xseq(:,1:k+1);
    end
end


%% Inner truncated conjugate gradient

function z = truncated_cg(B_k, c_k, eta_k, cgmaxit)
    n = length(c_k);

    z = zeros(n, 1);
    r = c_k;
    d = r;

    norm_c = norm(c_k);

    if norm_c == 0
        return;
    end

    for j = 0:cgmaxit-1
        Bd = B_k*d;
        curvature = d'*Bd;

        % Non-positive curvature
        if curvature <= 0 || ~isfinite(curvature)
            if j == 0
                z = c_k;
            end
            return;
        end

        rr = r'*r;

        % CG step length
        alpha_j = rr / curvature;
        % Update approximate solution
        z = z + alpha_j*d;
        % Update residual
        r_next = r - alpha_j*Bd;
        % Inner stopping criterion
        if norm(r_next) <= eta_k*norm_c
            return;
        end

        % CG coefficient
        beta = (r_next'*r_next) / rr;
        % Update CG direction
        d = r_next + beta*d;
        % Update residual
        r = r_next;
    end
end


%% Armijo backtracking

function alpha = backtracking_rule( ...
    x, f_k, g, p, f_x, ...
    alpha0, c1, rho, btmax)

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

    alpha = NaN
end