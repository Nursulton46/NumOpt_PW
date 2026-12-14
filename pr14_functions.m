function [f_handle, grad_handle, hess_handle, grad_fd_handle, hess_fd_handle] = pr14_functions()
%PR14_FUNCTIONS Problem 14 with zero boundary values x_0 = x_{n+1} = 0.
%   [f,g,H,gFD,HFD] = pr14_functions()
%   Use f(x), g(x), H(x), gFD(x,h), HFD(x,h) with scalar step h.
    f_handle = @f_x;
    grad_handle = @grad_f_x;
    hess_handle = @hess_f_x;
    grad_fd_handle = @grad_f_x_fd;
    hess_fd_handle = @hess_f_x_fd;
end

function [r, u, b] = residual(x)
    n = numel(x);
    b = B(n);
    u = x + C((1:n)', n);
    r = 2*x - [0; x(1:end-1)] - [x(2:end); 0] + b*u.^3;
end

function result = f_x(arr)
    r = residual(arr(:));
    result = 0.5 * (r.' * r);
end

function g = grad_f_x(arr)
    % J is symmetric tridiagonal with off-diagonals equal to -1.
    [r, u, b] = residual(arr(:));
    a = 2 + 3*b*u.^2;
    g = a.*r - [0; r(1:end-1)] - [r(2:end); 0];
end

function H = hess_f_x(arr)
    % H = J'*J + diag(6*b*u.*r). Each existing neighbor adds 1
    % to the main diagonal of J'*J.
    [r, u, b] = residual(arr(:));
    n = numel(r);
    a = 2 + 3*b*u.^2;
    d = a.^2 + 6*b*u.*r + 2;
    d(1) = d(1) - 1;
    d(n) = d(n) - 1;

    % Build only the two upper bands, then reflect them.
    j = (1:n-1)';
    k = (1:n-2)';
    first = -(a(j) + a(j+1));
    U = sparse([j; k], [j+1; k+2], [first(:); ones(numel(k),1)], n, n);
    H = spdiags(d, 0, n, n) + U + U.';
end

function g = grad_f_x_fd(arr, h)
    x = arr(:);
    n = numel(x);
    c = C((1:n)', n);
    b = B(n);
    left = [0; x(1:end-1)];
    right = [x(2:end); 0];
    cubic = b*(x+c).^3;
    plus = local_sums(x+h, x, left, right, cubic, b, c);
    minus = local_sums(x-h, x, left, right, cubic, b, c);
    % Central difference with the additional factor 1/2 from f.
    g = (plus - minus)/(4*h);
end

function sums = local_sums(shifted, x, left, right, cubic, b, c)
    % Entry i changes only x_i. Collect D_{i-1}, D_i and D_{i+1}
    % in the same order as the scalar d_local used by the FD Hessian.
    center = (2*shifted - left - right + b*(shifted+c).^3).^2;
    prev = (2*x(1:end-1) - left(1:end-1) - shifted(2:end) ...
            + cubic(1:end-1)).^2;
    next = (2*x(2:end) - shifted(1:end-1) - right(2:end) ...
            + cubic(2:end)).^2;
    sums = [0; prev] + center + [next; 0];
end

%% Original scalar finite-difference Hessian and its helpers
%% constant A
function result = A()
    result = 2;
end


%% function B
function result = B(n)
    result = 1 / (2 * (n + 1)^2);
end


%% function C
function result = C(i, n)
    result = i / (n + 1) + 1;
end

%% function D_i
function result = D_i(i, n, x, y, z)
    a = A();
    b = B(n);
    c = C(i, n);
    result = (a*x - y - z + b*(x+c)^3)^2;
end


%% fin diff D(x,i)
function result = D_i_shift(k, n, X, i, hi, j, hj)
    x = X(k+1);
    y = X(k);
    z = X(k+2);

    x = x + hi*(k == i)   + hj*(k == j);
    y = y + hi*(k-1 == i) + hj*(k-1 == j);
    z = z + hi*(k+1 == i) + hj*(k+1 == j);

    result = D_i(k, n, x, y, z);
end


%% fin diff d(x, i)
function result = d_local(i, n, X, h)
    result = 0;

    for k = max(1, i-1):min(n, i+1)

        result = result + ...
            D_i_shift(k, n, X, i, h, i, 0);
    end
end

%% fin diff H_ii
function result = H_ii_fd(i, n, X, h)
    d_plus = d_local(i, n, X, h);
    d_zero = d_local(i, n, X, 0);
    d_minus = d_local(i, n, X, -h);

    result = (d_plus - 2*d_zero + d_minus)/(2*h^2);
end


%% H_ij helper
function result = delta_D(k, n, X, i, j, h)
    d_ij = D_i_shift(k, n, X, i, h, j, h);
    d_i  = D_i_shift(k, n, X, i, h, j, 0);
    d_j  = D_i_shift(k, n, X, i, 0, j, h);
    d_0  = D_i_shift(k, n, X, i, 0, j, 0);

    result = d_ij - d_i - d_j + d_0;
end


%% fin diff H_ij
function result = H_ij_fd(i, j, n, X, h)
    if j == i+1
        d1 = delta_D(i, n, X, i, j, h);
        d2 = delta_D(i+1, n, X, i, j, h);
        result = (d1 + d2)/(2*h^2);
    elseif j == i+2
        d1 = delta_D(i+1, n, X, i, j, h);
        result = d1/(2*h^2);
    else
        result = 0;
    end
end


%% fin diff H
function H = hess_f_x_fd(arr, h)
    arr = arr(:);
    n = length(arr);
    X = [0; arr; 0];

    diagonal = zeros(n, 1);
    off_diag1 = zeros(max(n-1, 0), 1);
    off_diag2 = zeros(max(n-2, 0), 1);

    for i = 1:n
        % Diagonal elements
        diagonal(i) = H_ii_fd(i, n, X, h);
        % First upper off-diagonal
        if i+1 <= n
            off_diag1(i) = H_ij_fd(i, i+1, n, X, h);
        end
        % Second upper off-diagonal
        if i+2 <= n
            off_diag2(i) = H_ij_fd(i, i+2, n, X, h);
        end
    end

    % Valid indices
    i0 = (1:n)';
    i1 = (1:n-1)';
    i2 = (1:n-2)';

    % Construct sparse diagonal matrices
    H0 = sparse(i0, i0, diagonal, n, n);
    H1 = sparse(i1, i1+1, off_diag1, n, n);
    H2 = sparse(i2, i2+2, off_diag2, n, n);
    % Assemble symmetric Hessian
    H = H0 + H1 + H1' + H2 + H2';
end
