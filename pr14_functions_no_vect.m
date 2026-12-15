%% function export
function [f_handle, grad_handle, hess_handle,grad_fd_handle, hess_fd_handle] = pr14_functions_no_vect()
    f_handle = @f_x;
    grad_handle = @grad_f_x;
    hess_handle = @hess_f_x;
    grad_fd_handle = @grad_f_x_fd;
    hess_fd_handle = @hess_f_x_fd;
end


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


%% function derivative : d D_i / d x_i
function result = D_i_x(i, n, x, y, z)

    a = A();
    b = B(n);
    c = C(i, n);

    result = 2*a^2*x - a*y - a*z ...
           + 4*a*b*x^3 ...
           + 9*a*b*c*x^2 ...
           + 6*a*b*c^2*x ...
           + a*b*c^3 ...
           - a*y ...
           - 3*b*x^2*y ...
           - 6*b*c*x*y ...
           - 3*b*c^2*y ...
           - a*z ...
           - 3*b*x^2*z ...
           - 6*b*c*x*z ...
           - 3*b*c^2*z ...
           + a*b*(x+c)^3 ...
           + 3*a*b*x*(x+c)^2 ...
           - 3*b*(x+c)^2*y ...
           - 3*b*(x+c)^2*z ...
           + 6*b^2*(x+c)^5;
end

%% function derivative : d D_{i+1} / d x_i
function result = D_i_fwr_x(i, n, x, y, z, v)
    a = A();
    b = B(n);
    c = C(i-1, n);

    result = -2*a*y + 2*v + 2*x ...
             -b*y^3 ...
             -3*b*c*y^2 ...
             -3*b*c^2*y ...
             -b*c^3 ...
             -b*(y+c)^3;

end


%% function derivative : d D_{i-1} / d x_i
function result = D_i_bwr_x(i, n, x, y, z, w)
    a = A();
    b = B(n);
    c = C(i+1, n);

    result = -2*a*z + 2*w + 2*x ...
             -b*z^3 ...
             -3*b*c*z^2 ...
             -3*b*c^2*z ...
             -b*c^3 ...
             -b*(z+c)^3;
end


%% function derivative : d D_i / d x_{i-1}
function result = D_i_y(i, n, x, y, z)
    a = A();
    b = B(n);
    c = C(i, n);

    result = -a*x ...
             -a*x + 2*y + z ...
             -b*x^3 ...
             -3*b*c*x^2 ...
             -3*b*c^2*x ...
             -b*c^3 ...
             +z ...
             -b*(x+c)^3;
end


%% function derivative : d D_i / d x_{i+1}
function result = D_i_z(i, n, x, y, z)
    a = A();
    b = B(n);
    c = C(i, n);

    result = -a*x ...
             +y ...
             -a*x + y + 2*z ...
             -b*x^3 ...
             -3*b*c*x^2 ...
             -3*b*c^2*x ...
             -b*c^3 ...
             -b*(x+c)^3;
end


%% function derivative : g_i
function result = g_i(i, n, x, y, z, v, w)
    dx = D_i_x(i, n, x, y, z);
    if n == 1
        result = 0.5 * dx;

    elseif i == 1
        db = D_i_bwr_x(i, n, x, y, z, w);
        result = 0.5 * (dx + db);

    elseif i == n
        df = D_i_fwr_x(i, n, x, y, z, v);
        result = 0.5 * (df + dx);

    else
        df = D_i_fwr_x(i, n, x, y, z, v);
        db = D_i_bwr_x(i, n, x, y, z, w);

        result = 0.5 * (df + dx + db);
    end
end



%% gradient vector g
function g = grad_f_x(arr)
    arr = arr(:);
    n = length(arr);
    X = [0; 0; arr; 0; 0];
    g = zeros(n, 1);

    for i = 1:n
        % because array is padded by 2,  [0, x, 0]
        x = X(i+2);
        y = X(i+1);
        z = X(i+3);
        v = X(i);
        w = X(i+4);

        g(i) = g_i(i, n, x, y, z, v, w);
    end
end


%% function f
function result = f_x(arr)
    n = length(arr);
    total = 0;

    for i = 1:n
        x = arr(i);
        if i == 1
            y = 0;
        else
            y = arr(i-1);
        end

        if i == n
            z = 0;
        else
            z = arr(i+1);
        end
        total = total + D_i(i, n, x, y, z);
    end
    result = total / 2;
end

%% double derivative of D_{i} by x_{i}, x_{i}
function result = D2_i_x_i_x_i(i, n, x, y, z, v, w)
    a = A();
    b = B(n);
    c = C(i, n);

    result = 2*a^2 ...
             + 12*a*b*x^2 ...
             + 18*a*b*c*x ...
             + 6*a*b*c^2 ...
             - 6*b*x*y ...
             - 6*b*c*y ...
             - 6*b*x*z ...
             - 6*b*c*z ...
             + 3*a*b*(x+c)^2 ...
             + 3*a*b*(x+c)^2 ...
             + 6*a*b*x*(x+c) ...
             - 6*b*(x+c)*y ...
             - 6*b*(x+c)*z ...
             + 30*b^2*(x+c)^4;
end



%% double derivative of D_{i} by x_{i}, x_{i-1}
function result = D2_i_x_i_x_i1bwr(i, n, x, y, z, v, w)
    a = A();
    b = B(n);
    c = C(i, n);

    result = -2*a ...
             - 3*b*x^2 ...
             - 6*b*c*x ...
             - 3*b*c^2 ...
             - 3*b*(x+c)^2;
end

%% double derivative of D_{i} by x_{i}, x_{i+1}
function result = D2_i_x_i_x_i1fwr(i, n, x, y, z, v, w)

    a = A();
    b = B(n);
    c = C(i, n);

    result = -2*a ...
             - 3*b*x^2 ...
             - 6*b*c*x ...
             - 3*b*c^2 ...
             - 3*b*(x+c)^2;
end


%% double derivative of D_{i} by x_{i}, x_{i-2}
function result = D2_i_x_i_x_i2bwr(i, n, x, y, z, v, w)
    result = 0;
end


%% double derivative of D_{i} by x_{i}, x_{i+2}
function result = D2_i_x_i_x_i2fwr(i, n, x, y, z, v, w)
    result = 0;
end


%% double derivative of D_{i-1} by x_{i}, x_{i}
function result = D2_i1bwr_x_i_x_i(i, n, x, y, z, v, w)
    result = 2;
end


%% double derivative of D_{i-1} by x_{i}, x_{i-1}
function result = D2_i1bwr_x_i_x_i1bwr(i, n, x, y, z, v, w)
    a = A();
    b = B(n);
    c = C(i-1, n);

    result = -2*a ...
             - 3*b*y^2 ...
             - 6*b*c*y ...
             - 3*b*c^2 ...
             - 3*b*(y+c)^2;
end


%% double derivative of D_{i-1} by x_{i}, x_{i+1}
function result = D2_i1bwr_x_i_x_i1fwr(i, n, x, y, z, v, w)
    result = 0;
end


%% double derivative of D_{i-1} by x_{i}, x_{i-2}
function result = D2_i1bwr_x_i_x_i2bwr(i, n, x, y, z, v, w)
    result = 2;
end


%% double derivative of D_{i-1} by x_{i}, x_{i+2}
function result = D2_i1bwr_x_i_x_i2fwr(i, n, x, y, z, v, w)
    result = 0;
end


%% double derivative of D_{+1i} by x_{i}, x_{i}
function result = D2_i1fwr_x_i_x_i(i, n, x, y, z, v, w)
    result = 2;
end


%% double derivative of D_{i+1} by x_{i}, x_{i-1}
function result = D2_i1fwr_x_i_x_i1bwr(i, n, x, y, z, v, w)
    result = 0;
end


%% double derivative of D_{i+1} by x_{i}, x_{i+1}
function result = D2_i1fwr_x_i_x_i1fwr(i, n, x, y, z, v, w)
    a = A();
    b = B(n);
    c = C(i+1, n);

    result = -2*a ...
             - 3*b*z^2 ...
             - 6*b*c*z ...
             - 3*b*c^2 ...
             - 3*b*(z+c)^2;
end


%% double derivative of D_{i+1} by x_{i}, x_{i-2}
function result = D2_i1fwr_x_i_x_i2bwr(i, n, x, y, z, v, w)
    result = 0;
end


%% double derivative of D_{i+1} by x_{i}, x_{i+2}
function result = D2_i1fwr_x_i_x_i2fwr(i, n, x, y, z, v, w)
    result = 2;
end



%% Hessian
function H = hess_f_x(arr)
    arr = arr(:);
    n = length(arr);

    X = [0; 0; arr; 0; 0];
    H = spalloc(n, n, 5*n);

    derivatives = {
        @D2_i1bwr_x_i_x_i2bwr, ...
        @D2_i1bwr_x_i_x_i1bwr, ...
        @D2_i1bwr_x_i_x_i, ...
        @D2_i1bwr_x_i_x_i1fwr, ...
        @D2_i1bwr_x_i_x_i2fwr;

        @D2_i_x_i_x_i2bwr, ...
        @D2_i_x_i_x_i1bwr, ...
        @D2_i_x_i_x_i, ...
        @D2_i_x_i_x_i1fwr, ...
        @D2_i_x_i_x_i2fwr;

        @D2_i1fwr_x_i_x_i2bwr, ...
        @D2_i1fwr_x_i_x_i1bwr, ...
        @D2_i1fwr_x_i_x_i, ...
        @D2_i1fwr_x_i_x_i1fwr, ...
        @D2_i1fwr_x_i_x_i2fwr
    };

    for i = 1:n
        x = X(i+2);
        y = X(i+1);
        z = X(i+3);
        v = X(i);
        w = X(i+4);

        for j = max(1, i-2):min(n, i+2)
            total = 0;

            for l = max(1, i-1):min(n, i+1)
                row = l-i+2;
                col = j-i+3;
                derivative = derivatives{row, col};
                total = total + ...
                    derivative(i, n, x, y, z, v, w);
            end

            H(i,j) = 0.5*total;
        end
    end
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

%% fin diff gradient
function g = grad_f_x_fd(arr, h)
    arr = arr(:);
    n = length(arr);
    X = [0; arr; 0];
    g = zeros(n, 1);

    for i = 1:n

        d_plus = d_local(i, n, X, h);
        d_minus = d_local(i, n, X, -h);

        g(i) = (d_plus - d_minus)/(4*h);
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


