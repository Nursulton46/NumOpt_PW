%% fuction export
function [f_handle, grad_handle, hess_handle, grad_fd_handle, hess_fd_handle] = pr16_functions(p)
    f_handle = @(arr) f_x(arr, p);
    grad_handle = @(arr) grad_f_x(arr, p);
    hess_handle = @(arr) hess_f_x(arr, p);
    grad_fd_handle = @(arr, h) grad_f_x_fd(arr, h, p);
    hess_fd_handle = @(arr, h) hess_f_x_fd(arr, h, p);
end


%% gamma func
function result = gamma(i, p)
    result = 1 + (0.5*p ./ (9+i.^2)) ...
               .* (1 + 0.2*(-1)^(p+i));
end


%% fuction A
function result = A(i)
    result = i;
end


%% function B
function result = B(i, n, p)
    result = gamma(i-1, p);
    result(i == 1) = 1;
end


%% function C
function result = C(i, n, p)
    result = gamma(i+1, p);
    result(i == n) = 1;
end


%% function D_i_x
function result = D_i_x(i, n, x, p)
    result = sin(x);
end


%% function  D_i_bwr_x
function result = D_i_bwr_x(i, n, x, p)
    c = C(i-1, n, p);
    result = -c.*cos(x);
end


%% function  D_i_fwr_x
function result = D_i_fwr_x(i, n, x, p)
    b = B(i+1, n, p);
    result = b.*cos(x);
end


%% function D_i
function result = D_i(i, n, x, y, z, p)
    b = B(i, n, p);
    c = C(i, n, p);
    result = 1 - cos(x) ...
               + b.*sin(z) ...
               - c.*sin(y);
end


%% derivative function g_i
function result = g_i(i, n, x, p)
    dx = A(i) * D_i_x(i, n, x, p);

    if n == 1
        result = dx;

    elseif i == 1
        df = A(i+1) * D_i_fwr_x(i, n, x, p);
        result = dx + df;

    elseif i == n
        db = A(i-1) * D_i_bwr_x(i, n, x, p);
        result = db + dx;

    else
        db = A(i-1) * D_i_bwr_x(i, n, x, p);
        df = A(i+1) * D_i_fwr_x(i, n, x, p);
        result = db + dx + df;
    end
end


%% gradient function grad_f_x
function g = grad_f_x(arr, p)
    arr = arr(:);
    n = length(arr);
    g = zeros(n, 1);

    for i = 1:n
        x = arr(i);
        g(i) = g_i(i, n, x, p);
    end
end


%% function f_i
function result = f(i, n, x, y, z, p)
    a = A(i);
    d = D_i(i, n, x, y, z, p);
    result = sum(a.*d);
end



%% fuction f
function result = f_x(arr, p)
    arr = arr(:);
    n = length(arr);
    X = [0; arr; 0];
    total = 0;
    for i = 1:n
        x = X(i+1);
        y = X(i+2);
        z = X(i);

        total = total + f(i, n, x, y, z, p);
    end
    result = total;
end



%% double derivative of D_{i} by x_{i}, x_{i}
function result = D2_i_x_i_x_i(i, n, x, p)
    result = A(i)*cos(x);
end


%% double derivative of D_{i} by x_{i}, x_{i-1}
function result = D2_i_x_i_x_i1bwr(i, n, x, p)
    result = 0;
end


%% double derivative of D_{i} by x_{i}, x_{i+1}
function result = D2_i_x_i_x_i1fwr(i, n, x, p)
    result = 0;
end


%% double derivative of D_{i} by x_{i}, x_{i-2}
function result = D2_i_x_i_x_i2bwr(i, n, x, p)
    result = 0;
end


%% double derivative of D_{i} by x_{i}, x_{i+2}
function result = D2_i_x_i_x_i2fwr(i, n, x, p)
    result = 0;
end


%% double derivative of D_{i-1} by x_{i}, x_{i}
function result = D2_i1bwr_x_i_x_i(i, n, x, p)
    a = A(i-1);
    c = C(i-1, n, p);
    result = a*c*sin(x);
end


%% double derivative of D_{i-1} by x_{i}, x_{i-1}
function result = D2_i1bwr_x_i_x_i1bwr(i, n, x, p)
    result = 0;
end


%% double derivative of D_{i-1} by x_{i}, x_{i+1}
function result = D2_i1bwr_x_i_x_i1fwr(i, n, x, p)
    result = 0;
end


%% double derivative of D_{i-1} by x_{i}, x_{i-2}
function result = D2_i1bwr_x_i_x_i2bwr(i, n, x, p)
    result = 0;
end


%% double derivative of D_{i-1} by x_{i}, x_{i+2}
function result = D2_i1bwr_x_i_x_i2fwr(i, n, x, p)
    result = 0;
end


%% double derivative of D_{i+1} by x_{i}, x_{i}
function result = D2_i1fwr_x_i_x_i(i, n, x, p)
    a = A(i+1);
    b = B(i+1, n, p);
    result = -a*b*sin(x);
end


%% double derivative of D_{i+1} by x_{i}, x_{i-1}
function result = D2_i1fwr_x_i_x_i1bwr(i, n, x, p)
    result = 0;
end


%% double derivative of D_{i+1} by x_{i}, x_{i+1}
function result = D2_i1fwr_x_i_x_i1fwr(i, n, x, p)
    result = 0;
end


%% double derivative of D_{i+1} by x_{i}, x_{i-2}
function result = D2_i1fwr_x_i_x_i2bwr(i, n, x, p)
    result = 0;
end


%% double derivative of D_{i+1} by x_{i}, x_{i+2}
function result = D2_i1fwr_x_i_x_i2fwr(i, n, x, p)
    result = 0;
end


%% Hessian
function H = hess_f_x(arr, p)
    arr = arr(:);
    n = length(arr);

    diagonal = zeros(n, 1);

    derivatives = {
        @D2_i1bwr_x_i_x_i;
        @D2_i_x_i_x_i;
        @D2_i1fwr_x_i_x_i
    };

    for i = 1:n
        x = arr(i);
        total = 0;
        for l = max(1, i-1):min(n, i+1)
            row = l-i+2;
            derivative = derivatives{row};
            total = total + derivative(i, n, x, p);
        end
        diagonal(i) = total;
    end
    H = spdiags(diagonal, 0, n, n);
end



%% local d_i
function result = d_local(i, n, X, h, p)
    result = 0;
    for k = max(1, i-1):min(n, i+1)
        x = X(k+1);
        y = X(k+2);
        z = X(k);

        x = x + h*(k == i);
        y = y + h*(k+1 == i);
        z = z + h*(k-1 == i);

        result = result + f(k, n, x, y, z, p);
    end
end


%% Fin diff gradient
function g = grad_f_x_fd(arr, h, p)
    arr = arr(:);
    n = length(arr);

    X = [0; arr; 0];
    g = zeros(n, 1);

    for i = 1:n
        d_plus = d_local(i, n, X, h, p);
        d_minus = d_local(i, n, X, -h, p);
        g(i) = (d_plus - d_minus)/(2*h);
    end
end


%% Fin diff H_ii
function result = H_ii_fd(i, n, X, h, p)
    d_plus = d_local(i, n, X, h, p);
    d_zero = d_local(i, n, X, 0, p);
    d_minus = d_local(i, n, X, -h, p);

    result = (d_plus - 2*d_zero + d_minus)/(h^2);
end


%% Fin diff H
function H = hess_f_x_fd(arr, h, p)
    arr = arr(:);
    n = length(arr);

    X = [0; arr; 0];
    diagonal = zeros(n, 1);

    for i = 1:n
        diagonal(i) = H_ii_fd(i, n, X, h, p);
    end
    H = spdiags(diagonal, 0, n, n);
end








