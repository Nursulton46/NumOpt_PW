function [f_handle, grad_handle, hess_handle, grad_fd_handle, hess_fd_handle] = pr16_functions(p)
%PR16_FUNCTIONS Problem 16 for a fixed parameter p.
%   [f,g,H,gFD,HFD] = pr16_functions(p)
%   Use f(x), g(x), H(x), gFD(x,h), HFD(x,h) with scalar step h.
    f_handle = @(arr) f_x(arr, p);
    grad_handle = @(arr) grad_f_x(arr, p);
    hess_handle = @(arr) hess_f_x(arr, p);
    grad_fd_handle = @(arr, h) grad_f_x_fd(arr, h, p);
    hess_fd_handle = @(arr, h) hess_f_x_fd(arr, h, p);
end

function [i, gamma_i] = weights(n, p)
    i = (1:n)';
    gamma_i = 1 + (0.5*p ./ (9+i.^2)) .* (1 + 0.2*(-1).^(p+i));
end

function [i, b] = coefficients(n, p)
    % Collect sin(x_i) from terms i+1 and i-1. Their weights differ
    % by 2 except at the last coordinate, where term n+1 is absent.
    [i, gamma_i] = weights(n, p);
    b = 2*gamma_i;
    b(n) = -(n-1)*gamma_i(n);
end

function result = f_x(arr, p)
    x = arr(:);
    [i, b] = coefficients(numel(x), p);
    result = sum(i.*(1-cos(x)) + b.*sin(x));
end

function g = grad_f_x(arr, p)
    x = arr(:);
    [i, b] = coefficients(numel(x), p);
    g = i.*sin(x) + b.*cos(x);
end

function H = hess_f_x(arr, p)
    x = arr(:);
    n = numel(x);
    [i, b] = coefficients(n, p);
    d = i.*cos(x) - b.*sin(x);
    H = spdiags(d, 0, n, n);
end

function sums = local_sums(shifted, i, base, left, right, gamma_i)
    % Keep the original three local terms for finite differences.
    % Row i represents a perturbation of x_i alone.
    s = gamma_i.*sin(shifted);
    prev = i(1:end-1).*(base(1:end-1) + left(1:end-1) - s(2:end));
    center = i.*(1 - cos(shifted) + left - right);
    next = i(2:end).*(base(2:end) + s(1:end-1) - right(2:end));
    sums = [0; prev] + center + [next; 0];
end

function [plus, minus, zero] = fd_values(x, h, p)
    [i, gamma_i] = weights(numel(x), p);
    base = 1 - cos(x);
    s = gamma_i.*sin(x);
    left = [0; s(1:end-1)];
    right = [s(2:end); 0];
    plus = local_sums(x+h, i, base, left, right, gamma_i);
    minus = local_sums(x-h, i, base, left, right, gamma_i);
    if nargout > 2
        terms = i.*(base + left - right);
        zero = [0; terms(1:end-1)] + terms + [terms(2:end); 0];
    end
end

function g = grad_f_x_fd(arr, h, p)
    [plus, minus] = fd_values(arr(:), h, p);
    g = (plus - minus)/(2*h);
end

function H = hess_f_x_fd(arr, h, p)
    n = numel(arr);
    [plus, minus, zero] = fd_values(arr(:), h, p);
    d = (plus - 2*zero + minus)/(h^2);
    H = spdiags(d, 0, n, n);
end
