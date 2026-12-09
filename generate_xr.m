function [xr, x_hat] = generate_xr(x0, x_hat)

    x0 = x0(:);
    n = length(x0);

    % If neither method found a minimum
    if isempty(x_hat)

        v = randn(n,1);
        u = v / norm(v);

        x_hat = x0 + u;

    end

    x_hat = x_hat(:);

    % Covariance coefficient
    variance = norm(x0 - x_hat) / 3;

    % Generate random starting point
    xr = x0 + sqrt(variance) * randn(n,1);

end