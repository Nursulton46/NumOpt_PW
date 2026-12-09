clc;
clear;

p_param = 1;

[f16, g16, H16, g16_fd, H16_fd] = ...
    pr16_functions(p_param);

n = 10;
x0 = ones(n, 1);

h_values = [1e-4, 1e-5, 1e-12];

g_exact = g16(x0);
H_exact = H16(x0);

for h = h_values

    g_approx = g16_fd(x0, h);
    H_approx = H16_fd(x0, h);

    g_error = norm(g_exact - g_approx) / ...
              max(norm(g_exact), eps);

    H_error = norm(H_exact - H_approx, 'fro') / ...
              max(norm(H_exact, 'fro'), eps);

    fprintf('\nh = %.0e\n', h);
    fprintf('Gradient error: %.12e\n', g_error);
    fprintf('Hessian error:  %.12e\n', H_error);

end