[f16, g16, H16] = pr16_functions(1);

n = 10;
x0 = randn(n, 1);

H = H16(x0);

disp(full(H));

d = randn(n, 1);
d = d/norm(d);

h = 1e-5;

Hd_exact = H*d;
Hd_approx = (g16(x0+h*d) - g16(x0-h*d))/(2*h);

relative_error = norm(Hd_exact-Hd_approx) / ...
                 max(norm(Hd_exact), eps);

fprintf('Relative error: %.12e\n', relative_error);