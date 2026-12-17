function [f_handle, grad_handle, hess_handle, grad_fd_handle, hess_fd_handle] = pr14_functions()
%PR14_FUNCTIONS Problem 14 with zero boundary values x_0 = x_{n+1} = 0.
%   [f,g,H,gFD,HFD] = pr14_functions()
%   Use f(x), g(x), H(x), gFD(x,h), HFD(x,h) with scalar step h.
%   FD uses parfor for multiple blocks with Parallel Computing Toolbox.
%   Small inputs and installations without the toolbox run serially.
%   For repeated calls, start a pool before timing the solvers.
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

function sums = local_sums(shifted, x, left, right, cubic, b, c)
    % Entry i changes only x_i. Collect D_{i-1}, D_i and D_{i+1}
    % in global index order.
    center = (2*shifted - left - right + b*(shifted+c).^3).^2;
    prev = (2*x(1:end-1) - left(1:end-1) - shifted(2:end) ...
            + cubic(1:end-1)).^2;
    next = (2*x(2:end) - shifted(1:end-1) - right(2:end) ...
            + cubic(2:end)).^2;
    sums = [0; prev] + center + [next; 0];
end

function result = B(n)
    result = 1 / (2 * (n + 1)^2);
end


%% function C
function result = C(i, n)
    result = i / (n + 1) + 1;
end


function g = grad_f_x_fd(arr, h)
    g = fd_blocks(arr, h, false);
end

function H = hess_f_x_fd(arr, h)

    bands = fd_blocks(arr, h, true);
    n = size(bands, 1);
    i = (1:n-1)';
    j = (1:n-2)';
    U = sparse([i; j], [i+1; j+2], [bands(i,2); bands(j,3)], n, n);
    H = spdiags(bands(:,1), 0, n, n) + U + U.';
end

function out = fd_blocks(arr, h, wantH)
    validateattributes(h, {'numeric'}, {'scalar','real','finite','positive'});
    x = arr(:);
    n = numel(x);
    blockSize = 4096;
    count = ceil(n/blockSize);
    if count <= 1 || ~license('test','Distrib_Computing_Toolbox') ...
            || isempty(ver('parallel'))
        out = fd_block(x, 1, n, n, h, wantH);
        return
    end

    % Each block owns [lo,hi]. The two extra entries on each side
    % are read-only neighbors. Only global endpoints use zero padding.
    chunks = cell(count,1);
    parts = cell(count,1);
    for t = 1:count
        lo = (t-1)*blockSize + 1;
        hi = min(t*blockSize,n);
        chunks{t} = x(max(1,lo-2):min(n,hi+2));
    end
    parfor t = 1:count
        first = (t-1)*blockSize + 1;
        last = min(t*blockSize,n);
        parts{t} = fd_block(chunks{t}, first, last, n, h, wantH);
    end
    out = vertcat(parts{:});
end

function out = fd_block(x, lo, hi, n, h, wantH)
    start = max(1,lo-2);
    idx = (start:start+numel(x)-1)';
    owned = (lo:hi)' - start + 1;

    % C uses the global term index, including for neighboring terms.
    c = C(idx,n);
    b = B(n);
    left = [0; x(1:end-1)];
    right = [x(2:end); 0];
    cubic = b*(x+c).^3;
    plus = local_sums(x+h, x, left, right, cubic, b, c);
    minus = local_sums(x-h, x, left, right, cubic, b, c);
    if ~wantH
        out = (plus(owned)-minus(owned))/(4*h);
        return
    end

    base = local_sums(x, x, left, right, cubic, b, c);
    out = zeros(numel(owned),3);
    out(:,1) = (plus(owned)-2*base(owned)+minus(owned))/(2*h^2);

    % Only the smaller global index owns a mixed pair. For (i,i+1)
    % perturb center/right of D_i and left/center of D_{i+1}.
    rows = idx(owned) < n;
    q = owned(rows);
    out(rows,2) = (delta(q, 0,1,x,left,right,c,b,h) ...
                 + delta(q+1,-1,0,x,left,right,c,b,h))/(2*h^2);

    % For (i,i+2), only D_{i+1} depends on both variables.
    rows = idx(owned) <= n-2;
    q = owned(rows);
    out(rows,3) = delta(q+1,-1,1,x,left,right,c,b,h)/(2*h^2);
end

function value = delta(k, a, d, x, left, right, c, b, h)
    % Offsets -1,0,+1 select left, center, right of each term k.
    % All four evaluations start from the same unmodified triples.
    u = x(k);
    y = left(k);
    z = right(k);
    ck = c(k);
    D = @(s,t) (2*(u+s*(a==0)+t*(d==0)) ...
        - (y+s*(a==-1)+t*(d==-1)) - (z+s*(a==1)+t*(d==1)) ...
        + b*(u+s*(a==0)+t*(d==0)+ck).^3).^2;
    value = D(h,h) - D(h,0) - D(0,h) + D(0,0);
end
