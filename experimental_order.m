function [rate, pseq] = experimental_order(sseq, converged)
% ACOC based on successive accepted step norms.
% p_k = log(s_k/s_{k-1}) / log(s_{k-1}/s_{k-2}).
% Report the median of usable estimates from the final five outer steps.
% NaN denotes a failed run or an insufficient/noncontracting tail.

    if nargin < 2
        converged = true;
    end
    s = sseq(:);
    pseq = NaN(size(s));
    rate = NaN;

    for k = 3:numel(s)
        a = s(k-2:k);
        if any(~isfinite(a)) || any(a <= 0)
            continue;
        end
        % Subtract logs instead of forming ratios (avoid overflow).
        L = diff(log(a));
        % A contracting triple and a non-negligible denominator are
        % necessary for a useful local order estimate.
        if L(1) < -1e-3 && L(2) < 0
            pseq(k) = L(2)/L(1);
        end
    end

    if ~converged || numel(s) < 3
        return;
    end
    tail = pseq(max(3,numel(s)-4):end);
    tail = tail(isfinite(tail) & tail > 0);
    if ~isempty(tail)
        rate = median(tail);
    end
end
