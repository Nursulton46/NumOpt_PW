% Run once from the directory containing fr_cg.m, pr_cg.m, tnm.m.
% Adds a sixth output with accepted outer-step norms, preserving all
% existing solver settings and algorithms. Original files are backed up.
% All three source patterns are checked before any file is changed.

names = {'fr_cg.m','pr_cg.m','tnm.m'};
updated = cell(size(names));
original = cell(size(names));
changed = false(size(names));

for ii = 1:numel(names)
    name = names{ii};
    assert(isfile(name), 'Missing solver: %s', name);
    src = fileread(name);
    original{ii} = src;
    % Handle Windows and Unix line endings uniformly.
    src = strrep(src, sprintf('\r\n'), sprintf('\n'));
    if ~isempty(regexp(src, 'function\s*\[x,\s*p,\s*k,\s*xseq,\s*flag,\s*sseq\]', 'once'))
        assert(contains(src,'sseq(k+1) = norm(x_next - x);') && ...
               contains(src,'sseq = sseq(1:k);'), ...
               'Existing sseq implementation in %s needs manual review.', name);
        updated{ii} = src;
        continue;
    end
    pat = 'function\s*\[x,\s*p,\s*k,\s*xseq,\s*flag\]';
    assert(numel(regexp(src,pat)) == 1, ...
        'Unexpected solver signature: %s. Apply the edits manually.', name);
    src = regexprep(src,pat,'function [x, p, k, xseq, flag, sseq]','once');

    pat = '(?m)^([ \t]*)k = 0;[ \t]*$';
    assert(numel(regexp(src,pat)) == 1, 'Cannot locate k initialization in %s.', name);
    src = regexprep(src,pat, sprintf('$1k = 0;\n$1sseq = zeros(kmax,1);'),'once');

    % The first occurrence is the accepted outer update. Other occurrences
    % can be trial points inside the local backtracking function.
    pat = '(?m)^([ \t]*)x_next = x \+ alpha\*p;[ \t]*$';
    assert(~isempty(regexp(src,pat,'once')), 'Cannot locate outer update in %s.', name);
    src = regexprep(src,pat, sprintf('$1x_next = x + alpha*p;\n$1sseq(k+1) = norm(x_next - x);'),'once');

    pat = '(?m)^([ \t]*)if norm\(g\) <= tolerance[ \t]*$';
    assert(numel(regexp(src,pat)) == 1, 'Cannot locate final stop check in %s.', name);
    src = regexprep(src,pat,sprintf('$1sseq = sseq(1:k);\n\n$1if norm(g) <= tolerance'),'once');

    assert(~isfile([name '.bak']), 'Backup already exists: %s.bak. Resolve before patching.', name);
    changed(ii) = true;
    updated{ii} = src;
end

for ii = find(changed)
    name = names{ii};
    copyfile(name,[name '.bak']);
    fid = fopen(name,'w');
    assert(fid >= 0, 'Cannot write %s.', name);
    fwrite(fid,updated{ii},'char');
    fclose(fid);
    fprintf('Updated %s (original saved to %s.bak).\n',name,name);
end
clear functions;
disp('Step tracking is ready.');
