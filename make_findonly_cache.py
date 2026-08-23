src = 'scripts/40_build_cache.py'
dst = 'scripts/40b_build_cache_findonly.py'
s = open(src, encoding='utf-8').read()

old = """    tcX = l2norm(np.concatenate([tcF, tcC], axis=1))
    vcX = l2norm(np.concatenate([vcF, vcC], axis=1))"""
new = """    # FINDING-ONLY retrieval - matches the container exactly (no CT-FM,
    # because CT-FM features cannot be computed inside the container).
    tcX = tcF
    vcX = vcF"""
assert old in s, 'fusion lines not found'
s = s.replace(old, new, 1)
open(dst, 'w', encoding='utf-8').write(s)
import ast; ast.parse(s)
print('created', dst)
print('finding-only:', 'tcX = tcF' in s)
print('fusion removed:', 'concatenate([tcF, tcC]' not in s)