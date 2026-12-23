from pathlib import Path
from collections import Counter,defaultdict
import ast,hashlib,json,sys,shutil
root=Path(__file__).parent
phase=sys.argv[1]
counts=defaultdict(Counter)
rows={}
for origin in "src tests scripts experiments examples external_tools reports/foundation_spatial_accuracy_20261123/plot_sources".split():
 for p in sorted(Path(origin).rglob('*')):
    if p.suffix not in {'.py','.sh','.ps1','.java'}: continue
    s=p.read_text(encoding='utf-8-sig')
    if phase=='before':
        dest=root/'before'/p
        dest.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(p,dest)
    a=p.parts
    group=a[0]
    if group=='src': group+='/' + (a[2] if len(a)>3 else 'entry')
    if group=='tests': group+='/' + (a[2] if a[1]=='unit' else 'integration' if a[1]=='integration' else 'support')
    if group=='experiments': group+='/'+a[1]
    if group=='scripts' and p.name in ['test_matrix.sh','test_matrix.ps1','setup_cuda_env.ps1','compare_selected_models.py','generate_benchmarkrun_ext0520_configs.py','run_benchmarkrun_ext0520.py']: group+='/tools'
    omit=set()
    if p.suffix=='.py':
        tree=ast.parse(s)
        for node in ast.walk(tree):
            if isinstance(node,ast.Expr) and isinstance(node.value,ast.Constant) and isinstance(node.value.value,str):
                omit.update(range(node.lineno,node.end_lineno+1))
    lines=s.splitlines()
    code=sum(bool(l.strip()) and not l.lstrip().startswith(('#','//','/*')) and i not in omit for i,l in enumerate(lines,1))
    row=dict(files=1,physical=len(lines),code=code)
    counts[group].update(row)
    rows[p.as_posix()]={**row,'group':group,'sha':hashlib.sha256(p.read_bytes()).hexdigest()}
for k in list(counts):
    counts[k.split('/')[0]+' *'].update(counts[k])
    counts['total'].update(counts[k])
for k,v in sorted(counts.items()): print('%-23s %4d %7d %7d'%(k,*v.values()))
(root/(phase+'.json')).write_text(json.dumps(rows,indent=2))
(root/(phase+'-totals.json')).write_text(json.dumps(counts,indent=2))
