"""Rebuild both figures from the published replay data."""
import argparse, csv, json, tempfile
from pathlib import Path
from overview import overview
from render import print_page

root=Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, default=root.parent/'runs'/'figures',
                    help='Output directory (default: runs/figures at repository root)')
out = parser.parse_args().output.resolve()
out.mkdir(parents=True, exist_ok=True)
overview(out)
data=root.parent/'repro'
with (data/'results.csv').open(encoding='utf-8') as file:
    rows=list(csv.DictReader(file))
source=dict(online=[],handoff=[],spatial=[],brier=[])
for split in ['Confirmation','Replication']:
    def vals(test,metric,reference):
        row,=[r for r in rows if (r['test'],r['split'],r['metric'],r['reference'])==(test,split,metric,reference)]
        ref,cmp,diff=[float(row[k]) for k in ['reference_value','comparison_value','estimate']]
        signed=ref-cmp if row['contrast']=='reference-comparison' else cmp-ref
        if row['estimate_unit']=='pp':
            signed*=100
        assert abs(signed-diff)<1.5e-6,(test,metric,split,signed,diff)
        return ref,cmp,diff
    ref,predictor,pp=vals('A','weak-link exposure','default')
    gp=vals('A','weak-link exposure','fixed GP')[0]
    source['online'].append(dict(ref=ref,predictor=predictor,pp=pp,gp=gp))
    ref,value,pp=vals('B','weak-link exposure','no handoff')
    source['handoff'].append(dict(cleared=ref,inherited=value,pp=pp))
    source['spatial'].append([vals('C',m,'prior') for m in ['MAE','RMSE']])
    source['brier'].append(vals('A','5-s Brier','default'))
# Use the same template for the full results graphic and the three paper panels.
template = (root/'results.html').read_text(encoding='utf-8')
template = template.replace('RESULTS_JSON', json.dumps(source))
panels = [('exposure', 206.16), ('map_error', 137.78), ('brier', 153.20)]
with tempfile.TemporaryDirectory() as tmp:
    page = Path(tmp)/'results.html'
    page.write_text(template, encoding='utf-8')
    print_page(page, out/'results_three_panel.pdf', root/'fonts')
    for index, (name, width) in enumerate(panels):
        # Match the three LaTeX slots in PDF points. Only the print size changes.
        panel = template.replace('<body>', f'<body data-panel="{index}">')
        panel = panel.replace('516pt', f'{width}pt').replace('155.56pt', '149.88pt')
        page.write_text(panel, encoding='utf-8')
        print_page(page, out/(name+'.pdf'), root/'fonts')
