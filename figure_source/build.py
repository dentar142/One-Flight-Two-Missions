"""Print the two figure templates with the archived example and summary CSV."""
import csv, json, tempfile
from pathlib import Path
import numpy as np
from render import print_page

root=Path(__file__).resolve().parent
data=root.parent/'repro'
out=root.parent/'figures'
out.mkdir(exist_ok=True)
with np.load(data/'examples.npz',allow_pickle=False) as f:
    ex=dict(prior=f['b_powers0'].tolist(), mean=f['b_powers1'].tolist(),
            support=f['b_first'][:30].tolist(), probabilities=f['b_p'][1,0].tolist())
with (data/'results.csv').open(encoding='utf-8') as file:
    rows=list(csv.DictReader(file))
source=dict(online=[],handoff=[],spatial=[],brier=[])
for split in ['Confirmation','Replication']:
    def vals(test,metric,reference):
        row,=[r for r in rows if (r['test'],r['split'],r['metric'],r['reference'])==(test,split,metric,reference)]
        return [float(row[k]) for k in ['reference_value','comparison_value','estimate']]
    ref,predictor,pp=vals('A','weak-link exposure','default')
    gp=vals('A','weak-link exposure','fixed GP')[0]
    source['online'].append(dict(ref=ref,predictor=predictor,pp=pp,gp=gp))
    ref,value,pp=vals('B','weak-link exposure','no handoff')
    source['handoff'].append(dict(cleared=ref,inherited=value,pp=pp))
    source['spatial'].append([vals('C',m,'prior') for m in ['MAE','RMSE']])
    source['brier'].append(vals('A','5-s Brier','default'))
for stem,tag,obj,pdf in [('architecture','EXAMPLE_JSON',ex,'architecture_nature_style'),('results','RESULTS_JSON',source,'results_three_panel')]:
    template=(root/(stem+'.html')).read_text(encoding='utf-8')
    if stem=="architecture":
        for key,slot_values in zip(("VALUE_A","VALUE_B"),ex["probabilities"]):
            template=template.replace(key,format(sum(slot_values),".2f"))
    with tempfile.TemporaryDirectory() as tmp:
        page=Path(tmp)/(stem+'.html')
        page.write_text(template.replace(tag,json.dumps(obj)),encoding='utf-8')
        print_page(page,out/(pdf+'.pdf'),root/'fonts')

# Individual panel files for the three independent plots on page four.
# Match the three LaTeX slots in PDF points. Only the print size changes.
for index,(name,width) in enumerate([('exposure',206.16),('map_error',137.78),('brier',153.20)]):
    template=(root/'results.html').read_text(encoding='utf-8')
    template=template.replace('<body>',f'<body data-panel="{index}">').replace('516pt',f'{width}pt')
    template=template.replace('155.56pt','149.88pt')
    with tempfile.TemporaryDirectory() as tmp:
        page=Path(tmp)/'panel.html'
        page.write_text(template.replace('RESULTS_JSON',json.dumps(source)),encoding='utf-8')
        print_page(page,out/(name+'.pdf'),root/'fonts')
