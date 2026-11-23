"""Check stored execution, outputs and required final metrics."""
from pathlib import Path
import json
import nbformat
import pandas as pd
ROOT=Path(__file__).resolve().parent.parent
reports=[]
paths=sorted(ROOT.glob('lab_*.ipynb'))
assert len(paths)==6
for path in paths:
    nb=nbformat.read(path,4)
    nbformat.validate(nb)
    code=[c for c in nb.cells if c.cell_type=='code']
    assert all(c.execution_count is not None for c in code),path.name
    assert [c.execution_count for c in code]==list(range(1,len(code)+1)),path.name
    errors=[o for c in code for o in c.outputs if o.output_type=='error']
    assert not errors,(path.name,errors)
    plots=sum('image/png' in o.get('data',{}) for c in code for o in c.outputs)
    tables=sum('text/html' in o.get('data',{}) for c in code for o in c.outputs)
    assert plots>0 and tables>0,(path.name,plots,tables)
    reports.append({'notebook':path.name,'code_cells':len(code),'plots':plots,'tables':tables,'errors':len(errors)})
cnn=pd.read_csv(ROOT/'artifacts'/'lab05_metrics.csv')
assert cnn['ROC-AUC'].iloc[0]>.6
experiments=pd.read_csv(ROOT/'artifacts'/'lab04_experiments.csv')
assert len(experiments)==27
assert experiments.groupby(['Оптимизатор','Dropout']).size().eq(3).all()
forecast=pd.read_csv(ROOT/'artifacts'/'lab06_predictions.csv',parse_dates=['date'])
assert forecast.date.is_unique and forecast.date.is_monotonic_increasing
assert not forecast.isna().any().any()
result={'status':'passed','notebooks':reports,'cnn_roc_auc':float(cnn['ROC-AUC'].iloc[0]),'optimizer_experiments':len(experiments),'forecast_rows':len(forecast)}
(ROOT/'artifacts'/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False,indent=2))
