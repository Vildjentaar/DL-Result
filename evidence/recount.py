"""Recalculate table values from saved aggregate counts, with no third-party dependencies."""
import json
from pathlib import Path

p = Path(__file__).with_name("ablation.json")
data = json.loads(p.read_text(encoding="utf-8"))
def f1(tp,fp,fn):
    return 2*tp/(2*tp+fp+fn)
print("Condition             Root acc.    F1@0.5    F1 calibrated")
for name,r in data["results"].items():
    c=r["counts"]
    assert c["n_slots"]==r["proxy_chord_slots"]==11509
    vals=(c["roots_correct"]/c["n_slots"],f1(**c["fixed"]),f1(**c["calibrated"]))
    for value,field in zip(vals,("root_accuracy","groove_micro_f1","groove_calibrated_f1")):
        assert abs(value-r[field]) < 1e-6, (name,field,value,r[field])
    print(f"{name:20}  {vals[0]:.4f}       {vals[1]:.4f}    {vals[2]:.4f}")
