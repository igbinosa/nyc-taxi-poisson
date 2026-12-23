# Inlines the result CSVs into template.html -> public/index.html
import csv, json, pathlib
here = pathlib.Path(__file__).parent
out_dir = here.parent / "data" / "output"
def load(p):
    rows = list(csv.DictReader(open(p)))
    for r in rows:
        for k, v in r.items():
            try: r[k] = float(v) if k not in ("panel",) else v
            except ValueError: pass
    return rows
data = {
    "results": load(out_dir / "poisson_results.csv"),
    "cv": load(out_dir / "poisson_cv.csv"),
    "boroughs": load(here / "borough_2024.csv"),
    "panel": load(here / "panel_shape.csv"),
}
assert len(data["boroughs"]) == 12 and len(data["results"]) == 2
html = (here / "template.html").read_text().replace("__DATA__", json.dumps(data))
(here / "public").mkdir(exist_ok=True)
(here / "public" / "index.html").write_text(html)
print("ok", len(html))
