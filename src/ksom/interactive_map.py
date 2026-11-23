import csv
import json
from pathlib import Path


PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>S&amp;P 500 SOM explorer</title>
<style>
body { font: 16px system-ui; color: #172b36; max-width: 70rem; margin: 2rem auto; padding: 0 1rem; }
h1 { margin-bottom: .4rem; }
main { display: grid; grid-template-columns: minmax(0, 480px) minmax(0, 1fr); gap: 2rem; }
#grid { display: grid; grid-template-columns: repeat(12, minmax(0, 1fr)); gap: 3px; }
button { cursor: pointer; }
#grid button { aspect-ratio: 1; min-width: 0; padding: 0; border: 0; border-radius: 3px; }
#grid button[aria-pressed=true] { outline: 3px solid #f09b27; outline-offset: -3px; }
#grid button:focus-visible { box-shadow: 0 0 0 3px #172b36; z-index: 1; }
input { padding: .5rem; max-width: 100%; }
details { border-bottom: 1px solid #ddd; padding: .6rem 0; }
summary { cursor: pointer; }
dl { display: grid; grid-template-columns: auto 1fr; gap: .3rem 1rem; }
dd { margin: 0; }
@media (max-width: 760px) { main { grid-template-columns: minmax(0, 1fr); } }
</style>
<h1>S&amp;P 500 SOM explorer</h1>
<p>November 15, 2026 snapshot. Cell numbers count tickers. Select a cell or search by ticker or name.</p>
<main>
  <section aria-label="12 by 12 map">
    <div id="grid"></div>
    <p>Rows and columns start at zero. Row 0 is at the top.</p>
  </section>
  <section>
    <label for="search">Ticker or company</label>
    <input id="search" type="search" autocomplete="off">
    <h2 id="heading" aria-live="polite"></h2>
    <div id="companies"></div>
  </section>
</main>
<script type="application/json" id="snapshot">__SNAPSHOT__</script>
<script>
const {rows, features} = JSON.parse(document.getElementById('snapshot').textContent);
const grid = document.getElementById('grid');
const search = document.getElementById('search');
const heading = document.getElementById('heading');
const companies = document.getElementById('companies');
const nodes = Array.from({length: 144}, () => []);
for (const ticker of rows) nodes[ticker.row * 12 + ticker.col].push(ticker);
const busiest = Math.max(...nodes.map(node => node.length));
let selected = nodes.findIndex(node => node.length === busiest);

function show() {
  const query = search.value.trim().toLowerCase();
  const matches = query
    ? rows.filter(row => (row.company_id + ' ' + row.name).toLowerCase().includes(query))
    : nodes[selected];
  heading.textContent = query ? matches.length + ' matches'
    : 'Row ' + Math.floor(selected / 12) + ', column ' + selected % 12;
  [...grid.children].forEach((button, i) => button.setAttribute('aria-pressed', !query && i === selected));
  companies.replaceChildren();
  if (!matches.length) companies.textContent = query ? 'No matching tickers.' : 'No tickers at this node.';
  for (const row of matches) {
    const card = document.createElement('details');
    const title = document.createElement('summary');
    title.textContent = row.company_id + ' · ' + row.name;
    const location = document.createElement('p');
    location.textContent = (row.sector || 'Sector unavailable') + ' · Row ' + row.row + ', column ' + row.col;
    const values = document.createElement('dl');
    for (const [i, feature] of features.entries()) {
      const key = document.createElement('dt');
      const value = document.createElement('dd');
      key.textContent = feature.replaceAll('_', ' ');
      value.textContent = row.values[i].toFixed(2);
      values.append(key, value);
    }
    const units = document.createElement('p');
    units.textContent = 'Standardized features';
    card.append(title, location, units, values);
    companies.append(card);
  }
}
nodes.forEach((node, i) => {
  const button = document.createElement('button');
  const lightness = 94 - 43 * node.length / busiest;
  button.style.background = 'hsl(175, 50%, ' + lightness + '%)';
  button.style.color = '#172b36';
  button.textContent = node.length;
  button.setAttribute('aria-label', 'Row ' + Math.floor(i / 12) + ', column ' + i % 12 + ', ' + node.length + ' tickers');
  button.onclick = () => { selected = i; search.value = ''; show(); };
  grid.append(button);
});
search.addEventListener('input', show);
show();
</script>
</html>
"""


def main():
    analysis = Path("output/analysis")
    with Path("data/sp500_X_scaled.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        features = next(reader)[1:]
        values = {ticker: [float(value) for value in row] for ticker, *row in reader}
    with (analysis / "assignments.csv").open(encoding="utf-8", newline="") as stream:
        rows = [{**row, "row": int(row["row"]), "col": int(row["col"]),
                 "values": values[row["company_id"]]} for row in csv.DictReader(stream)]
    snapshot = json.dumps({"features": features, "rows": rows}, allow_nan=False)
    output = analysis / "explorer.html"
    output.write_text(PAGE.replace("__SNAPSHOT__", snapshot.replace("<", "\\u003c")), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
