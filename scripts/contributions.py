"""Draw the GitHub contribution calendar as a dark SVG (GitHub's own dark-theme colours).

Usage: python scripts/contributions.py <username> <output.svg>
Reads the public calendar at https://github.com/users/<username>/contributions.
Private contributions are included only if "Include private contributions on my profile" is on.
"""
import datetime as dt
import html
import re
import sys
import urllib.request

USER, OUT = sys.argv[1], sys.argv[2]

BG, BORDER, TEXT, MUTED = "#0d1117", "#30363d", "#e6edf3", "#7d8590"
LEVELS = ["#161b22", "#0e4429", "#006d32", "#26a641", "#39d353"]
CELL, GAP = 11, 3
STEP = CELL + GAP
LEFT, TOP = 40, 58

req = urllib.request.Request(
    f"https://github.com/users/{USER}/contributions",
    headers={"User-Agent": "profile-readme-contribution-graph"},
)
page = urllib.request.urlopen(req, timeout=30).read().decode("utf-8")

tips = dict(re.findall(r'<tool-tip[^>]*for="([^"]+)"[^>]*>([^<]*)</tool-tip>', page))
days = []
for td in re.findall(r"<td[^>]*ContributionCalendar-day[^>]*>", page):
    attr = dict(re.findall(r'([\w-]+)="([^"]*)"', td))
    row, col = map(int, re.match(r"contribution-day-component-(\d+)-(\d+)", attr["id"]).groups())
    days.append((col, row, attr["data-date"], int(attr["data-level"]), tips.get(attr["id"], "")))
if not days:
    sys.exit("no contribution data found")

total = re.search(r"([\d,]+)\s+contributions?\s+in the last year", page)
total = total.group(1) if total else str(len(days))
weeks = max(c for c, *_ in days) + 1
W = LEFT + weeks * STEP + 16
H = TOP + 7 * STEP + 44

# month labels: where the first day of a week column starts a new month
first_in_col = {}
for col, row, date, *_ in sorted(days):
    first_in_col.setdefault(col, dt.date.fromisoformat(date))
labels, prev = [], None
for col in range(weeks):
    m = first_in_col[col].month
    if m != prev:
        labels.append((col, first_in_col[col].strftime("%b")))
        prev = m
if len(labels) > 1 and labels[1][0] - labels[0][0] < 3:  # partial first month: no room for its label
    labels.pop(0)

font = "-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif"
out = [
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" role="img" '
    f'aria-label="{total} contributions in the last year">',
    f'<rect x=".5" y=".5" width="{W-1}" height="{H-1}" rx="6" fill="{BG}" stroke="{BORDER}"/>',
    f'<g font-family="{font}">',
    f'<text x="{LEFT}" y="26" font-size="14" font-weight="600" fill="{TEXT}">{total} contributions in the last year</text>',
    f'<g font-size="10" fill="{MUTED}">',
]
for col, name in labels:
    out.append(f'<text x="{LEFT + col * STEP}" y="{TOP - 8}">{name}</text>')
for row, name in ((1, "Mon"), (3, "Wed"), (5, "Fri")):
    out.append(f'<text x="{LEFT - 8}" y="{TOP + row * STEP + 9}" text-anchor="end">{name}</text>')
out.append("</g>")
for col, row, date, level, tip in days:
    out.append(
        f'<rect x="{LEFT + col * STEP}" y="{TOP + row * STEP}" width="{CELL}" height="{CELL}" rx="2" '
        f'fill="{LEVELS[level]}" stroke="#1b1f230f"><title>{html.escape(tip or date)}</title></rect>'
    )
lx = W - 16 - 5 * STEP - 30
ly = H - 24
out.append(f'<text x="{lx - 8}" y="{ly + 9}" font-size="10" fill="{MUTED}" text-anchor="end">Less</text>')
for i, c in enumerate(LEVELS):
    out.append(f'<rect x="{lx + i * STEP}" y="{ly}" width="{CELL}" height="{CELL}" rx="2" fill="{c}"/>')
out.append(f'<text x="{lx + 5 * STEP + 2}" y="{ly + 9}" font-size="10" fill="{MUTED}">More</text>')
out.append("</g></svg>")

open(OUT, "w").write("\n".join(out) + "\n")
print(f"wrote {OUT}: {len(days)} days, {total} contributions")
