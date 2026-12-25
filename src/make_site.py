"""Build docs/index.html: the project story page. Called by make_docs.py.

One self-contained file: inline CSS and inline SVG charts, no scripts and no external resources.
Every figure comes from app_data/summary.json (the main-case table comes from the same app_logic the app uses).
"""
from html import escape
from pathlib import Path

import app_logic as logic
import svg_charts as charts
from doc_helpers import classify, main_cell, n2, p2, rng, signed, whole

AUTHOR = "Yashashree Bedmutha"
REPO = "https://github.com/yashhashhrrreee/sms-uplift-targeting"
PAGE = "https://yashhashhrrreee.github.io/sms-uplift-targeting/"
LINKEDIN = "https://www.linkedin.com/in/yashhashhrrreee"
WEBSITE = "https://yashashreebedmutha.com"
CSS = (Path(__file__).resolve().parent / "site_style.css").read_text(encoding="utf-8")


def table(headers, rows, numeric_from=1, cls=""):
    num = lambda i: ' class="num"' if i >= numeric_from else ""
    head = "".join(f'<th scope="col"{num(i)}>{escape(h)}</th>' for i, h in enumerate(headers))
    body = "".join("<tr>" + "".join(f"<td{num(i)}>{escape(str(c))}</td>" for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="scroll"><table{f" class={chr(34)}{cls}{chr(34)}" if cls else ""}><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def figure(svg, caption, headers, rows):
    return (f'<figure>{svg}<figcaption>{caption}</figcaption>'
            f'<details><summary>Show the numbers</summary>{table(headers, rows)}</details></figure>')


def build_page(S):
    M = S["selected_model"]
    s2, s3, s4, s5, facts, prof = S["step2"], S["step3"], S["step4"], S["step5"], S["data_facts"], S["profile"]
    out = logic.evaluate(S, s3["main_cost"], s3["main_profit"], S["list_size"], S["budget"])
    rows = out["rows"]
    share = int(round(100 * out["share_used"]))
    main = main_cell(S)
    paired = main[M]["minus_everyone"]
    cost, profit, be = s3["main_cost"], n2(s3["main_profit"]), p2(s3["break_even_lift"])
    lift_pts, lo_pts, hi_pts = p2(s3["lift"]), p2(s3["ci_low"]), p2(s3["ci_high"])
    cal = s5["calibration"]
    top = s5["lift_in_top"]

    # ------------------------------------------------------------------ charts
    evidence = figure(
        charts.two_bars("Did not get the text", 100 * s3["rate_control"], "Got the text", 100 * s3["rate_treated"], "%",
                        f"+{lift_pts} points", "Purchase rate with and without the text",
                        f"Bar chart from zero. {p2(s3['rate_control'])}% of customers without the text bought, and {p2(s3['rate_treated'])}% of customers with it."),
        f"The gain is {lift_pts} percentage points (95% range {lo_pts} to {hi_pts}; the true gain very likely lies inside it).",
        ["Group", "Customers", "Bought", "Purchase rate (%)"],
        [["Got the text", whole(s3["n_treated"]), whole(s3["purchasers_treated"]), p2(s3["rate_treated"])],
         ["Did not get the text", whole(s3["n_control"]), whole(s3["purchasers_control"]), p2(s3["rate_control"])]])

    tension = figure(
        charts.interval_vs_line(100 * s3["lift"], 100 * s3["ci_low"], 100 * s3["ci_high"], 100 * s3["break_even_lift"],
                                f"Measured gain {lift_pts}", f"Break-even {be}", "percentage points",
                                "Measured gain against the break-even gain",
                                f"The measured gain is {lift_pts} points with a 95% range of {lo_pts} to {hi_pts}. The break-even gain, {be} points, lies inside that range."),
        f"The measured gain with its 95% range, against the gain a text needs to pay for itself (assumed costs).",
        ["Quantity", "Percentage points"],
        [["Measured gain", lift_pts], ["95% range, low", lo_pts], ["95% range, high", hi_pts], ["Break-even gain (assumed costs)", be]])

    def item(label, key, cls, with_range=True):
        r = rows[key]
        return (label, f"{signed(r['net_per_client'])} ({n2(r['net_lo'])} to {n2(r['net_hi'])})" if with_range else "0.00",
                r["net_per_client"], r["net_lo"] if with_range else None, r["net_hi"] if with_range else None, cls)

    items = [item(f"Text the top {share}% (model)", "model", "fill-main"),
             item("Text everyone", "everyone", "fill-base"),
             item(f"Text a random {share}%", "random", "fill-base"),
             item(f"Top {share}% by recent spending", "spenders_same", "fill-alt"),
             item("Text no one", "no_one", "fill-base", with_range=False)]
    solution = figure(
        charts.range_bars(items, "net rubles per customer, 95% range",
                          "Net profit per customer for five options",
                          "Horizontal bars from zero with 95% ranges. " + " ".join(f"{i[0]}: {i[1]}." for i in items)),
        f"Net rubles per customer on {whole(s5['n_test'])} held-out customers (lines: 95% range). The top {share}% beat texting everyone by "
        f"{signed(paired['est'])} (95% range {n2(paired['lo'])} to {n2(paired['hi'])}). Big spenders are shown at the same {share}%; on training data no share of them paid, so that rule would text no one.",
        ["Option", "Net rubles per customer", "95% range low", "95% range high"],
        [[i[0], n2(i[2]), "" if i[3] is None else n2(i[3]), "" if i[4] is None else n2(i[4])] for i in items])

    keys = ["10", "25", "50", "100"]
    names = [f"Top {k}%" if k != "100" else "Everyone" for k in keys]
    triples = lambda who: [(100 * top[who][k]["est"], 100 * top[who][k]["lo"], 100 * top[who][k]["hi"]) for k in keys]
    why_chart = figure(
        charts.grouped_bars(names, [("Model's picks", "fill-main", triples(M)), ("Highest recent spenders", "fill-alt", triples("recent_big_spenders"))],
                            "extra purchases per 100 customers texted",
                            "Extra purchases caused by the text, by share texted",
                            "Grouped bars from zero. " + " ".join(f"{n}: model {n2(100 * top[M][k]['est'])}, recent big spenders {n2(100 * top['recent_big_spenders'][k]['est'])}." for n, k in zip(names, keys))),
        "How much more often customers bought because of the text: the model's picks (blue) against the highest recent spenders (orange). Lines: 95% range.",
        ["Share texted", "Model's picks (points)", "Highest recent spenders (points)"],
        [[n, n2(100 * top[M][k]["est"]), n2(100 * top["recent_big_spenders"][k]["est"])] for n, k in zip(names, keys)])

    t, r_ = prof["top_median"], prof["rest_median"]
    profile_rows = [("Age (years)", whole(t["age"]), whole(r_["age"])),
                    ("Receipts", whole(t["frequency"]), whole(r_["frequency"])),
                    ("Total spend", whole(t["monetary"]), whole(r_["monetary"])),
                    ("Spend, last 30 days", whole(t["spend_last_30d"]), whole(r_["spend_last_30d"])),
                    ("Receipts using loyalty points", f"{100 * t['share_receipts_with_points_spent']:.0f}%", f"{100 * r_['share_receipts_with_points_spent']:.0f}%"),
                    ("Days since last purchase", whole(t["recency_days"]), whole(r_["recency_days"])),
                    ("Days in the programme", whole(t["tenure_days"]), whole(r_["tenure_days"]))]
    profile = table(["Median customer", f"Model's top {share}%", "Everyone else"], profile_rows, cls="profile")

    # ------------------------------------------------------------------ the 12-case grid
    profits = sorted({c["profit"] for c in S["cells"]})
    costs = sorted({c["cost"] for c in S["cells"]})
    cell_text = {"none": ("stop", "Don't text", "nothing paid"),
                 "top_beats": ("win", "Top {s}%", "beats everyone"),
                 "everyone": ("tie", "Everyone", "pays"),
                 "top_pays_tie": ("tie", "Top {s}%", "pays, not better"),
                 "stop_loses_less": ("stop", "Don't roll out", "not shown to pay"),
                 "stop": ("stop", "Don't roll out", "not shown to pay")}
    head = "<tr><th scope=\"col\">Cost</th>" + "".join(f'<th scope="col">Profit {n2(p)} per extra purchase</th>' for p in profits) + "</tr>"
    body = ""
    grid_rows = []
    for c in costs:
        body += f'<tr><th scope="row">{c:g} {"ruble" if c == 1 else "rubles"} per text</th>'
        for p in profits:
            cell = [x for x in S["cells"] if x["cost"] == c and abs(x["profit"] - p) < 1e-9][0]
            e = S["reference"][cell["key"]]
            kind, s = classify(e, M)
            cls, big, small = cell_text[kind]
            body += (f'<td class="{cls}" data-label="Profit {n2(p)} per extra purchase"><b>{big.format(s=s)}</b><span>{small.format(s=s)}</span><br>'
                     f'<span>net {signed(e[M]["net"]["est"])}</span></td>')
            grid_rows.append([f"{c:g}", n2(p), big.format(s=s), signed(e[M]["net"]["est"]), rng(e[M]["net"]), signed(e["everyone"]["est"])])
        body += "</tr>"
    grid = (f'<div class="scroll"><table class="grid-table"><thead>{head}</thead><tbody>{body}</tbody></table></div>'
            f'<ul class="key"><li><i style="border-color:var(--c1)"></i>Targeting shown to beat texting everyone</li>'
            f'<li><i style="border-color:var(--grey)"></i>Pays, but not shown better than texting everyone</li>'
            f'<li><i style="border-color:var(--c2)"></i>Not shown to pay: do not roll out</li></ul>'
            + '<details><summary>Show the numbers</summary>'
            + table(["Cost per text", "Profit per extra purchase", "Share texted", "Net per customer", "95% range", "Texting everyone"], grid_rows, numeric_from=3)
            + '</details>')

    # ------------------------------------------------------------------ page text
    n_features = s2["n_features_compared"]
    steps = [
        ("Features in SQL.", f"{whole(facts['n_purchase_lines'])} purchase lines, DuckDB."),
        ("Data checks.", "Duplicates, gaps, odd values, group balance."),
        ("A/B test.", "Gain, 95% range, break-even."),
        ("Stress test.", "Biased a copy of the data, tried to undo it. Partly worked."),
        ("Uplift models.", "Logistic regression and gradient boosting, one held-out test."),
        ("App and recommendation.", "Streamlit, with tests throughout."),
    ]
    step_html = "".join(f"<li><b>{escape(a)}</b> {escape(b)}</li>" for a, b in steps)

    desc = (f"A retailer's SMS experiment on {whole(s3['n_total'])} customers: did the text work, and who is worth texting? "
            f"A data science case study by {AUTHOR}.")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Who Gets the Text</title>
<meta name="description" content="{escape(desc)}">
<meta property="og:title" content="Who should get the text?">
<meta property="og:description" content="{escape(desc)}">
<meta property="og:type" content="website">
<meta property="og:url" content="{PAGE}">
<link rel="canonical" href="{PAGE}">
<style>
{CSS}</style>
</head>
<body>
<main>
<header>
<h1>Who should get the text?</h1>
<p class="byline">By {AUTHOR}</p>
<p class="sub">A retailer's SMS experiment on {whole(s3['n_total'])} customers: did the text work, and who is it worth sending to?</p>
<div class="short">
<h2>The short version</h2>
<ul>
<li>The text worked: {p2(s3['rate_treated'])}% of customers who got it bought, against {p2(s3['rate_control'])}% of those who did not.</li>
<li>In my main assumed case ({cost:g} rubles per text, about {profit} rubles profit per extra purchase), it is uncertain whether texting everyone pays.</li>
<li>Texting only the top {share}%, picked by a model, earned about {n2(rows['model']['net_per_client'])} rubles per customer on customers the model had never seen.</li>
</ul>
<p class="assumed">All costs and profits on this page are my assumptions, not the retailer's real figures, and money is in assumed rubles.</p>
</div>
</header>

<section aria-labelledby="hook">
<h2 id="hook">Texting every customer costs money. It may not pay.</h2>
<p>Each text has a price, and many customers buy anyway: {p2(s3['rate_control'])}% of those who were not texted still bought. So the useful question is "who is it worth texting?"</p>
<p class="big">{cost:g} rubles<small>per text (an assumption)</small></p>
</section>

<section aria-labelledby="question">
<h2 id="question">Did the text work, and who should get it?</h2>
<p>Two questions. First: did the text change what customers did? Second: if every text costs money, which customers should get one?</p>
</section>

<section aria-labelledby="evidence">
<h2 id="evidence">Yes. Customers who got the text bought more often.</h2>
<p>The data is an <em>uplift experiment</em>: each customer has a <em>treatment flag</em> saying whether they were assigned the text, and we see whether they bought afterwards. Before the text the two groups look alike ({whole(s2['n_control'])} and {whole(s2['n_treated'])} customers; across {n_features} features the largest difference is {100 * s2['max_abs_smd']:.2f}% of a typical spread). That is consistent with random assignment (a check, not proof), so the gap afterwards is best read as the effect of the text.</p>
{evidence}
</section>

<section aria-labelledby="tension">
<h2 id="tension">But the gain is about the size of the cost, so it is uncertain whether texting everyone pays.</h2>
<p>To cover its cost, a text must lift purchases by {be} points: {cost:g} rubles per text divided by about {profit} rubles profit per extra purchase (both assumed). The measured gain is {lift_pts} points, and its 95% range ({lo_pts} to {hi_pts}) includes {be}. So I cannot say whether texting everyone pays.</p>
{tension}
</section>

<section aria-labelledby="solution">
<h2 id="solution">Texting only the top {share}% earned about {n2(rows['model']['net_per_client'])} rubles per customer. Texting everyone did not clearly pay.</h2>
<p>A model scores each customer's <em>uplift</em>: how much more likely they are to buy because of the text. I text the highest scores first. I chose the {share}% on training data, then checked it on {whole(s5['n_test'])} customers the model had never seen.</p>
{solution}
</section>

<section aria-labelledby="why">
<h2 id="why">The customers who respond most are not the big spenders.</h2>
<p>In the model's top 10%, the text raised purchases by {n2(100 * top[M]['10']['est'])} points; in the 10% with the highest recent spending, by {n2(100 * top['recent_big_spenders']['10']['est'])}. Big recent spenders tend to buy anyway.</p>
{why_chart}
<h3>Who is in the model's top {share}%? (description only)</h3>
{profile}
<p class="assumed">Medians for {whole(prof['n_top'])} and {whole(prof['n_rest'])} test customers; spend in assumed rubles. This describes who the model picks. I did not test why they respond more, so I make no claim about the cause.</p>
</section>

<section aria-labelledby="depends">
<h2 id="depends">The right answer changes with what a text costs.</h2>
<p>I checked {len(S['cells'])} combinations of cost per text and profit per extra purchase (net rubles per customer shown; 95% ranges are under "Show the numbers"). Targeting helps in some, makes no clear difference in others, and in some nothing is shown to pay.</p>
{grid}
</section>

<section aria-labelledby="before">
<h2 id="before">Before anyone acts on this</h2>
<div class="cards">
<div class="card"><h3>What I'd do next</h3><ul>
<li>Run a pilot with the retailer's real costs and margins.</li>
<li>Check lapsed customers, who are not in this data.</li></ul></div>
<div class="card"><h3>What is assumed</h3><ul>
<li>Cost, profit per extra purchase, and rubles as the currency.</li>
<li>An extra purchase is worth one average receipt.</li>
<li>Your list resembles these customers (all bought in roughly the last three weeks).</li>
<li>Purchases in the data came before the text (no date to check).</li></ul></div>
<div class="card"><h3>What didn't work</h3><ul>
<li>My reweighting stress test only partly worked: off by {n2(100 * s4['primary_mean_abs_error'])} points on average ({n2(100 * s4['naive_mean_abs_error'])} without it), and it met {s4['rules_passed_of_recovery']} of 4 accuracy rules set in advance.</li>
<li>The model ranks well, but its predicted sizes are too spread out (calibration slope {n2(cal['slope'])}; 1 would be right).</li>
<li>A more complex model ranked no better than plain logistic regression.</li>
<li>The test set was not entirely fresh: I had measured the average effect on all customers first.</li></ul></div>
</div>
</section>

<section aria-labelledby="built">
<h2 id="built">Built in six steps.</h2>
<ol class="steps">{step_html}</ol>
<p class="tools">Tools: Python, SQL, DuckDB, pandas, SciPy, statsmodels, scikit-learn, Streamlit, pytest.</p>
</section>

<footer>
<p><b>{AUTHOR}</b></p>
<p>Code, notebooks, tests and the planning app are in the repository.</p>
<ul class="links">
<li><a href="{REPO}">GitHub repository</a></li>
<li><a href="{LINKEDIN}">LinkedIn</a></li>
<li><a href="{WEBSITE}">yashashreebedmutha.com</a></li>
</ul>
</footer>
</main>
</body>
</html>
"""
