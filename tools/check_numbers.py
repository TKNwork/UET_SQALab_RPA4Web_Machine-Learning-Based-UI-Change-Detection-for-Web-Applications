"""Check headline numbers against the saved Dataset 1 research records."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re


def load(repo, name):
    return json.loads((repo / "docs" / name).read_text(encoding="utf-8"))


def percent(value):
    return f"{value * 100:.2f}".replace(".", ",")


def ratio(metric):
    return f"{metric['numerator']}/{metric['denominator']}"


def check_tokens(path, expected):
    text = path.read_text(encoding="utf-8").replace("~", " ")
    actual = set(re.findall(r"\d+/\d+|\d+,\d+|\b\d+ (?=cặp)", text))
    expected = set(expected)
    if unexpected := actual - expected:
        raise ValueError(f"{path.name} has unmapped numbers: {sorted(unexpected)}")
    if missing := expected - actual:
        raise ValueError(f"{path.name} is missing expected numbers: {sorted(missing)}")
    print(f"{path.name}: {len(actual)} distinct values checked")


def main(repo, chapters):
    inventory = load(repo, "paper-evidence-summary.json")["geometry_inventory"]["000-500"]
    geometry_pairs, geometry_regions = inventory["pairs"], inventory["geometry_regions"]
    evidence = (repo / "docs/paper-evaluation.md").read_text(encoding="utf-8")
    historical = re.search(r"\*\*(\d+)/(\d+)\*\* ở tập đầu", evidence)
    if historical is None or int(historical[2]) != geometry_regions:
        raise ValueError("Geometry history and inventory disagree")
    geometry_covered = int(historical[1])
    geometry_ratio = f"{geometry_covered}/{geometry_regions}"
    geometry_rate = percent(geometry_covered / geometry_regions)

    cohorts = load(repo, "x11-test-intervals.json")["test_intervals_by_normalized_website"]
    content = cohorts["Content"]["shared_test"]
    regions = cohorts["Regions"]["common_test"]
    pixelmatch = cohorts["Pixelmatch visibility"]["common_test"]
    content_coverage = content["metrics"]["coverage"]
    regions_coverage = regions["metrics"]["coverage"]
    regions_metrics = regions["metrics"]
    if ratio(regions_coverage) != ratio(pixelmatch["metrics"]["coverage"]) or regions["pairs"] != pixelmatch["pairs"]:
        raise ValueError("Visibility comparison no longer shares scope and coverage")

    timing = load(repo, "paper-split-audit.json")["content_timing"]
    reuse = load(repo, "content-reuse-evaluation.json")["summary"]["test"]
    for mode in ("separate", "reuse"):
        metrics = reuse[mode]["metrics"]
        if (metrics["covered"], metrics["regions"], metrics["pairs"]) != (
            content_coverage["numerator"], content_coverage["denominator"], content["pairs"]
        ):
            raise ValueError(f"Content coverage differs for {mode}")
    if timing["shared_test"]["pairs"] != content["pairs"] or reuse["coverage_changed_samples"]:
        raise ValueError("Content timing or reuse comparison differs from paper scope")
    means = [f"{timing['shared_test'][mode]['mean']:.3f}".replace(".", ",") for mode in ("baseline", "reuse")]

    common = [
        geometry_ratio, geometry_rate, f"{geometry_pairs} ",
        ratio(content_coverage), f"{regions['pairs']} ",
        *(percent(regions_metrics[m]["value"]) for m in ("precision", "recall")),
    ]
    content_comparison = load(repo, "pixelmatch-baseline-results.json")["test"]["content"]
    content_f1 = [percent(content_comparison[mode]["f1"]) for mode in ("stored_pipeline", "pixelmatch")]
    check_tokens(chapters / "tom-tat.tex", [*common, *content_f1, f"{timing['all']['pairs']} "])
    check_tokens(chapters / "07-ket-luan.tex", [
        *common, f"{content['pairs']} ", percent(content_coverage["value"]),
        percent(regions_metrics["f1"]["value"]), percent(pixelmatch["metrics"]["f1"]["value"]),
        ratio(regions_coverage), *means, *content_f1,
    ])



def worksheet(text, label):
    """Return the cells of one named table, omitting TeX's typography commands."""
    for table in re.findall(r"\\begin\{table\}.*?\\end\{table\}", text, re.S):
        if rf"\label{{{label}}}" in table:
            table = re.sub(r"\\textbf\{([^{}]*)\}", r"\1", table)
            return [[value.strip().replace(r"\%", "%") for value in line.strip().removesuffix(r"\\").split("&")]
                    for line in table.splitlines() if "&" in line]
    raise ValueError(f"Missing table: {label}")


def expect_cells(chapter, label, expected):
    rows = worksheet(chapter, label)
    for row in expected:
        if row not in rows:
            raise ValueError(f"{label}: missing validated row {row}")
    print(f"{label}: {len(expected)} rows verified")


def metric_columns(row):
    return [percent(row[m]["value"])+"%" for m in ("coverage", "precision", "recall", "f1")]


def grouped(n):
    return f"{n:,}".replace(",", ".")


def audit_tables(repo, chapters):
    chapter = (chapters/"05-thuc-nghiem.tex").read_text(encoding="utf-8")
    appendix=(chapters/"appendix-assignment-config.tex").read_text(encoding="utf-8")
    records=load(repo,"x11-test-intervals.json")
    common=records["test_intervals_by_normalized_website"]
    metrics=("coverage","precision","recall","f1")
    historical=re.search(r"\*\*(\d+)/(\d+)\*\* ở tập đầu",(repo/"docs/paper-evaluation.md").read_text(encoding="utf-8"))
    n,d=map(int,historical.groups())
    pairs=load(repo,"geometry-cohort-statistics.json")["cohorts"]["000-500"]["summary"]["pairs"]
    expect_cells(chapter,"tab:geometry-historical",
                 [[r"edges8 và union\_support",str(pairs),str(d),str(n),percent(n/d)+"%"]])

    original=[]
    new=[]
    for name in ("Baseline","Image V2","Regions","Pixelmatch"):
        key=name if name!="Pixelmatch" else "Pixelmatch visibility"
        saved=common[key]["common_test"]["metrics"]
        new.append([name,grouped(saved["precision"]["denominator"]),*metric_columns(saved)])
        if name!="Pixelmatch":
            saved=records["results"][name]["metrics"]
            coverage,*other=metric_columns(saved)
            original.append([name,grouped(saved["precision"]["denominator"]),
                             f"{ratio(saved['coverage'])} ({coverage})",*other])
    expect_cells(chapter,"tab:5-3",original)
    expect_cells(chapter,"tab:visibility-common-test",new)

    px=load(repo,"pixelmatch-baseline-results.json")["test"]
    expect_cells(chapter,"tab:pixelmatch-test",[
        [name, *(percent(row[m])+"%" for m in metrics),
         f"{row['predictions_per_pair']:.2f}".replace(".",",")]
        for name,row in (
            ("Content, Pixelmatch",px["content"]["pixelmatch"]),
            ("Content, đối sánh OCR",px["content"]["stored_pipeline"]),
            ("Visibility, Pixelmatch",px["visibility"]["pixelmatch"]),
            ("Visibility, Regions",px["visibility"]["stored_pipeline"]),
        )
    ])
    event=load(repo,"paper-event-subset-results.json")["content"]["all_test"]
    expect_cells(chapter,"tab:content-test-events",[[
        "Content",f"{event['covered']}/{event['regions']}",
        *(percent(event[m])+"%" for m in ("precision","recall","f1")),
        *(f"{event[m]:.2f}".replace(".",",") for m in ("predictions_per_pair","mean_matched_area_ratio")),
        f"{event['events_covered']}/{event['events']}",
    ]])
    timed=load(repo,"paper-split-audit.json")["content_timing"]["shared_test"]
    tested=load(repo,"content-reuse-evaluation.json")["summary"]["test"]
    entries=[]
    for time_key,score_key,name in (("baseline","separate","Gán riêng"),
                                   ("reuse","reuse","Tái sử dụng Geometry")):
        time=timed[time_key]
        coverage=tested[score_key]["metrics"]
        entries.append([name,*(f"{time[m]:.3f}".replace(".",",") for m in ("mean","median","p95")),
                        str(time["predictions"]),f"{coverage['covered']}/{coverage['regions']}"])
    expect_cells(chapter,"tab:5-8",entries)

    rows=[]
    for key,name in (("Content","Content, đối sánh OCR"),("Pixelmatch content","Content, Pixelmatch"),
                     ("Baseline","Visibility, Baseline"),("Image V2","Visibility, Image V2"),
                     ("Regions","Visibility, Regions"),("Pixelmatch visibility","Visibility, Pixelmatch")):
        values=common[key]["shared_test"]["metrics"]
        rows.append([name,*("--".join(percent(n) for n in values[m]["ci95"]) for m in metrics)])
    for name in ("Baseline","Image V2","Regions","Pixelmatch"):
        values=common["Pixelmatch visibility" if name=="Pixelmatch" else name]["common_test"]["metrics"]
        rows.append([name,*("--".join(percent(n) for n in values[m]["ci95"]) for m in metrics)])
    expect_cells(appendix,"tab:content-visibility-intervals",rows)

    pixelweb=load(repo,"pixelweb-validation.json")["validation"]
    expect_cells(appendix,"tab:5-4",[[
        percent(float(pixelweb[m]))+"%" if m in ("precision","recall")
        else f"{100*float(pixelweb[m]):.1f}".replace(".",",")+"%"
        for m in ("precision","recall","map50","map50_95")
    ]])




def audit_error_breakdown(repo, chapters):
    chapter=(chapters/"06-phan-tich-loi.tex").read_text(encoding="utf-8")
    with (repo/"docs/paper-f01-cause-labels.csv").open(encoding="utf-8-sig",newline="") as stream:
        evidence=list(csv.DictReader(stream))
    tables=(
        ("tab:nguyen-nhan-loi",(("geometry_cached","missed"),("content","missed"),("visibility","missed"),("visibility","unmatched"))),
        ("tab:nguyen-nhan-bo-sung",(("geometry_cached","covered"),("geometry_cached","unmatched"),("content","covered"),("content","unmatched"),("visibility","matched"))),
    )
    for label,groups in tables:
        table=chapter.split(rf"\label{{{label}}}",1)[1].split(r"\end{table}",1)[0]
        blocks=re.split(r"(?m)^\s*\\multicolumn\{5\}",table)[1:]
        if len(blocks)!=len(groups):
            raise ValueError(f"Expected {len(groups)} F01 evidence groups in {label}")
        for block,group in zip(blocks,groups,strict=True):
            members=[row for row in evidence if (row["branch"],row["outcome"])==group]
            counts=Counter(row["cause"] for row in members)
            visual=Counter(row["cause"] for row in members if row["review_basis"].startswith("image_and_"))
            expected=Counter((str(n),percent(n/len(members)),str(visual[cause]),str(n-visual[cause]))
                             for cause,n in counts.items())
            actual=Counter(re.findall(r" & (\d+) & (\d+,\d+) & (\d+) & (\d+) \\\\",block))
            if expected!=actual:
                raise ValueError(f"{label} disagrees with saved labels for {group}")
    print(f"tab:nguyen-nhan-loi + tab:nguyen-nhan-bo-sung: {len(evidence)} reviewed cases and nine sampling denominators verified")


def audit_geometry_ablation(repo, chapters):
    appendix=(chapters/"appendix-assignment-config.tex").read_text(encoding="utf-8")
    table=appendix.split(r"\label{tab:geometry-ablation-test}",1)[1].split(r"\end{table}",1)[0]
    ablation=load(repo,"geometry-ablation-results.json")["test"]
    variants=(
        "full","no_region_group","no_ocr_lock_shift","no_container",
        "no_anchor","no_duplicate","perception:no_wbf","perception:yolo_ocr","perception:yolo",
    )
    rows=re.findall(r" & (\d+,\d+\\%) & (\d+,\d+\\%) & (\d+,\d+\\%) & (\d+,\d+\\%) & (\d+,\d+) \\\\",table)
    if len(rows)!=len(variants):
        raise ValueError("Expected nine rows in tab:geometry-ablation-test")
    for row,key in zip(rows,variants,strict=True):
        m=ablation[key]
        expected=(
            percent(m["coverage"])+r"\%",
            percent(m["precision"])+r"\%",
            percent(m["recall"])+r"\%",
            percent(m["f1"])+r"\%",
            f"{m['predictions_per_pair']:.2f}".replace(".",","),
        )
        if row!=expected:
            raise ValueError(f"tab:geometry-ablation-test mismatch for {key}: {row} != {expected}")
    print(f"tab:geometry-ablation-test: {len(variants)} variants verified")



def verify_inventory(repo, chapters):
    """Match observed percentages and printed ratios to the sources for each chapter."""
    def pct(value):
        return percent(value) + "%"

    def metric_tokens(metric):
        return {ratio(metric), pct(metric["value"]), *(pct(x) for x in metric["ci95"])}

    rec = load(repo,"x11-test-intervals.json")
    records = [*rec["results"].values()]
    for scopes in rec["test_intervals_by_normalized_website"].values():
        records.extend(scopes.values())
    measures = {token for entry in records for value in entry["metrics"].values()
                for token in metric_tokens(value)}
    # Precision's numerator and denominator are also quoted without the rounded metric.
    hist=re.search(r"\*\*(\d+)/(\d+)\*\* ở tập đầu",(repo/"docs/paper-evaluation.md").read_text(encoding="utf-8"))
    covered, regions=map(int,hist.groups())
    measures.update((f"{covered}/{regions}",pct(covered/regions)))

    cohort=load(repo,"geometry-cohort-statistics.json")["cohorts"]["000-500"]["summary"]
    event=load(repo,"paper-event-subset-results.json")["content"]["all_test"]
    timing=load(repo,"paper-split-audit.json")["content_timing"]
    reuse=load(repo,"content-reuse-evaluation.json")["summary"]["test"]
    a,b=(reuse[m]["timing_ms_per_pair"]["cached_pipeline_ms"]["mean"] for m in ("separate","reuse"))
    timing_tokens={pct(1-b/a)}
    for scope in ("all","shared_test"):
        a,b=(timing[scope][m]["mean"] for m in ("baseline","reuse"))
        timing_tokens.add(pct(1-b/a))
        if scope=="all":
            timing_tokens.add(pct(1-round(b,3)/round(a,3)))
    for file in ("geometry-assignment-timing.json","geometry-assignment-timing-repeat.json"):
        timing_tokens.add(pct(load(repo,file)["summary"]["resolve_fraction_of_inference"]))
    experiment=measures | timing_tokens | {
        f"{cohort['geometry_regions_with_exact_target_selector']}/{cohort['geometry_regions']}",
        f"{cohort['geometry_dom_measurement_status']['measured']}/{cohort['pairs']}",
        f"{event['events_covered']}/{event['events']}",
        pct(event["event_recall"]),
        "95%","2,5%","97,5%",  # Bootstrap interval level and endpoint quantiles
    }

    with (repo/"docs/paper-f01-cases.csv").open(encoding="utf-8-sig",newline="") as stream:
        diagnoses=list(csv.DictReader(stream))
    diagnostic=set()
    for branch,unit,outcome in (("content","gt","missed"),("visibility","gt","missed"),
                               ("visibility","prediction","unmatched")):
        counts=Counter(row["diagnostic"] for row in diagnoses
                       if (row["branch"],row["unit"],row["outcome"])==(branch,unit,outcome))
        total=sum(counts.values())
        diagnostic.update(token for n in counts.values() for token in (pct(n/total),f"{grouped(n)}/{grouped(total)}"))

    validation=load(repo,"pixelweb-validation.json")["validation"]
    detector={pct(float(validation[m])) for m in ("precision","recall")} | {
        f"{100*float(validation[m]):.1f}".replace(".",",")+"%" for m in ("map50","map50_95")
    }
    mixed=load(repo,"mixed-change-results.json")["controlled"]
    mixed=[row for row in mixed if not row["reuse_geometry"]]
    examples=set()
    both=[row for row in mixed if row["condition"]=="mixed"]
    for group in (both,[r for r in both if r["stable_badge"]],[r for r in both if not r["stable_badge"]]):
        examples.update(f'{sum(r[key] for r in group)}/{len(group)}'
                        for key in ("button_geometry","label_content","geometry_and_content"))
    for condition, key in (("geometry_only", "button_geometry"), ("content_only", "label_content")):
        controls=[r for r in mixed if r["condition"] == condition]
        examples.add(f"{sum(r[key] for r in controls)}/{len(controls)}")

    ablation_data=load(repo,"geometry-ablation-results.json")
    ablation_tokens={
        token
        for split_key in ("dev","test")
        for m in ablation_data[split_key].values()
        for token in (
            pct(m["coverage"]), pct(m["precision"]), pct(m["recall"]), pct(m["f1"]),
            f"{m['covered']}/{m['regions']}",
        )
    }
    configuration={"2%","15%","25%","35%","80%","85%","40/64"}
    allowed={
        "03-kien-thuc-nen-tang.tex":{"1/2"},  # One match for two annotated regions in the example
        "04-phuong-phap-de-xuat.tex":configuration,
        "05-thuc-nghiem.tex":experiment,
        "06-phan-tich-loi.tex":diagnostic,
        "07-ket-luan.tex":measures,
        "tom-tat.tex":measures,
        "appendix-assignment-config.tex":measures|detector|examples|configuration|ablation_tokens|{"8%","13%","90%","10%","95%"},
    }
    for name, values in read_inventory(chapters):
        unexpected=set(values)-allowed.get(name,set())
        if unexpected:
            raise ValueError(f"{name}: untraced percentages or fractions {sorted(unexpected)}")
    print("Percentages and fractions traced across the chapter sources")


def read_inventory(chapters):
    pattern=r"(?<![\w.,])(?:\d+(?:[.,]\d+)*\\%|(?:\d{1,3}(?:\.\d{3})+|\d+)/(?:\d{1,3}(?:\.\d{3})+|\d+)(?![\w.,]))"
    for path in sorted(chapters.glob("*.tex")):
        text=path.read_text(encoding="utf-8")
        text=re.sub(r"\\(?:path|url)\{[^}]*\}","",text)
        values=sorted(set(value.replace(r"\%", "%") for value in re.findall(pattern,text)))
        yield path.name,values


def inventory(chapters):
    for name,values in read_inventory(chapters):
        if values:
            print(f"{name}: {len(values)} tỷ lệ và phân số; " + ", ".join(values))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--chapters", type=Path)
    parser.add_argument("--inventory", action="store_true")
    args = parser.parse_args()
    chapters = args.chapters or args.repo / "KLTN_Thay_doi_giao_dien_Web/chapters"
    main(args.repo, chapters)
    audit_tables(args.repo, chapters)
    audit_error_breakdown(args.repo, chapters)
    audit_geometry_ablation(args.repo, chapters)
    verify_inventory(args.repo, chapters)
    if args.inventory:
        inventory(chapters)
