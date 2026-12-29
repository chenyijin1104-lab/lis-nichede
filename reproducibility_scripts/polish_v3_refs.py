import json

P_JSON = r".\manuscript\verified_v3_nature_references.json"
P_MD = r".\manuscript\verified_v3_nature_references.md"
P_BIB = r".\manuscript\verified_v3_nature_references.bib"

with open(P_JSON, encoding="utf-8") as f:
    refs = json.load(f)

for r in refs:
    if r["key"] == "di_giorgio_2016_hdac":
        r["authors"] = "Di Giorgio, E. & Brancolini, C."
    elif r["key"] == "san_miguel_2014_pano":
        r["authors"] = "San-Miguel, J.F. et al."
    elif r["key"] == "nichede_2024":
        r["journal"] = "Genome Biology"

with open(P_JSON, "w", encoding="utf-8") as f:
    json.dump(refs, f, indent=2, ensure_ascii=False)

lines = ["# References\n"]
bib_lines = []
for i, r in enumerate(refs, 1):
    vp = f"**{r['volume']}**, {r['pages']}" if (r.get("volume") and r.get("pages")) else (f"**{r['volume']}**" if r.get("volume") else r.get("pages", ""))
    vp_sep = f" {vp}" if vp else ""
    doi_str = f" {r['doi']}" if r.get("doi") else ""
    lines.append(f"{i}. {r['authors']} {r['title']}. *{r['journal']}*{vp_sep} ({r['year']}).{doi_str}")
    # Clean BibTeX author formatting (first author or all_authors joined by 'and')
    if r.get("all_authors"):
        bib_auth = " and ".join(r["all_authors"][:5])
    else:
        fa = r.get("first_author") or r["authors"].split(" et al.")[0].split(" & ")[0]
        bib_auth = fa.replace(",", "")
    bib_lines.append(
        f"@article{{{r['key']},\n  author = {{{bib_auth}}},\n  title = {{{r['title']}}},\n"
        f"  journal = {{{r['journal']}}},\n  year = {{{r['year']}}},\n  doi = {{{r.get('doi','').replace('https://doi.org/','')}}}\n}}\n"
    )

with open(P_MD, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
with open(P_BIB, "w", encoding="utf-8") as f:
    f.write("\n".join(bib_lines))
print(f"Polished {len(refs)} v3 references cleanly.")
