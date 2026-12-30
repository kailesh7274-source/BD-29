#!/usr/bin/env python3
"""Download the lit-review papers into papers/reference and papers/the_other_20.

Run from the BD-29 folder in Ubuntu:
    python3 scripts/fetch_papers.py --email your.name@example.com

How it works (standard library only, no installs needed):
  1. For each DOI in papers/papers.csv, ask the Unpaywall API for a legal open-access PDF.
  2. If none is found and the row has an arXiv title, look the paper up on arXiv.
  3. Save PDFs under the planned file names; skip files that already exist.
  4. Anything not found is listed in papers/MANUAL_DOWNLOADS.md with its DOI link,
     to download via college access and save under the given name.
Unpaywall requires a real email address as a polite identifier (it is not stored by this script).
"""
import argparse, csv, json, re, sys, time, urllib.parse, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPERS = ROOT / "papers"
UA = "Mozilla/5.0 (BD-29 academic project paper fetcher)"


def get(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def unpaywall_pdf(doi, email):
    try:
        data = json.loads(get(f"https://api.unpaywall.org/v2/{urllib.parse.quote(doi)}?email={urllib.parse.quote(email)}"))
    except Exception as e:
        return None, f"unpaywall error: {e}"
    locs = ([data.get("best_oa_location")] if data.get("best_oa_location") else []) + (data.get("oa_locations") or [])
    for loc in locs:
        if loc and loc.get("url_for_pdf"):
            return loc["url_for_pdf"], "unpaywall"
    return None, "no open-access copy listed"


def arxiv_pdf(title):
    q = urllib.parse.quote(f'ti:"{title}"')
    try:
        xml = get(f"https://export.arxiv.org/api/query?search_query={q}&max_results=1").decode("utf-8", "ignore")
    except Exception as e:
        return None, f"arxiv error: {e}"
    m = re.search(r"<id>https?://arxiv\.org/abs/([^<]+)</id>", xml)
    return (f"https://arxiv.org/pdf/{m.group(1)}", "arxiv") if m else (None, "not on arXiv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--email", required=True, help="your email, required by the Unpaywall API")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(PAPERS / "papers.csv", newline="", encoding="utf-8")))
    manual, got = [], 0
    for r in rows:
        dest = PAPERS / r["folder"] / r["file_name"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.stat().st_size > 10_000:
            print(f"[skip] #{r['no']:>2} already present: {dest.name}")
            got += 1
            continue
        tried = []
        url, src = unpaywall_pdf(r["doi"], args.email)
        tried.append(src)
        candidates = [(url, src)] if url else []
        if r.get("arxiv_title_search"):
            aurl, asrc = arxiv_pdf(r["arxiv_title_search"])
            tried.append(asrc)
            if aurl:
                candidates.append((aurl, asrc))
        ok = False
        for url, src in candidates:
            try:
                blob = get(url)
                if blob[:4] == b"%PDF":
                    dest.write_bytes(blob)
                    print(f"[ok]   #{r['no']:>2} {dest.name}  ({src}, {len(blob)//1024} KB)")
                    ok, got = True, got + 1
                    break
                tried.append(f"{src}: not a PDF (site may block scripts)")
            except Exception as e:
                tried.append(f"{src}: {e}")
            time.sleep(1)
        if not ok:
            print(f"[todo] #{r['no']:>2} {dest.name}  -> manual download")
            manual.append((r, "; ".join(tried)))
        time.sleep(1)

    lines = ["# Papers to download manually", "",
             "Open each link (use college/library access if asked), download the PDF,",
             "and save it with the exact file name into the folder shown.", "",
             "| # | Save as | Folder | Link | Why the script missed it |", "|---|---|---|---|---|"]
    for r, why in manual:
        lines.append(f"| {r['no']} | `{r['file_name']}` | `papers/{r['folder']}/` | https://doi.org/{r['doi']} | {why} |")
    (PAPERS / "MANUAL_DOWNLOADS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nDone: {got}/{len(rows)} PDFs present, {len(manual)} listed in papers/MANUAL_DOWNLOADS.md")


if __name__ == "__main__":
    sys.exit(main())
