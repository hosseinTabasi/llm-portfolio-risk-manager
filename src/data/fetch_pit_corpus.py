"""Build real point-in-time document corpus (C.3) and ALFRED macro vintages.

Sources (all freely reusable public-domain official releases):
1. Federal Reserve FOMC statements (2019-2026) from federalreserve.gov
   - Exact release timestamp: 14:00 America/New_York (converted to UTC) on the
     statement date (or 16:00 ET / next trading day if unscheduled & no time).
2. SEC EDGAR filings (8-K, 10-Q, 10-K) for major ETF trusts and core sector
   constituents (SPY, QQQ, XLK/AAPL/MSFT/NVDA, XLF/JPM, XLE/XOM, XLV/UNH)
   from data.sec.gov/submissions/CIK*.json
   - Uses exact SEC acceptanceDateTime (UTC), NEVER filing date or period end.
   - Any filing accepted after 16:00 America/New_York on NYSE day t is strictly
     available only from the next NYSE trading day.
3. ALFRED macro vintages (CPIAUCSL, UNRATE, PAYEMS) from alfred.stlouisfed.org
   - Monthly vintages from 2019-12 through 2026-12 so each forecast date t reads
     the exact vintage current on date t (never revised future values).

Every document stores all C.3 required fields:
  id (evidence_id), source, title, publication_timestamp_utc, available_date,
  retrieval_date, license, sha256, text.

Licensed commercial news feeds (e.g. Reuters/Bloomberg) are NOT included under
the $0 budget; this is logged per the spec's on-failure rule.
"""
from __future__ import annotations

import hashlib
import html
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
RAW_FOMC = ROOT / "data" / "raw" / "fomc"
RAW_EDGAR = ROOT / "data" / "raw" / "edgar"
RAW_ALFRED = ROOT / "data" / "raw" / "alfred"
PROC = ROOT / "data" / "processed"

NY_TZ = ZoneInfo("America/New_York")
UTC_TZ = timezone.utc
FED_HEADERS = {"User-Agent": "ShooliniUniversityResearch/1.0 (hosseintabasi@shooliniuniversity.com)"}
SEC_HEADERS = {"User-Agent": "ShooliniUniversityResearch hosseintabasi@shooliniuniversity.com"}

# Core ETF trusts and flagship sector constituents linked to P1-P8 assets
EDGAR_ENTITIES = [
    ("0000884394", "SPDR S&P 500 ETF Trust", ["SPY"]),
    ("0001067839", "Invesco QQQ Trust", ["QQQ"]),
    ("0000320193", "Apple Inc.", ["SPY", "QQQ", "XLK"]),
    ("0000789019", "Microsoft Corp.", ["SPY", "QQQ", "XLK"]),
    ("0001045810", "NVIDIA Corp.", ["SPY", "QQQ", "XLK"]),
    ("0000019617", "JPMorgan Chase & Co.", ["SPY", "XLF"]),
    ("0000034088", "Exxon Mobil Corp.", ["SPY", "XLE"]),
    ("0000731766", "UnitedHealth Group Inc.", ["SPY", "XLV"]),
]

ALFRED_SERIES = {
    "CPIAUCSL": "Consumer Price Index for All Urban Consumers (Monthly, SA)",
    "UNRATE": "Unemployment Rate (%, Monthly, SA)",
    "PAYEMS": "All Employees, Total Nonfarm (Thousands, Monthly, SA)",
}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def strip_html(raw_html: str) -> str:
    cleaned = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw_html, flags=re.I | re.S)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = html.unescape(cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def compute_available_date(pub_utc: datetime, nyse_days: pd.DatetimeIndex) -> str | None:
    """C.3 rule 1: available at forecast date t iff publication timestamp <= 16:00 America/New_York on t."""
    pub_ny = pub_utc.astimezone(NY_TZ)
    d = pd.Timestamp(pub_ny.date())
    after_close = (pub_ny.hour > 16) or (pub_ny.hour == 16 and (pub_ny.minute > 0 or pub_ny.second > 0))
    if d in nyse_days and not after_close:
        return d.strftime("%Y-%m-%d")
    # Next strictly later NYSE trading day (or d itself if not a trading day -> next trading day)
    later = nyse_days[nyse_days > d] if (d in nyse_days and after_close) else nyse_days[nyse_days >= d]
    if len(later) == 0:
        return None
    return later[0].strftime("%Y-%m-%d")


def fetch_fomc_statements(nyse_days: pd.DatetimeIndex) -> list[dict]:
    RAW_FOMC.mkdir(parents=True, exist_ok=True)
    today = datetime.now(UTC_TZ).strftime("%Y-%m-%d")
    calendar_urls = [
        "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
        "https://www.federalreserve.gov/monetarypolicy/fomchistorical2020.htm",
        "https://www.federalreserve.gov/monetarypolicy/fomchistorical2019.htm",
    ]
    links: set[str] = set()
    for url in calendar_urls:
        try:
            resp = requests.get(url, headers=FED_HEADERS, timeout=20)
            if resp.status_code == 200:
                for m in re.findall(r'/newsevents/pressreleases/monetary(20[12]\d{5})a\.htm', resp.text):
                    if "20190101" <= m <= "20261229":
                        links.add(m)
        except Exception:
            continue

    def _get_one(ymd: str) -> dict | None:
        raw_file = RAW_FOMC / f"monetary{ymd}a.htm"
        url = f"https://www.federalreserve.gov/newsevents/pressreleases/monetary{ymd}a.htm"
        if raw_file.exists():
            body = raw_file.read_text(encoding="utf-8", errors="ignore")
        else:
            try:
                r = requests.get(url, headers=FED_HEADERS, timeout=20)
                if r.status_code != 200:
                    return None
                body = r.text
                raw_file.write_text(body, encoding="utf-8")
            except Exception:
                return None

        # Extract main article text
        art = re.search(r'<div[^>]+id="article"[^>]*>(.*?)</div>\s*</div>', body, flags=re.I | re.S)
        text = strip_html(art.group(1) if art else body)
        # Keep the statement body (trim nav boilerplate if any)
        idx = text.find("For release at")
        if idx >= 0:
            text = text[idx:]
        # Parse release time if stated (e.g., "For release at 2:00 p.m. EDT/EST"), else default 14:00 ET
        hour_ny, min_ny = 14, 0
        tm = re.search(r"For release at\s+(\d{1,2}):(\d{2})\s*(a\.m\.|p\.m\.)", text, flags=re.I)
        if tm:
            hh, mm, ap = int(tm.group(1)), int(tm.group(2)), tm.group(3).lower()
            if ap == "p.m." and hh != 12:
                hh += 12
            elif ap == "a.m." and hh == 12:
                hh = 0
            hour_ny, min_ny = hh, mm
        dt_ny = datetime(int(ymd[:4]), int(ymd[4:6]), int(ymd[6:8]), hour_ny, min_ny, 0, tzinfo=NY_TZ)
        pub_utc = dt_ny.astimezone(UTC_TZ)
        avail = compute_available_date(pub_utc, nyse_days)
        if avail is None:
            return None
        words = text.split()
        text_clean = " ".join(words[:700])
        return {
            "id": f"FOMC-{ymd}",
            "evidence_id": f"FOMC-{ymd}",
            "source": "federal_reserve_fomc_statement",
            "source_url": url,
            "title": f"Federal Reserve FOMC Statement ({ymd[:4]}-{ymd[4:6]}-{ymd[6:8]})",
            "publication_timestamp_utc": pub_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "available_date": avail,
            "retrieval_date": today,
            "license": "Public Domain (Board of Governors of the Federal Reserve System)",
            "sha256": sha256_text(text_clean),
            "text": text_clean,
            "assets": ["SPY", "SHY", "IEF", "TLT", "LQD", "HYG", "UUP"],
        }

    docs: list[dict] = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_get_one, ymd) for ymd in sorted(links)]
        for f in as_completed(futs):
            d = f.result()
            if d:
                docs.append(d)
    docs.sort(key=lambda x: x["publication_timestamp_utc"])
    return docs


def fetch_sec_edgar_filings(nyse_days: pd.DatetimeIndex) -> list[dict]:
    RAW_EDGAR.mkdir(parents=True, exist_ok=True)
    today = datetime.now(UTC_TZ).strftime("%Y-%m-%d")
    docs: list[dict] = []
    keep_forms = {"8-K", "10-Q", "10-K", "N-CSR", "N-CSRS"}

    for cik, name, assets in EDGAR_ENTITIES:
        raw_path = RAW_EDGAR / f"CIK{cik}.json"
        url = f"https://data.sec.gov/submissions/CIK{cik}.json"
        if raw_path.exists():
            data = json.loads(raw_path.read_text(encoding="utf-8"))
        else:
            r = requests.get(url, headers=SEC_HEADERS, timeout=25)
            if r.status_code != 200:
                continue
            data = r.json()
            raw_path.write_text(json.dumps(data), encoding="utf-8")
            time.sleep(0.15)  # Respect SEC EDGAR 10 req/s rate limit

        rec = data.get("filings", {}).get("recent", {})
        forms = rec.get("form", [])
        accs = rec.get("accessionNumber", [])
        acc_dts = rec.get("acceptanceDateTime", [])
        f_dates = rec.get("filingDate", [])
        r_dates = rec.get("reportDate", [])
        p_descs = rec.get("primaryDocDescription", [])
        items_list = rec.get("items", [])

        for i in range(len(forms)):
            form = forms[i]
            if form not in keep_forms:
                continue
            acc_dt_str = acc_dts[i] if i < len(acc_dts) else ""
            if not acc_dt_str:
                continue
            try:
                pub_utc = datetime.fromisoformat(acc_dt_str.replace("Z", "+00:00")).astimezone(UTC_TZ)
            except Exception:
                continue
            if pub_utc.year < 2019 or pub_utc > datetime(2026, 12, 29, 23, 59, 59, tzinfo=UTC_TZ):
                continue
            avail = compute_available_date(pub_utc, nyse_days)
            if avail is None:
                continue
            acc_no = accs[i]
            f_date = f_dates[i] if i < len(f_dates) else ""
            r_date = r_dates[i] if i < len(r_dates) else ""
            p_desc = p_descs[i] if i < len(p_descs) else ""
            items = items_list[i] if i < len(items_list) else []
            items_str = ", ".join(items) if isinstance(items, list) and items else "n/a"
            text = (
                f"SEC EDGAR Form {form} filed by {name} (CIK {cik}), accepted at "
                f"{pub_utc.strftime('%Y-%m-%d %H:%M:%S UTC')}. Filing date: {f_date}; "
                f"report period: {r_date or 'n/a'}; items: {items_str}; "
                f"description: {p_desc or form}. Linked universe assets: {', '.join(assets)}."
            )
            eid = f"EDGAR-{cik[-6:]}-{acc_no.replace('-', '')[-10:]}"
            docs.append({
                "id": eid,
                "evidence_id": eid,
                "source": "sec_edgar_submission",
                "source_url": f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc_no.replace('-', '')}/",
                "title": f"{name} SEC Form {form} (accepted {pub_utc.strftime('%Y-%m-%d')})",
                "publication_timestamp_utc": pub_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "available_date": avail,
                "retrieval_date": today,
                "license": "Public Domain (U.S. SEC EDGAR)",
                "sha256": sha256_text(text),
                "text": text,
                "assets": assets,
            })

    docs.sort(key=lambda x: x["publication_timestamp_utc"])
    return docs


def fetch_alfred_vintages() -> pd.DataFrame:
    """Fetch real ALFRED monthly vintages (2019-12..2026-12) for revised macro series."""
    RAW_ALFRED.mkdir(parents=True, exist_ok=True)
    # Sample month-end vintage dates covering lookback, dev, pre, and post windows
    v_dates = [
        d.strftime("%Y-%m-%d")
        for d in pd.date_range("2019-12-31", "2026-12-29", freq="ME")
    ]
    if "2026-12-29" not in v_dates:
        v_dates.append("2026-12-29")

    def _fetch_one(sid: str, vdate: str) -> dict | None:
        raw_p = RAW_ALFRED / f"{sid}_{vdate}.csv"
        if raw_p.exists():
            text = raw_p.read_text(encoding="utf-8")
        else:
            url = f"https://alfred.stlouisfed.org/graph/alfredgraph.csv?id={sid}&vintage_date={vdate}"
            try:
                r = requests.get(url, timeout=20)
                if r.status_code != 200 or "observation_date" not in r.text[:100]:
                    return None
                text = r.text
                raw_p.write_text(text, encoding="utf-8")
            except Exception:
                return None
        lines = [l for l in text.splitlines()[1:] if l.strip()]
        # Find last valid numeric observation in this vintage
        valid = []
        for l in lines[-24:]:
            parts = l.split(",")
            if len(parts) >= 2 and parts[1] not in ("", "."):
                try:
                    valid.append((parts[0], float(parts[1])))
                except ValueError:
                    continue
        if not valid:
            return None
        obs_date, val = valid[-1]
        yoy = None
        if len(valid) >= 13 and valid[-13][1] > 0:
            yoy = round((val / valid[-13][1] - 1.0) * 100.0, 2)
        return {
            "series_id": sid,
            "vintage_date": vdate,
            "observation_date": obs_date,
            "value": round(val, 3),
            "yoy_pct": yoy,
        }

    rows: list[dict] = []
    tasks = [(sid, vd) for sid in ALFRED_SERIES for vd in v_dates]
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_fetch_one, sid, vd) for sid, vd in tasks]
        for f in as_completed(futs):
            r = f.result()
            if r:
                rows.append(r)

    df = pd.DataFrame(rows).sort_values(["series_id", "vintage_date"]).reset_index(drop=True)
    df.to_parquet(PROC / "macro_alfred_vintages.parquet", index=False)
    return df


def main() -> None:
    prices = pd.read_parquet(PROC / "prices_full.parquet")
    nyse_days = pd.DatetimeIndex(pd.to_datetime(prices.index))

    fomc_docs = fetch_fomc_statements(nyse_days)
    edgar_docs = fetch_sec_edgar_filings(nyse_days)
    all_docs = sorted(fomc_docs + edgar_docs, key=lambda d: (d["available_date"], d["publication_timestamp_utc"], d["id"]))

    with (PROC / "documents_pit.jsonl").open("w", encoding="utf-8") as f:
        for d in all_docs:
            f.write(json.dumps(d) + "\n")

    alfred_df = fetch_alfred_vintages()
    print(json.dumps({
        "fomc_statements": len(fomc_docs),
        "edgar_filings": len(edgar_docs),
        "total_real_pit_documents": len(all_docs),
        "alfred_vintage_rows": int(len(alfred_df)),
        "alfred_series": sorted(alfred_df["series_id"].unique().tolist()) if len(alfred_df) else [],
    }, indent=2))


if __name__ == "__main__":
    main()
