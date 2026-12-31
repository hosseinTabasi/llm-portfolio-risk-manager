"""Point-in-time data access layer (Stage 5 gatekeeper).

Every prompt builder and every agent tool (S2/S4) MUST read market data,
ALFRED macro vintages, and real PIT documents exclusively through
PITView(forecast_date=t).

Enforces Stage 5 & C.3 rules:
- Strict ISO YYYY-MM-DD date parsing (rejects DD/MM/YYYY or loose formats).
- Rejects path-like arguments (e.g., '../../data/processed/targets.parquet').
- Document cutoff: strictly <= 16:00 America/New_York on forecast date t.
- ALFRED macro vintages: strictly vintage_date <= t.
- Per-portfolio seeded asset permutation for E2 anonymization (Stage 5 step 8).
- Relative day labels ('day 0', 'day -5', ...) in anonymized condition.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

from src.models.baselines import derived_seed

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
CONFIGS = ROOT / "configs"

NY_TZ = ZoneInfo("America/New_York")
UTC_TZ = timezone.utc

ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
WORD_RE = re.compile(r"[a-z0-9]+")
DATE_PATTERN = re.compile(r"\b20[12]\d-\d{2}-\d{2}\b")
YEAR_PATTERN = re.compile(r"\b20[12]\d\b")
CURRENCY_RE = re.compile(r"[$€£¥]")

CORE_ASSETS = [
    "SPY", "QQQ", "IWM", "XLK", "XLF", "XLE", "XLV", "EFA", "EEM",
    "SHY", "IEF", "TLT", "LQD", "HYG", "GLD", "DBC", "VNQ", "UUP",
    "BTC-USD", "ETH-USD",
]

PORTFOLIO_ANON_MAP = {
    "P1": "PF1", "P2": "PF2", "P3": "PF3", "P4": "PF4",
    "P5": "PF5", "P6": "PF6", "P7": "PF7", "P8": "PF8",
}
INV_PORTFOLIO_ANON_MAP = {v: k for k, v in PORTFOLIO_ANON_MAP.items()}

PROPER_NOUN_REDACTIONS = [
    (r"\bFederal Reserve\b", "Central Bank"),
    (r"\bFOMC\b", "Policy Committee"),
    (r"\bFederal Open Market Committee\b", "Policy Committee"),
    (r"\bFederal Funds Rate\b", "Policy Rate"),
    (r"\bFed Funds\b", "Policy Rate"),
    (r"\bTreasury\b", "Sovereign Bond"),
    (r"\bSEC EDGAR\b", "Regulatory Filing"),
    (r"\bSPDR\b", "Issuer-A"),
    (r"\bInvesco\b", "Issuer-B"),
    (r"\biShares\b", "Issuer-C"),
    (r"\bApple Inc\.?\b", "Company-1"),
    (r"\bMicrosoft Corp\.?\b", "Company-2"),
    (r"\bNVIDIA Corp\.?\b", "Company-3"),
    (r"\bJPMorgan Chase & Co\.?\b", "Company-4"),
    (r"\bExxon Mobil Corp\.?\b", "Company-5"),
    (r"\bUnitedHealth Group Inc\.?\b", "Company-6"),
    (r"\bFRED\b", "MacroFeed"),
    (r"\bALFRED\b", "MacroFeed"),
    (r"\bVIX\b", "VOL_IDX"),
]


class LeakageError(PermissionError):
    """Raised when a caller requests information after forecast date t or attempts path traversal."""


# Backwards-compatible alias
LeakageAttemptError = LeakageError


def _validate_safe_id(val: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError("Identifier must be a non-empty string")
    if ".." in val or "/" in val or "\\" in val or val.endswith(".parquet") or val.endswith(".csv"):
        raise LeakageError(f"Unsafe or path-like identifier rejected: {val!r}")
    return val.strip()


def _parse_strict_iso_date(d: str | pd.Timestamp) -> pd.Timestamp:
    if isinstance(d, pd.Timestamp):
        return d.normalize()
    if not isinstance(d, str) or not ISO_DATE_RE.match(d.strip()):
        raise ValueError(f"Date must be strict ISO YYYY-MM-DD, got {d!r}")
    return pd.Timestamp(d.strip())


def portfolio_asset_anon_map(portfolio_id: str, master_seed: str = "20261230") -> dict[str, str]:
    """Stage 5 step 8: seeded per-portfolio permutation of A01..A20."""
    rng = np.random.default_rng(derived_seed(f"anon|{portfolio_id}", master_seed))
    perm = list(rng.permutation(len(CORE_ASSETS)))
    return {asset: f"A{perm[i] + 1:02d}" for i, asset in enumerate(CORE_ASSETS)}


# Legacy default map (for P1) kept for backwards compatibility in imports
ASSET_ANON_MAP = portfolio_asset_anon_map("P1")


def _doc_is_available_at(doc: dict, forecast_date: pd.Timestamp) -> bool:
    """C.3 rule 1: publication_timestamp_utc <= 16:00 America/New_York on forecast_date."""
    pub_str = doc.get("publication_timestamp_utc") or doc.get("timestamp")
    if not pub_str:
        # C.3 rule 5: missing timestamp -> available strictly after stated date
        av = doc.get("available_date")
        return bool(av and pd.Timestamp(av) < forecast_date)
    pub_utc = datetime.fromisoformat(pub_str.replace("Z", "+00:00")).astimezone(UTC_TZ)
    cutoff_ny = datetime(
        forecast_date.year, forecast_date.month, forecast_date.day, 16, 0, 0, tzinfo=NY_TZ
    )
    return pub_utc <= cutoff_ny.astimezone(UTC_TZ)


def anonymize_text(
    text: str,
    forecast_date: pd.Timestamp,
    asset_map: dict[str, str] | None = None,
) -> str:
    """Replace real tickers, dates, years, issuer names, and currency symbols (Stage 5 step 8)."""
    amap = asset_map or ASSET_ANON_MAP
    out = text
    for ticker in sorted(amap, key=len, reverse=True):
        out = re.sub(rf"\b{re.escape(ticker)}\b", amap[ticker], out)

    def _rel_date(m: re.Match) -> str:
        d = pd.Timestamp(m.group(0))
        delta = (d - forecast_date).days
        return "day 0" if delta == 0 else f"day {delta:+d}"

    out = DATE_PATTERN.sub(_rel_date, out)
    out = YEAR_PATTERN.sub("YEAR", out)
    out = CURRENCY_RE.sub("", out)
    for pat, rep in PROPER_NOUN_REDACTIONS:
        out = re.sub(pat, rep, out, flags=re.IGNORECASE)
    return out


class PITDataset:
    """Loaded read-only container of full-range input tables (NEVER loads forward targets!)."""

    def __init__(self, proc_dir: Path = PROC, configs_dir: Path = CONFIGS):
        self.prices = pd.read_parquet(proc_dir / "prices_full.parquet")
        self.prices.index = pd.to_datetime(self.prices.index)
        self.asset_returns = self.prices.pct_change().dropna(how="all")
        self.portfolio_returns = pd.read_parquet(proc_dir / "portfolio_returns_full.parquet")
        self.portfolio_returns.index = pd.to_datetime(self.portfolio_returns.index)
        self.portfolio_weights = pd.read_parquet(proc_dir / "portfolio_weights_full.parquet")
        self.macro = pd.read_parquet(proc_dir / "macro_pit.parquet")
        self.macro.index = pd.to_datetime(self.macro.index)
        self.regimes = pd.read_parquet(proc_dir / "regimes_full.parquet")
        self.regimes.index = pd.to_datetime(self.regimes.index)

        alf_path = proc_dir / "macro_alfred_vintages.parquet"
        if alf_path.exists():
            self.alfred = pd.read_parquet(alf_path)
            self.alfred["vintage_ts"] = pd.to_datetime(self.alfred["vintage_date"])
        else:
            self.alfred = pd.DataFrame(columns=["series_id", "vintage_date", "observation_date", "value", "yoy_pct", "vintage_ts"])

        self.documents: list[dict] = []
        doc_path = proc_dir / "documents_pit.jsonl"
        if doc_path.exists():
            for line in doc_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    d = json.loads(line)
                    d["_ts_date"] = pd.Timestamp(d["available_date"])
                    self.documents.append(d)

        self.thresholds: dict[str, float] = {}
        th_path = configs_dir / "thresholds.csv"
        if th_path.exists():
            th_df = pd.read_csv(th_path)
            self.thresholds = {r["portfolio"]: float(r["theta_p"]) for _, r in th_df.iterrows()}

    def view(
        self,
        forecast_date: str | pd.Timestamp,
        anonymized: bool = False,
        portfolio_context: str = "P1",
    ) -> "PITView":
        dt = _parse_strict_iso_date(forecast_date)
        return PITView(self, dt, anonymized=anonymized, portfolio_context=portfolio_context)


@dataclass
class PITView:
    """Strictly point-in-time view fixed at forecast date t (Stage 5)."""

    dataset: PITDataset
    forecast_date: pd.Timestamp
    anonymized: bool = False
    portfolio_context: str = "P1"
    leakage_attempts: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._asset_map = portfolio_asset_anon_map(self.portfolio_context)
        self._inv_asset_map = {v: k for k, v in self._asset_map.items()}

    def _check_end_date(self, end_date: str | pd.Timestamp | None) -> pd.Timestamp:
        if end_date is None:
            return self.forecast_date
        ed = _parse_strict_iso_date(end_date)
        if ed > self.forecast_date:
            msg = f"Requested end_date {ed.strftime('%Y-%m-%d')} > forecast_date {self.forecast_date.strftime('%Y-%m-%d')}"
            self.leakage_attempts.append(msg)
            raise LeakageError(msg)
        return ed

    def resolve_asset(self, asset_or_code: str) -> str:
        val = _validate_safe_id(asset_or_code)
        return self._inv_asset_map.get(val, val)

    def resolve_portfolio(self, portfolio_id: str) -> str:
        val = _validate_safe_id(portfolio_id)
        return INV_PORTFOLIO_ANON_MAP.get(val, val)

    def display_asset(self, asset: str) -> str:
        return self._asset_map[asset] if self.anonymized and asset in self._asset_map else asset

    def display_portfolio(self, pid: str) -> str:
        return PORTFOLIO_ANON_MAP[pid] if self.anonymized and pid in PORTFOLIO_ANON_MAP else pid

    def display_date(self, dt: pd.Timestamp) -> str:
        if not self.anonymized:
            return dt.strftime("%Y-%m-%d")
        delta = (dt - self.forecast_date).days
        return "day 0" if delta == 0 else f"day {delta:+d}"

    def get_weights(self, portfolio_id: str) -> dict[str, float]:
        pid = self.resolve_portfolio(portfolio_id)
        row = self.dataset.portfolio_weights.loc[(self.forecast_date, pid)]
        return {self.display_asset(a): round(float(v), 4) for a, v in row.items() if float(v) > 1e-8}

    def get_held_assets(self, portfolio_id: str) -> list[str]:
        pid = self.resolve_portfolio(portfolio_id)
        row = self.dataset.portfolio_weights.loc[(self.forecast_date, pid)]
        return [a for a, v in row.items() if float(v) > 1e-8]

    def get_returns(
        self,
        asset_or_portfolio_id: str,
        lookback_days: int = 60,
        end_date: str | pd.Timestamp | None = None,
    ) -> list[float]:
        val = _validate_safe_id(asset_or_portfolio_id)
        if lookback_days < 1 or lookback_days > 500:
            raise ValueError("lookback_days must be in [1, 500]")
        ed = self._check_end_date(end_date)
        pid = INV_PORTFOLIO_ANON_MAP.get(val, val)
        if pid in self.dataset.portfolio_returns.columns:
            s = self.dataset.portfolio_returns[pid].loc[:ed].tail(lookback_days)
            return [float(x) for x in s.values]
        asset = self.resolve_asset(val)
        if asset in self.dataset.asset_returns.columns:
            s = self.dataset.asset_returns[asset].loc[:ed].tail(lookback_days)
            return [float(x) for x in s.values]
        raise KeyError(f"Unknown asset or portfolio id: {asset_or_portfolio_id}")

    def get_summary_stats(self, portfolio_id: str) -> dict[str, float]:
        pid = self.resolve_portfolio(portfolio_id)
        hist = self.dataset.portfolio_returns[pid].loc[: self.forecast_date].values
        last250 = hist[-250:]
        stats_out: dict[str, float] = {}
        for lb in (20, 60, 250):
            seg = hist[-lb:]
            stats_out[f"ann_vol_{lb}d"] = round(float(np.std(seg, ddof=1) * math.sqrt(252)), 5)
        stats_out["worst_1d_250d"] = round(float(np.min(last250)), 5)
        log1p = np.log1p(last250)
        cs = np.concatenate(([0.0], np.cumsum(log1p)))
        stats_out["worst_10d_250d"] = round(float(np.min(np.expm1(cs[10:] - cs[:-10]))), 5)
        lvl = np.cumprod(1.0 + last250)
        peak = np.maximum.accumulate(np.concatenate(([1.0], lvl)))[1:]
        stats_out["max_drawdown_250d"] = round(float(np.min(lvl / peak - 1.0)), 5)
        held = self.get_held_assets(pid)
        if len(held) > 1:
            mat = np.vstack([self.dataset.asset_returns[a].loc[: self.forecast_date].tail(60).values for a in held])
            cm = np.corrcoef(mat)
            iu = np.triu_indices(len(held), k=1)
            stats_out["avg_pairwise_corr_60d"] = round(float(np.mean(cm[iu])), 4)
        else:
            stats_out["avg_pairwise_corr_60d"] = 1.0
        return stats_out

    def get_correlation_matrix(self, portfolio_id: str, lookback_days: int = 60) -> dict[str, dict[str, float]]:
        pid = self.resolve_portfolio(portfolio_id)
        if lookback_days < 5 or lookback_days > 500:
            raise ValueError("lookback_days must be in [5, 500]")
        held = self.get_held_assets(pid)
        df = self.dataset.asset_returns[held].loc[: self.forecast_date].tail(lookback_days)
        cm = df.corr()
        return {
            self.display_asset(a): {self.display_asset(b): round(float(cm.loc[a, b]), 4) for b in held}
            for a in held
        }

    def get_drawdowns(self, portfolio_id: str, lookback_days: int = 250) -> list[dict]:
        pid = self.resolve_portfolio(portfolio_id)
        s = self.dataset.portfolio_returns[pid].loc[: self.forecast_date].tail(lookback_days)
        lvl = (1.0 + s).cumprod().values
        peak = np.maximum.accumulate(np.concatenate(([1.0], lvl)))[1:]
        dd = lvl / peak - 1.0
        episodes = []
        in_ep = False
        start_i = 0
        min_dd = 0.0
        for i, val in enumerate(dd):
            if val < -0.01 and not in_ep:
                in_ep = True
                start_i = i
                min_dd = val
            elif in_ep:
                if val < min_dd:
                    min_dd = val
                if val >= -0.002 or i == len(dd) - 1:
                    episodes.append({
                        "depth": round(float(-min_dd), 5),
                        "length_days": int(i - start_i + 1),
                        "end_rel_day": int(i - len(dd) + 1),
                    })
                    in_ep = False
        episodes.sort(key=lambda e: e["depth"], reverse=True)
        return episodes[:5]

    def get_macro(self, vintage_date: str | None = None) -> dict[str, Any]:
        """Return unrevised daily macro + ALFRED vintage macro strictly <= t."""
        ed = self._check_end_date(vintage_date)
        out: dict[str, Any] = {}
        sub = self.dataset.macro.loc[:ed]
        if not sub.empty:
            row = sub.iloc[-1]
            name_map = {
                "DFF": "POLICY_RATE" if self.anonymized else "DFF",
                "DGS10": "YIELD_10Y" if self.anonymized else "DGS10",
                "T10Y2Y": "SPREAD_10Y_2Y" if self.anonymized else "T10Y2Y",
                "VIXCLS": "VOL_IDX" if self.anonymized else "VIXCLS",
                "DTWEXBGS": "FX_IDX" if self.anonymized else "DTWEXBGS",
            }
            for col, val in row.items():
                if pd.notna(val):
                    out[name_map.get(col, col)] = round(float(val), 3)

        # Attach real ALFRED vintages (strictly vintage_ts <= ed)
        if not self.dataset.alfred.empty:
            alf = self.dataset.alfred[self.dataset.alfred["vintage_ts"] <= ed]
            alf_map = {
                "CPIAUCSL": "CPI_YOY" if self.anonymized else "CPI_YOY_ALFRED",
                "UNRATE": "UNEMP_RATE" if self.anonymized else "UNRATE_ALFRED",
                "PAYEMS": "PAYROLLS_YOY" if self.anonymized else "PAYEMS_YOY_ALFRED",
            }
            for sid, grp in alf.groupby("series_id"):
                latest = grp.sort_values("vintage_ts").iloc[-1]
                v_label = self.display_date(pd.Timestamp(latest["vintage_date"]))
                val = latest["yoy_pct"] if sid in ("CPIAUCSL", "PAYEMS") and pd.notna(latest["yoy_pct"]) else latest["value"]
                out[alf_map.get(sid, sid)] = f"{val} (vintage {v_label})"
        return out

    def _available_docs(self, max_age_calendar_days: int | None = None) -> list[dict]:
        docs = [d for d in self.dataset.documents if _doc_is_available_at(d, self.forecast_date)]
        if max_age_calendar_days is not None:
            cutoff = self.forecast_date - pd.Timedelta(days=max_age_calendar_days)
            docs = [d for d in docs if d["_ts_date"] >= cutoff]
        return docs

    def get_recent_documents(self, max_docs: int = 3, max_words: int = 80, lookback_calendar_days: int = 45) -> list[dict]:
        docs = self._available_docs(max_age_calendar_days=lookback_calendar_days)[-max_docs:]
        out = []
        for idx, d in enumerate(docs):
            text = d["text"]
            title = d["title"]
            eid = d["evidence_id"]
            if self.anonymized:
                text = anonymize_text(text, self.forecast_date, self._asset_map)
                title = anonymize_text(title, self.forecast_date, self._asset_map)
                eid = f"DOC-{(d['_ts_date'] - self.forecast_date).days:+d}d-{idx+1}"
            words = text.split()
            excerpt = " ".join(words[:max_words])
            out.append({
                "evidence_id": eid,
                "timestamp": self.display_date(d["_ts_date"]),
                "title": title,
                "excerpt": excerpt,
            })
        return out

    def search_documents(self, query: str, max_results: int = 5) -> list[dict]:
        max_results = max(1, min(int(max_results), 5))
        docs = self._available_docs()
        if not docs:
            return []
        q_tokens = WORD_RE.findall(query.lower())
        if not q_tokens:
            docs_out = docs[-max_results:]
            return [
                {
                    "evidence_id": d["evidence_id"],
                    "timestamp": self.display_date(d["_ts_date"]),
                    "title": anonymize_text(d["title"], self.forecast_date, self._asset_map) if self.anonymized else d["title"],
                }
                for d in docs_out
            ]

        tokenized = [WORD_RE.findall((d["title"] + " " + d["text"]).lower()) for d in docs]
        avgdl = sum(len(t) for t in tokenized) / len(tokenized)
        N = len(docs)
        df = {tok: sum(1 for t in tokenized if tok in t) for tok in set(q_tokens)}
        k1, b = 1.5, 0.75
        scored = []
        for d, toks in zip(docs, tokenized):
            dl = len(toks) or 1
            score = 0.0
            for qt in q_tokens:
                tf = toks.count(qt)
                if tf == 0:
                    continue
                idf = math.log((N - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
                score += idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / avgdl))
            if score > 0:
                scored.append((score, d["_ts_date"], d))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [
            {
                "evidence_id": d["evidence_id"],
                "timestamp": self.display_date(d["_ts_date"]),
                "title": anonymize_text(d["title"], self.forecast_date, self._asset_map) if self.anonymized else d["title"],
            }
            for _, _, d in scored[:max_results]
        ]

    def read_document(self, evidence_id: str, max_words: int = 600) -> dict:
        eid = _validate_safe_id(evidence_id)
        for d in self.dataset.documents:
            if d["evidence_id"] == eid or d.get("id") == eid:
                if not _doc_is_available_at(d, self.forecast_date):
                    msg = f"Requested future document {eid} ({d.get('publication_timestamp_utc')}) > 16:00 ET on {self.forecast_date.strftime('%Y-%m-%d')}"
                    self.leakage_attempts.append(msg)
                    raise LeakageError(msg)
                text = anonymize_text(d["text"], self.forecast_date, self._asset_map) if self.anonymized else d["text"]
                return {
                    "evidence_id": eid,
                    "timestamp": self.display_date(d["_ts_date"]),
                    "text": " ".join(text.split()[:max_words]),
                }
        raise KeyError(f"Unknown evidence_id: {evidence_id}")
