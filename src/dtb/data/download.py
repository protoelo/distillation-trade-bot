"""Tarihsel veri indirme hattı (kenar katman: ağ ve dosya G/Ç burada).

Kaynak: yalnız data.binance.vision arşivi (public, anahtarsız). Bu bulut ortamından
fapi.binance.com coğrafi kısıtlama nedeniyle erişilemiyor; funding da arşivden alınır.

Akış (her sembol × veri seti × ay):
  zip + .CHECKSUM indir → SHA-256 doğrula → CSV başlığını doğrula → parse → ham Parquet.
Ardından tüm aylar birleştirilir → kalite kontrolü (boşluklar raporlanır) → temiz Parquet,
manifest.json ve quality_report.json yazılır.

Kullanım: uv run python -m dtb.data.download --config config/data.yaml --out data
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Protocol

import httpx
import polars as pl
import structlog

from dtb.contracts.clock import Clock, SystemClock
from dtb.contracts.enums import Interval
from dtb.data.archive import (
    ArchiveDataset,
    ArchivePeriod,
    archive_file_name,
    archive_url,
    read_zip_csv,
    require_header,
    verify_checksum,
)
from dtb.data.errors import DataError, DataErrorReason
from dtb.data.manifest import (
    AvailableAtRule,
    DatasetKind,
    Manifest,
    ManifestEntry,
    file_sha256,
    write_manifest,
)
from dtb.data.parse import (
    FUNDING_ARCHIVE_HEADER,
    KLINE_ARCHIVE_HEADER,
    parse_funding_archive,
    parse_klines,
    parse_mark_price_klines,
)
from dtb.data.quality import check_bars, check_funding, find_gaps
from dtb.data.rest import Sleeper, TimeSleeper
from dtb.data.settings import DataSettings, load_data_settings
from dtb.data.store import read_parquet, write_parquet

log = structlog.get_logger(__name__)


class ByteFetcher(Protocol):
    def fetch(self, url: str) -> bytes | None:
        """200 → içerik, 404 → None; diğer durumlar hata."""
        ...


class HttpxByteFetcher:
    def __init__(self, timeout_s: float, sleeper: Sleeper, max_retries: int, backoff_ms: int):
        self._c = httpx.Client(timeout=timeout_s, follow_redirects=True)
        self._sleep = sleeper
        self._retries = max_retries
        self._backoff_ms = backoff_ms

    def fetch(self, url: str) -> bytes | None:
        wait = self._backoff_ms
        for attempt in range(self._retries + 1):
            try:
                r = self._c.get(url)
            except httpx.TransportError:
                if attempt == self._retries:
                    raise
            else:
                if r.status_code == 200:
                    return r.content
                if r.status_code == 404:
                    return None
                if r.status_code not in (429, 500, 502, 503, 504) or attempt == self._retries:
                    raise RuntimeError(f"HTTP {r.status_code}: {url}")
            self._sleep.sleep(wait / 1000)
            wait *= 2
        raise AssertionError("ulaşılamaz")  # pragma: no cover


@dataclass(frozen=True)
class Job:
    dataset: ArchiveDataset
    interval: Interval | None

    @property
    def kind(self) -> DatasetKind:
        return {
            ArchiveDataset.KLINES: DatasetKind.KLINES,
            ArchiveDataset.MARK_PRICE_KLINES: DatasetKind.MARK_PRICE_KLINES,
            ArchiveDataset.FUNDING_RATE: DatasetKind.FUNDING,
        }[self.dataset]

    @property
    def tag(self) -> str:
        return self.interval.value if self.interval else "events"


@dataclass
class JobResult:
    raw_files: list[Path] = field(default_factory=list)
    urls: list[str] = field(default_factory=list)
    sha256: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)


def months(start: date, end_exclusive: date) -> Iterator[date]:
    d = date(start.year, start.month, 1)
    while d < end_exclusive:
        yield d
        d = date(d.year + (d.month == 12), d.month % 12 + 1, 1)


def _parser(job: Job, symbol: str, s: DataSettings) -> Callable[[list[list[str]]], pl.DataFrame]:
    scale, lag = s.parsing.decimal_scale, s.parsing.bar_publish_lag_ms
    if job.dataset is ArchiveDataset.FUNDING_RATE:
        return lambda rows: parse_funding_archive(rows, symbol, scale=scale)
    if job.interval is None:
        raise ValueError("kline işi için interval gerekli")
    interval = job.interval
    if job.dataset is ArchiveDataset.KLINES:
        return lambda rows: parse_klines(rows, symbol, interval, scale=scale, publish_lag_ms=lag)
    return lambda rows: parse_mark_price_klines(
        rows, symbol, interval, scale=scale, publish_lag_ms=lag
    )


def download_file(  # noqa: PLR0917 — iç yardımcı, tek çağıran run_job
    fetcher: ByteFetcher, s: DataSettings, job: Job, symbol: str, period: ArchivePeriod, day: date
) -> tuple[str, str, pl.DataFrame] | None:
    base = str(s.archive.base_url)
    url = archive_url(base, job.dataset, symbol, job.interval, period, day)
    payload = fetcher.fetch(url)
    if payload is None:
        return None
    checksum = fetcher.fetch(url + ".CHECKSUM")
    if checksum is None:
        # Checksum'sız dosya kabul edilmez.
        raise DataError(DataErrorReason.BAD_ARCHIVE, f"CHECKSUM yok: {url}")
    name = archive_file_name(symbol, job.interval, period, day)
    digest = verify_checksum(payload, checksum.decode("utf-8"), name)
    header, rows = read_zip_csv(payload)
    expected = (
        FUNDING_ARCHIVE_HEADER
        if job.dataset is ArchiveDataset.FUNDING_RATE
        else KLINE_ARCHIVE_HEADER
    )
    require_header(header, expected, name)
    return url, digest, _parser(job, symbol, s)(rows)


def run_job(  # noqa: PLR0917 — iç yardımcı, tek çağıran run
    fetcher: ByteFetcher, s: DataSettings, job: Job, symbol: str, out: Path, today: date
) -> JobResult:
    """Aylık arşivler start_date'ten geçen aya kadar; içinde bulunulan ay günlük arşivlerden
    dünkü güne kadar. Zaten indirilmiş ham dosyalar atlanmaz: checksum her seferinde doğrulanır.
    """
    res = JobResult()
    first_of_month = date(today.year, today.month, 1)
    plan: list[tuple[ArchivePeriod, date, str]] = [
        (ArchivePeriod.MONTHLY, m, f"{m:%Y-%m}") for m in months(s.start_date, first_of_month)
    ]
    d = first_of_month
    while d < today:
        plan.append((ArchivePeriod.DAILY, d, f"{d:%Y-%m-%d}"))
        d += timedelta(days=1)
    raw_dir = out / "raw" / job.dataset.value / symbol / job.tag
    for period, day, stamp in plan:
        got = download_file(fetcher, s, job, symbol, period, day)
        if got is None:
            res.missing.append(stamp)
            continue
        url, digest, df = got
        path = raw_dir / f"{stamp}.parquet"
        write_parquet(df, path)
        res.raw_files.append(path)
        res.urls.append(url)
        res.sha256.append(digest)
        log.info("indirildi", dataset=job.dataset.value, symbol=symbol, part=stamp, rows=df.height)
    return res


def consolidate(
    job: Job, symbol: str, res: JobResult, out: Path, clock: Clock
) -> tuple[ManifestEntry | None, dict[str, Any]]:
    """Ham parçaları birleştirir, kalite kontrolü yapar, temiz Parquet ve manifest kaydı üretir."""
    report: dict[str, Any] = {
        "dataset": job.dataset.value,
        "symbol": symbol,
        "interval": job.tag,
        "files": len(res.raw_files),
        "missing_parts": res.missing,
    }
    if not res.raw_files:
        report["status"] = "no_data"
        return None, report
    time_col = "funding_time" if job.interval is None else "open_time"
    df = pl.concat([read_parquet(p) for p in res.raw_files], how="vertical").sort(time_col)
    if job.interval is None:
        check_funding(df)
        report["interval_hours_counts"] = {
            str(k): int(v)
            for k, v in df.group_by("funding_interval_hours")
            .len()
            .sort("funding_interval_hours")
            .iter_rows()
        }
    else:
        check_bars(df, job.interval, allow_gaps=True)
        gaps = find_gaps(df, job.interval)
        report["gap_count"] = gaps.height
        report["missing_bars_total"] = int(gaps["missing_bars"].sum() or 0)
        report["largest_gaps"] = [
            {
                "after": str(r["prev_open_time"]),
                "before": str(r["open_time"]),
                "missing": int(r["missing_bars"]),
            }
            for r in gaps.sort("missing_bars", descending=True).head(10).iter_rows(named=True)
        ]
    clean = out / "clean" / job.dataset.value / f"{symbol}_{job.tag}.parquet"
    write_parquet(df, clean)
    report.update(
        status="ok",
        rows=df.height,
        first=str(df[time_col][0]),
        last=str(df[time_col][-1]),
    )
    rule = (
        AvailableAtRule.FUNDING_TIME
        if job.interval is None
        else AvailableAtRule.BAR_CLOSE_PLUS_1MS_PLUS_LAG
    )
    entry = ManifestEntry(
        path=str(clean.relative_to(out)),
        dataset=job.kind,
        symbol=symbol,
        interval=job.interval.value if job.interval else None,
        source_urls=tuple(res.urls),
        source_sha256=tuple(res.sha256),
        file_sha256=file_sha256(clean),
        rows=df.height,
        min_time=df[time_col][0],
        max_time=df[time_col][-1],
        available_at_rule=rule,
        created_at=clock.now(),
    )
    return entry, report


def jobs_for(s: DataSettings) -> list[Job]:
    jobs = [Job(ArchiveDataset.KLINES, i) for i in s.archive.kline_intervals]
    jobs += [Job(ArchiveDataset.MARK_PRICE_KLINES, i) for i in s.archive.mark_price_intervals]
    jobs.append(Job(ArchiveDataset.FUNDING_RATE, None))
    return jobs


def run(s: DataSettings, fetcher: ByteFetcher, out: Path, clock: Clock) -> Manifest:
    today = clock.now().date()
    entries: list[ManifestEntry] = []
    reports: list[dict[str, Any]] = []
    for symbol in s.symbols:
        for job in jobs_for(s):
            res = run_job(fetcher, s, job, symbol, out, today)
            entry, report = consolidate(job, symbol, res, out, clock)
            reports.append(report)
            if entry is not None:
                entries.append(entry)
    manifest = Manifest(entries=tuple(entries))
    write_manifest(manifest, out / "manifest.json")
    (out / "quality_report.json").write_text(
        json.dumps(
            {
                "manifest_hash": manifest.manifest_hash(),
                "generated_at": str(clock.now()),
                "jobs": reports,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return manifest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Tarihsel USDⓈ-M verisini data.binance.vision'dan indir."
    )
    ap.add_argument("--config", type=Path, default=Path("config/data.yaml"))
    ap.add_argument("--out", type=Path, default=Path("data"))
    args = ap.parse_args(argv)
    s = load_data_settings(args.config)
    fetcher = HttpxByteFetcher(
        s.archive.timeout_s, TimeSleeper(), s.rest.max_retries, s.rest.backoff_initial_ms
    )
    m = run(s, fetcher, args.out, SystemClock())
    log.info("tamamlandı", files=len(m.entries), manifest_hash=m.manifest_hash())


if __name__ == "__main__":
    main()
