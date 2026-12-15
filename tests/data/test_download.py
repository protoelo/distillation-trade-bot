from __future__ import annotations

import io
import json
import zipfile
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from dtb.contracts import FixedClock
from dtb.contracts.enums import Interval
from dtb.data.archive import sha256_hex
from dtb.data.download import months, run
from dtb.data.errors import DataError, DataErrorReason
from dtb.data.manifest import read_manifest
from dtb.data.settings import DataSettings, load_data_settings
from tests.data.helpers import T0_MS, kline_row

ROOT = Path(__file__).resolve().parents[2]
KHEAD = (
    "open_time,open,high,low,close,volume,close_time,quote_volume,count,"
    "taker_buy_volume,taker_buy_quote_volume,ignore"
)
FHEAD = "calc_time,funding_interval_hours,last_funding_rate"


def zipped(name: str, text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(name.replace(".zip", ".csv"), text)
    return buf.getvalue()


class FakeFetcher:
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.calls: list[str] = []

    def add(self, url: str, payload: bytes, *, checksum: bool = True, bad: bool = False) -> None:
        self.files[url] = payload
        if checksum:
            digest = "0" * 64 if bad else sha256_hex(payload)
            self.files[url + ".CHECKSUM"] = f"{digest}  {url.rsplit('/', 1)[1]}\n".encode()

    def fetch(self, url: str) -> bytes | None:
        self.calls.append(url)
        return self.files.get(url)


def settings() -> DataSettings:
    s = load_data_settings(ROOT / "config" / "data.yaml")
    return s.model_copy(
        update={
            "symbols": ("BTCUSDT",),
            "start_date": date(2024, 1, 1),
            "archive": s.archive.model_copy(
                update={"kline_intervals": (Interval.H1,), "mark_price_intervals": (Interval.H1,)}
            ),
        }
    )


B = "https://data.binance.vision/data/futures/um/"


def kline_csv(n: int, header: bool) -> str:
    lines = [",".join(str(x) for x in kline_row(i)) for i in range(n)]
    return "\n".join(([KHEAD] if header else []) + lines) + "\n"


def populate(f: FakeFetcher, *, bad: bool = False) -> None:
    k = "BTCUSDT-1h-2024-01.zip"
    f.add(B + f"monthly/klines/BTCUSDT/1h/{k}", zipped(k, kline_csv(3, header=False)), bad=bad)
    f.add(B + f"monthly/markPriceKlines/BTCUSDT/1h/{k}", zipped(k, kline_csv(3, header=True)))
    d = "BTCUSDT-1h-2024-02-01.zip"
    later = ",".join(str(x) for x in kline_row(5)) + "\n"  # 2 mumluk boşluk
    f.add(B + f"daily/klines/BTCUSDT/1h/{d}", zipped(d, KHEAD + "\n" + later))
    fr = "BTCUSDT-fundingRate-2024-01.zip"
    rows = f"{FHEAD}\n{T0_MS},8,0.0001\n{T0_MS + 4 * 3_600_000},4,-0.00005\n"
    f.add(B + f"monthly/fundingRate/BTCUSDT/{fr}", zipped(fr, rows))


NOW = datetime(2024, 2, 2, 12, tzinfo=UTC)  # içinde bulunulan ay: Şubat; dün = 1 Şubat


def test_months() -> None:
    assert list(months(date(2023, 11, 15), date(2024, 2, 1))) == [
        date(2023, 11, 1),
        date(2023, 12, 1),
        date(2024, 1, 1),
    ]


def test_run_end_to_end(tmp_path: Path) -> None:
    f = FakeFetcher()
    populate(f)
    m = run(settings(), f, tmp_path, FixedClock(NOW))
    kinds = {(e.dataset.value, e.interval): e for e in m.entries}
    kl = kinds[("klines", "1h")]
    assert kl.rows == 4
    assert len(kl.source_urls) == 2
    assert (tmp_path / kl.path).exists()
    assert kinds[("mark_price_klines", "1h")].rows == 3
    assert kinds[("funding", None)].rows == 2
    assert read_manifest(tmp_path / "manifest.json") == m
    report = json.loads((tmp_path / "quality_report.json").read_text(encoding="utf-8"))
    kjob = next(j for j in report["jobs"] if j["dataset"] == "klines")
    assert kjob["gap_count"] == 1
    assert kjob["missing_bars_total"] == 2
    fjob = next(j for j in report["jobs"] if j["dataset"] == "fundingRate")
    assert fjob["interval_hours_counts"] == {"4": 1, "8": 1}
    # Bugünün (2 Şubat) günlük dosyası istenmez: gün henüz kapanmadı.
    assert not any("2024-02-02" in u for u in f.calls)


def test_bad_checksum_stops(tmp_path: Path) -> None:
    f = FakeFetcher()
    populate(f, bad=True)
    with pytest.raises(DataError) as ei:
        run(settings(), f, tmp_path, FixedClock(NOW))
    assert ei.value.reason is DataErrorReason.CHECKSUM_MISMATCH


def test_missing_checksum_stops(tmp_path: Path) -> None:
    f = FakeFetcher()
    k = "BTCUSDT-1h-2024-01.zip"
    f.add(B + f"monthly/klines/BTCUSDT/1h/{k}", zipped(k, kline_csv(1, False)), checksum=False)
    with pytest.raises(DataError) as ei:
        run(settings(), f, tmp_path, FixedClock(NOW))
    assert ei.value.reason is DataErrorReason.BAD_ARCHIVE


def test_wrong_header_stops(tmp_path: Path) -> None:
    f = FakeFetcher()
    k = "BTCUSDT-1h-2024-01.zip"
    f.add(B + f"monthly/klines/BTCUSDT/1h/{k}", zipped(k, "a,b\n" + kline_csv(1, False)))
    with pytest.raises(DataError) as ei:
        run(settings(), f, tmp_path, FixedClock(NOW))
    assert ei.value.reason is DataErrorReason.SCHEMA_MISMATCH
