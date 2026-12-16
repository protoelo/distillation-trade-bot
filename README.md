# Distillation Trade Bot V1.1

Binance USDⓈ-M perpetual (BTCUSDT, ETHUSDT) için, maliyetler sonrası ölçülebilir avantaj arayan, deterministik ve denetlenebilir bir **araştırma altyapısı**.

> **Durum:** Yalnızca araştırma/backtest. Canlı işlem kapalıdır (`allow_live: false`) ve bu sürümde açılmayacaktır. Son holdout (2026-06-01 ve sonrası) hiç açılmadı. Bu depo yatırım tavsiyesi değildir.

## Mimari

HMM öğretmen (yalnızca offline eğitim hedefi) → LightGBM öğrenci (rejim) → long/short yön modelleri → kalibre meta-label → net EV filtresi → ihtiyatlı Half-Kelly → Risk Governor → Execution.

- Karar zamanı: kapanmış 1 saatlik mum. Dolum, stop ve etiket simülasyonu: 1 dakikalık mum.
- Doğrulama: purge'lı walk-forward, 6 dış blok (2020-03 → 2026-06), iç doğrulamayla seçim, Deflated Sharpe ve CSCV PBO.
- Ablation kolları A–G (A: modelsiz momentum referansı).

Ayrıntılı plan: [`docs/plan/Distillation_Trade_Bot_V1_1_plan.md`](docs/plan/Distillation_Trade_Bot_V1_1_plan.md). Ajan kuralları: [`CLAUDE.md`](CLAUDE.md).

## Güncel sonuçlar (denetim sonrası)

Bağımsız kod denetimi ve düzeltmelerden sonra Deney 01 (5 seed) ve Deney 02 (8 aday, 24 deneme) yeniden koşuldu:

- Maliyetler sonrası **kanıtlanmış bir kenar yok**. Hiçbir kol, hiçbir stres düzeyinde istatistiksel olarak anlamlı pozitif değil (en iyi DSR 0,12; kabul için ~0,95 gerekir).
- Eski Deney 02'deki tek pozitif sonuç iç doğrulama sızıntısından kaynaklanıyordu ve düzeltmeden sonra kayboldu.
- Tek hesap simülasyonunda her kol 2022'de %10 drawdown durdurma eşiğine çarpıp durdu. Risk limitleri tasarlandığı gibi çalıştı.

Raporlar:
- [`docs/reports/denetim_degerlendirme.md`](docs/reports/denetim_degerlendirme.md): denetim bulgularının değerlendirmesi ve düzeltme planı
- [`docs/reports/denetim_duzeltmeler.md`](docs/reports/denetim_duzeltmeler.md): her düzeltmenin öncesi/sonrası ve yeniden koşum karşılaştırması
- [`docs/reports/deney_01_sonuc.md`](docs/reports/deney_01_sonuc.md), [`docs/reports/deney_02_sonuc.md`](docs/reports/deney_02_sonuc.md): denetim **öncesi** sonuçlar (geçersiz, yalnızca kayıt için)

## Kurulum ve test

Python 3.11+ ve [uv](https://docs.astral.sh/uv/) gerekir.

```bash
uv sync
make check   # ruff + format kontrolü + mypy --strict + pytest
```

Testler ağ çağrısı yapmaz; borsa işleri mock ve kayıtlı örnek cevaplarla test edilir.

## Veri ve deneyler

Veri ve deney çıktıları depoda tutulmaz (`/data/`, `/artifacts/` git dışıdır).

```bash
uv run python -m dtb.data.download                      # Binance public data → data/
uv run python -m dtb.validation.run_research --seeds 11 # Deney 01 (temel yapılandırma)
uv run python -m dtb.validation.run_research --candidate l72_s15 --seeds 11   # Deney 02 adayı
uv run python -m dtb.validation.run_search artifacts/experiments/<aday_klasörleri...>
```

Çıktılar `artifacts/experiments/<tarih>_<config_hash>/` altına yazılır.

## Gizli bilgiler

Anahtarlar yalnızca `.env` dosyasından okunur ve yalnızca testnet içindir. Şablon: [`.env.example`](.env.example). `.env` asla commit edilmez.
