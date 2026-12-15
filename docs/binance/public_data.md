# data.binance.vision — tarihsel arşiv

Kaynak: github.com/binance/binance-public-data (commit d571690, 2026-10-16), `README.md`,
`python/utility.py`, `python/enums.py`, `python/download-kline.py`,
`python/download-futures-markPriceKlines.py`. Lisans: MIT.

## Adres kuralı
- Taban: `https://data.binance.vision/`
- USDⓈ-M yolu (`utility.get_path`, trading_type = `um`):
  `data/futures/um/{monthly|daily}/{market_data_type}/{SYMBOL}/{interval}/`
- market_data_type örnekleri: `klines`, `markPriceKlines`, `indexPriceKlines`, `premiumIndexKlines`,
  `aggTrades`, `trades`.
- Dosya adı: aylık `{SYMBOL}-{interval}-{YYYY}-{MM}.zip`, günlük `{SYMBOL}-{interval}-{YYYY-MM-DD}.zip`.
- Her zip'in yanında `.zip.CHECKSUM` dosyası (SHA-256). Doğrulama: `sha256sum -c <dosya>.CHECKSUM`.
- Arşiv dosyaları sonradan güncellenebilir (README "Updates" bölümü) → manifest'te checksum tutulmalı.

Örnek (kurala göre türetildi, henüz ağdan doğrulanmadı):
`https://data.binance.vision/data/futures/um/monthly/klines/BTCUSDT/1h/BTCUSDT-1h-2024-01.zip`

## Kline kolonları (USDⓈ-M, `/fapi/v1/klines` ile aynı)
Open time | Open | High | Low | Close | Volume | Close time | Quote asset volume | Number of trades |
Taker buy base asset volume | Taker buy quote asset volume | Ignore

## fundingRate arşivi (repo README'sinde YOK; resmi arşivde gözlendi, 2026-12-15)
- Varlığı resmi bucket listesinden doğrulandı:
  `https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?delimiter=/&prefix=data/futures/um/monthly/`
  → `aggTrades, bookTicker, fundingRate, indexPriceKlines, klines, markPriceKlines, premiumIndexKlines, trades`.
- Yol: `data/futures/um/monthly/fundingRate/{SYMBOL}/{SYMBOL}-fundingRate-{YYYY}-{MM}.zip` (+ `.CHECKSUM`);
  interval klasörü yok. BTCUSDT için 2020-01'den itibaren aylık dosyalar var.
- CSV başlığı (gözlenen): `calc_time,funding_interval_hours,last_funding_rate`
  - `calc_time`: funding zamanı (ms). `funding_interval_hours`: o andaki funding aralığı (saat).
  - REST `/fapi/v1/fundingRate` ile farkı: mark fiyatı ve `rateType` yok.
- Başlık satırı: yeni dosyalarda var, eski dosyalarda yok olabilir; yükleyici başlık varsa birebir doğrular.
- `bookTicker` arşivi de var (BTCUSDT 2023-05 … 2024-04 arası gözlendi): sınırlı dönem için tarihsel bid/ask.

## Kline/markPriceKlines CSV başlığı (gözlenen)
`open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore`
markPriceKlines aynı başlığı kullanır; volume ve sonraki alanlar 0.

## Notlar
- Bu bulut ortamından `fapi.binance.com` coğrafi kısıtlama cevabı veriyor (Binance şartları "b. Eligibility").
  Tarihsel veri yalnız arşivden alınır; kısıtlamayı aşmaya çalışılmaz.
- README: SPOT verisinde 2025-01-01'den itibaren zaman damgası **mikrosaniye**. Futures için böyle bir
  not yok; yükleyici yine de birimi değer büyüklüğünden kontrol edip uyuşmazlıkta hata vermeli.
