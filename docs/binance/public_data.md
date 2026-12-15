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

## Notlar
- README: SPOT verisinde 2025-01-01'den itibaren zaman damgası **mikrosaniye**. Futures için böyle bir
  not yok; yükleyici yine de birimi değer büyüklüğünden kontrol edip uyuşmazlıkta hata vermeli.
- Funding geçmişi bu repodaki indirme betiklerinde yok → REST `GET /fapi/v1/fundingRate` kullanılacak.
- data.binance.vision bu bulut ortamının ağ izinlerinde henüz yok; indirme adımında izin gerekecek.
