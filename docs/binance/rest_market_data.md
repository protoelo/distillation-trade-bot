# USDⓈ-M REST — Market data uç noktaları (veri katmanı için)

Kaynak: resmi OpenAPI şeması
`https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/1.0.0/schema.yaml`
(openapi 3.0.2, info.version 1.0.0; 2026-12-15'te okundu). Aşağıdaki tablo şemadan çıkarılmıştır.
Taban URL: `https://fapi.binance.com`. Tüm zamanlar ms. Hepsi public (güvenlik tipi NONE), anahtar gerekmez.

## GET /fapi/v1/time
- Ağırlık: 1. Parametre yok.
- Cevap: `{"serverTime": int64}`

## GET /fapi/v1/exchangeInfo
- Ağırlık: 1. Parametre yok.
- Cevap (ilgili alanlar): `rateLimits[] {rateLimitType, interval, intervalNum, limit}`, `serverTime`
  (yoksay; saat için /time), `assets[]`, `symbols[]`, `timezone`.
- `symbols[]`: `symbol, pair, contractType, deliveryDate, onboardDate, status, baseAsset, quoteAsset,
  marginAsset, pricePrecision, quantityPrecision, baseAssetPrecision, quotePrecision, underlyingType,
  underlyingSubType[], settlePlan, triggerProtect, filters[], orderTypes[], timeInForce[],
  liquidationFee, marketTakeBound`.
  - Şema notu: `pricePrecision` tickSize olarak, `quantityPrecision` stepSize olarak **kullanılmamalı**.
  - `filters[]` alanları: `filterType, minPrice, maxPrice, tickSize, minQty, maxQty, stepSize, limit,
    notional, multiplierUp, multiplierDown, multiplierDecimal`.
  - `maintMarginPercent`, `requiredMarginPercent`: şemada "ignore".
  - `marketTakeBound`: market emrin mark fiyattan en fazla sapma oranı.

## GET /fapi/v1/klines
- Ağırlık `limit`'e göre: [1,100)→1, [100,500)→2, [500,1000]→5, >1000→10.
- Parametreler: `symbol` (zorunlu), `interval` (zorunlu; 1m 3m 5m 15m 30m 1h 2h 4h 6h 8h 12h 1d 3d 1w 1M),
  `startTime`, `endTime` (int64, ops.), `limit` (varsayılan 500, en çok 1500).
- startTime/endTime yoksa en son mumlar döner. Mumlar açılış zamanıyla tekil tanımlanır.
- Cevap: dizi; her eleman 12 elemanlı dizi:
  0 Open time (int64) · 1 Open (str) · 2 High (str) · 3 Low (str) · 4 Close (str) · 5 Volume (str) ·
  6 Close time (int64) · 7 Quote asset volume (str) · 8 Number of trades (int) ·
  9 Taker buy base asset volume (str) · 10 Taker buy quote asset volume (str) · 11 Ignore
- Fiyat ve hacimler **string** gelir → doğrudan `Decimal(str)`.

## GET /fapi/v1/markPriceKlines
- Ağırlık ve parametreler `/fapi/v1/klines` ile aynı.
- Cevap: 12 elemanlı dizi; 0 Open time · 1 Open · 2 High · 3 Low · 4 Close · 5 Ignore · 6 Close time ·
  7–11 Ignore.

## GET /fapi/v1/fundingRate
- Ağırlık: `limit` ≤ 200 iken `/fapi/v1/fundingInfo` ile ortak 500 istek/5 dk/IP; `limit` > 200 iken
  100 istek/5 dk/IP.
- Parametreler: `symbol` (ops.), `startTime` (dahil), `endTime` (dahil), `limit` (varsayılan 100, en çok 1000).
- startTime/endTime yoksa son 200 kayıt. Aralıktaki kayıt sayısı `limit`'i aşarsa `startTime` + `limit`
  kadar döner (sayfalama startTime ilerletilerek yapılır). Artan sıra.
- Cevap: `[{symbol, fundingRate (str), fundingTime (int64), markPrice (str), rateType}]`
  - `rateType`: `Regular` (normal funding) | `Special` (hisse temettüsünden doğan ek funding).
- **Plan için:** `fundingTime` gerçek ödeme zamanıdır; funding'in `available_at` değeri budur
  (sabit 8 saat varsayılmaz — CLAUDE.md kural 1).

## GET /fapi/v1/fundingInfo
- Ağırlık 0; `/fapi/v1/fundingRate` ile ortak 500/5 dk/IP. Parametre yok.
- Yalnızca cap/floor veya `fundingIntervalHours` ayarı yapılmış semboller döner.
- Cevap: `[{symbol, adjustedFundingRateCap, adjustedFundingRateFloor, fundingIntervalHours (int), disclaimer}]`

## GET /fapi/v1/premiumIndex
- Ağırlık: symbol ile 1, symbol olmadan 10. Parametre: `symbol` (ops.).
- Cevap (tek nesne veya dizi): `symbol, markPrice, indexPrice, estimatedSettlePrice, lastFundingRate,
  interestRate, nextFundingTime (int64), time (int64)`.

## GET /futures/data/openInterestHist
- Ağırlık 0; IP limiti 1000 istek/5 dk.
- Parametreler: `symbol` (zorunlu), `period` (zorunlu; 5m 15m 30m 1h 2h 4h 6h 12h 1d),
  `limit` (varsayılan 30, en çok 500), `startTime`, `endTime`.
- **Yalnızca son 1 ayın verisi var.** İşlem olmayan periyot kaydı yok; boşluklar doldurulmaz.
- Cevap: `[{symbol, sumOpenInterest, sumOpenInterestValue, CMCCirculatingSupply, timestamp}]`;
  `timestamp` = periyot **bitiş** zamanı (ms).
- **Plan için:** geçmiş yalnız 30 gün → V1.1 planındaki "OI yalnızca erişilebilir geçmiş yeterliyse"
  koşulu sağlanmıyor; OI başlangıçta feature olarak kullanılamaz (canlıda biriktirilmesi gerekir).

## GET /futures/data/globalLongShortAccountRatio
- Ağırlık 0; IP limiti 1000 istek/5 dk.
- Parametreler: `symbol`, `period` (zorunlu; 5m…1d), `limit` (varsayılan 30, en çok 500), `startTime`, `endTime`.
- **Yalnızca son 30 günün verisi var.**
- Cevap: `[{symbol, longShortRatio, longAccount, shortAccount, timestamp}]` (timestamp = periyot bitişi).

## GET /fapi/v1/ticker/bookTicker
- Ağırlık: tek sembol 2, sembolsüz 5. Parametre: `symbol` (ops.).
- Cevap: `{symbol, bidPrice, bidQty, askPrice, askQty, time}` (sembolsüzse dizi).
- RPI emirleri dahil değil. Bu uç noktada `X-MBX-USED-WEIGHT-1M` başlığı doğru değil, yoksay.
- Tarihsel bid/ask yok → plan gereği backtest'te ihtiyatlı spread varsayımı kullanılacak.
