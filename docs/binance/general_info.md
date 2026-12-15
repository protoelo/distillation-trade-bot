# USDⓈ-M Futures — Genel bilgiler (özet)

Kaynak: https://developers.binance.com/en/docs/products/derivatives-trading-usds-futures/general-info
(2026-12-15'te okundu). Aşağıdaki maddeler resmi sayfanın özetidir.

## Temel adresler
- REST canlı: `https://fapi.binance.com`
- Testnet REST: `https://demo-fapi.binance.com`; Testnet WebSocket: `wss://demo-fstream.binance.com`
  (OpenAPI şeması ise testnet için `https://testnet.binancefuture.com` listeliyor; bkz. README uyuşmazlık notu)

## Genel kurallar
- Cevaplar JSON nesne veya dizi. Veriler artan sırada (eskiden yeniye).
- Tüm zaman alanları **milisaniye**.
- GET parametreleri query string; POST/PUT/DELETE parametreleri query string veya
  `application/x-www-form-urlencoded` gövde. İkisinde de varsa query string kazanır.

## HTTP dönüş kodları
- 4XX: istek hatası (gönderen tarafı). 403: WAF limiti. 408: backend zaman aşımı.
- 429: istek limiti aşıldı. 418: 429'dan sonra devam edildiği için IP otomatik yasaklandı
  (2 dakikadan 3 güne kadar artarak).
- 5XX: Binance tarafı hata.
- **503 varyantları:**
  - "Unknown error, please check your request or try again later." → **Yürütme durumu BİLİNMİYOR**;
    başarısız sayma. Önce WebSocket güncellemesi veya order sorgusu ile doğrula, tekrar gönderme
    (CLAUDE.md kural 6 ile aynı). Yoğunlukta toplu yerine tekil emir tercih edilir.
  - "Service Unavailable." → kesin başarısız; üstel geri çekilmeyle (ör. 200→400→800 ms, 3–5 deneme) tekrar.
  - "Internal error; unable to process your request. Please try again." → kesin başarısız; tekrar gönderilebilir.
  - `-1008` "Request throttled by system-level protection..." → kesin başarısız; geri çekil ve eşzamanlılığı azalt.
    Reduce-only / closePosition / pozisyon azaltan emirler (ve iptaller) bu kısıtlamadan muaf.
    Kapsam: `POST /fapi/v1/order`, `POST /fapi/v1/batchOrders`, `POST /fapi/v1/order/test`.
- Hata gövdesi: `{"code": <int>, "msg": <str>}`.

## Limitler
- `/fapi/v1/exchangeInfo` → `rateLimits`: RAW_REQUEST, REQUEST_WEIGHT, ORDER.
- Her cevapta `X-MBX-USED-WEIGHT-(intervalNum)(intervalLetter)` başlığı: IP'nin kullandığı ağırlık.
- Emir cevaplarında `X-MBX-ORDER-COUNT-(intervalNum)(intervalLetter)`; reddedilen emirde garanti değil.
- IP limitleri IP bazlı (anahtar bazlı değil); emir limiti hesap bazlı.
- 429 alınca geri çekilmek zorunlu.

## Güvenlik tipleri
| Tip | Gereken |
| --- | --- |
| NONE | Serbest |
| TRADE, USER_DATA | API anahtarı + imza (SIGNED) |
| USER_STREAM, MARKET_DATA | API anahtarı |

- Anahtar `X-MBX-APIKEY` başlığında gönderilir; anahtar ve secret büyük/küçük harf duyarlı.
- Anahtarlar belirli güvenlik tipleriyle sınırlandırılabilir (ör. yalnız TRADE).

## Zamanlama güvenliği (SIGNED)
- `timestamp` (ms) zorunlu; `recvWindow` opsiyonel, varsayılan 5000 ms.
- Sunucu kabul koşulu: `timestamp < serverTime + 1000` **ve** `serverTime - timestamp <= recvWindow`.
- İmza örnekleri (HMAC ve RSA) resmi sayfada; imza adaptörü yazılırken bu bölüm ayrıca eklenecek.
