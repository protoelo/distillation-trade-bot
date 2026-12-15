# Binance USDⓈ-M dokümanı (yerel referans)

CLAUDE.md gereği borsa uç noktaları ve parametreleri **yalnızca bu klasörden** alınır.
Burada olmayan bir uç nokta gerekirse önce bu klasöre resmi kaynaktan eklenir.

Toplama tarihi: 2026-12-15 (UTC). Kaynaklar:

| Dosya | Kaynak | Not |
| --- | --- | --- |
| `general_info.md` | developers.binance.com › Futures (USDⓈ-M) › General Info | Kendi özetimiz; temel URL, hata kodları, limitler, imza zamanlaması |
| `rest_market_data.md` | developers.binance.com › Futures (USDⓈ-M) REST API resmi OpenAPI şeması (`rest-api/1.0.0/schema.yaml`) | Adım 2 (veri katmanı) için gereken market-data uç noktaları |
| `public_data.md` | github.com/binance/binance-public-data (commit d571690, 2026-10-16) | data.binance.vision arşiv yolu ve dosya adı kuralı |
| `binance_public_data_README.md`, `binance_public_data_TERMS.md` | Aynı repo, değiştirilmeden kopyalandı (MIT) | |

Henüz eklenmeyenler (ilgili adımda eklenecek): emir/hesap uç noktaları (`/fapi/v1/order`,
`/fapi/v1/algoOrder`, `/fapi/v3/positionRisk`, `/fapi/v3/account`, `/fapi/v1/commissionRate` vb.),
user data stream olayları, WebSocket market stream'leri, hata kodu listesi.

## Açık uyuşmazlık (karar gerekli)

Testnet REST adresi iki resmi yerde farklı:
- General Info sayfası: `https://demo-fapi.binance.com` (WebSocket: `wss://demo-fstream.binance.com`)
- REST OpenAPI şeması `servers` listesi: `https://testnet.binancefuture.com`

Testnet adaptörü yazılmadan önce hangisinin kullanılacağı doğrulanmalı. Bu, veri katmanını etkilemez
(tarihsel veri canlı **public** uç noktalardan, anahtarsız okunur).
