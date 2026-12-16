> **Not (2026-12-16):** Bu rapor denetim düzeltmelerinden ÖNCEKİ koda (`61c636d`) aittir ve sızıntılı sonuçlar içerir. Güncel sonuçlar için `denetim_duzeltmeler.md` dosyasının "Yeniden koşum" bölümüne bakın.

# Deney 02: maliyeti düşürme ve sinyali güçlendirme (holdout kapalı)

Kod: git `61c636d`. Dönem: Deney 01'deki 6 walk-forward test bloğu, 2021-03 → 2026-06. Seed: 11. Arama tek seed ile yapıldı; bu bir sınırlama.

## Ne denendi

- **Daha ucuz giriş ve çıkış.** Limit (maker) emirle giriş ve maker TP denendi. Limit emir yalnız fiyat limiti kesin geçerse dolmuş sayılıyor. 15 dakikada dolmayan emir işlem sayılmıyor. Stop ve zaman aşımı her zaman taker. Etiketleme ve backtest aynı kuralı kullanıyor.
- **Daha uzun tutma.** 24 saat yerine 72 saat denendi.
- **Farklı bariyer.** stop/TP 1,0/1,5 yerine 1,5/3,0 σ√H denendi.
- **Toplam 8 aday:** `m`/`l` = market/limit, `24`/`72` = saat, `s1`/`s15` = bariyer.
- **Seçim.** Her test bloğunda aday, yalnız o bloğun eğitim verisindeki kalibrasyon parçasında ölçülen net getiriye göre seçildi. Test sonucu seçimde kullanılmadı.
- **Çoklu deneme düzeltmesi.** 24 deneme vardı (8 aday × E/F/G). Bunun için Deflated Sharpe (DSR) ve CSCV ile aşırı uyum olasılığı (PBO) hesaplandı.

## Kontrol testleri

1. **Karıştırılmış etiketler:** Etiketler rastgele karıştırılıp aynı hat koşuldu. Hiçbir kolda kâr çıkmadı (E: 77 işlem, +%0,5; F ve G: işlem yok). Gelecek bilgisi sızıntısı belirtisi yok.
2. **Model isabeti (AUC, yön modeli):** Eğitimde 0,70–0,85, testte 0,50–0,55. Modeller testte rastgeleden çok az iyi ve eğitim verisine aşırı uyuyor. Bu bir kod hatası değil, zayıf sinyal ve aşırı uyum işareti.

## Sonuç: iç seçimle (dürüst) zincirlenmiş getiri

| Kol | Stres ×1 | ×1,5 | ×2 | Sharpe (×1) | Maks. düşüş | DSR | PBO |
|---|---|---|---|---|---|---|---|
| E | −%12,6 | −%14,8 | −%16,8 | −0,78 | %17,8 | 0,00 | 0,70 |
| **F** | **+%2,1** | **+%1,3** | **+%0,6** | **0,23** | **%4,8** | **0,14** | **0,50** |
| G | −%7,5 | −%9,6 | −%11,7 | −0,49 | %11,5 | 0,00 | 0,20 |

F, 5,25 yılda toplam +%2,1 getirdi; bu yıllık yaklaşık +%0,4. 2 kat maliyette bile hafif pozitif kalıyor. Ancak:
- **DSR 0,14.** Kabul için 0,95 civarı gerekir. 24 deneme yapıldığında bu Sharpe şansla açıklanabilir.
- **PBO 0,50.** İç doğrulamada en iyi görünen ayarın test performansı yazı-tura kadar rastgele.

## Aday bazında (yalnız bilgi amaçlı, seçim için kullanılmamalı)

Maliyet düşürmek zararları belirgin biçimde küçülttü. Stres ×1'de B kolu (yalnız LGBM):

| Aday | Getiri | İşlem |
|---|---|---|
| m24_s1 (Deney 01) | −%25,9 | 2479 |
| m72_s15 | +%4,1 | 1268 |
| l72_s1 | −%1,9 | 1128 |

Tek tek en iyi görünen kombinasyon "C kolu + l72_s15" oldu: +%9,9, PF 1,15. Bu sonuç 56 kombinasyon arasından test sonucuna bakılarak seçildiği için güvenilir değildir. Bir sonraki deneyde hipotez olarak önceden sabitlenip yeni seed'lerle denenebilir.

**Limit girişin yan etkisi.** Meta filtreli kollar (F, G) limit girişte çok az işlem yaptı (14–308). Bunun nedeni, dolmayan emirlerin etikette "kârsız" sayılması; meta olasılığı bu yüzden düşüyor. Bu ihtiyatlı ama kaba bir modelleme. "Dolum" ve "kârlılık" ayrı modellenirse iyileşebilir.

## Okuma

- Maliyet tarafı işe yaradı. Daha uzun tutma ve daha az işlem kayıpları büyük ölçüde sildi.
- Sinyal tarafı yetmedi. Sonuçlar maliyetler düşüldükten sonra sıfır civarında ve istatistiksel olarak şanstan ayırt edilemiyor.
- Holdout'u açmak için hâlâ bir neden yok.

## Sonraki adım önerileri (karar Onur'un)

1. **Modeli sadeleştirmek ve aşırı uyumu azaltmak.** Daha az ağaç, daha büyük yaprak, daha az özellik. Test AUC'si eğitimdekine yaklaşmalı.
2. **Dolum ve kârlılığı ayrı modellemek** (limit giriş için).
3. **"C + l72_s15" hipotezini önceden sabitleyip 5 seed ile tekrar etmek.** Bu tek bir ön kayıtlı test olur; deneme sayısını artırmaz.
4. **Yeni bilgi kaynağı eklemek.** Açık pozisyon ve long/short oranı gibi veriler, Binance arşivindeki geçmişleri kısa olduğu için ancak son 2–3 yılda kullanılabilir.

Bu rapor yatırım tavsiyesi değildir; yalnız geçmiş veride yapılmış bir simülasyonun sonucudur.
