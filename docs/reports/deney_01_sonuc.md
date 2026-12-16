> **Not (2026-12-16):** Bu rapor denetim düzeltmelerinden ÖNCEKİ koda (`61c636d`) aittir ve sızıntılı sonuçlar içerir. Güncel sonuçlar için `denetim_duzeltmeler.md` dosyasının "Yeniden koşum" bölümüne bakın.

# Deney 01 — Ablation kolları A–G (araştırma dönemi, holdout hariç)

- Klasör: `artifacts/experiments/20261215T172435_8d429d2de9b5/`
- Kod: git `88a62784`. Veri manifest SHA-256: `3532070e0d66…`. Config hash: `8d429d2de9b5…`
- Dönem: 6 outer walk-forward test bloğu, 2021-03-01 → 2026-06-01 (yaklaşık 5,25 yıl). Holdout (2026-06-01 sonrası) açılmadı.
- Semboller: BTCUSDT ve ETHUSDT. Karar aralığı 1 saat; simülasyon 1m mumlarla yapıldı, funding dahil.
- Maliyet: VIP 0 taker %0,05, half-spread 0,5 bps, slipaj 1 bps, gecikme 2 sn. Stres çarpanları ×1, ×1,5 ve ×2.
- Seed'ler: 11, 23, 37, 41, 53. Kol A seed'den bağımsız olduğu için tek kez koşuldu.
- Başlangıç sermayesi: 10.000 USDT. Bu bir araştırma varsayımı. Risk limitleri CLAUDE.md'deki gibi.

## Zincirlenmiş sonuç (tüm test blokları art arda, 5 seed ortalaması)

| Kol | Açıklama | Stres ×1 getiri | Sharpe (min..max) | Maks. düşüş | İşlem | PF |
|---|---|---|---|---|---|---|
| A | Momentum + sabit risk | −%25,2 | −0,77 | %29,1 | 4125 | 0,92 |
| B | LGBM | −%19,0 | −0,75 (−1,11..−0,38) | %33,6 | 2751 | 0,91 |
| C | LGBM + filtreli HMM | −%16,9 | −0,64 (−0,79..−0,42) | %27,7 | 2896 | 0,93 |
| D | Distilled (öğretmen→öğrenci) | −%21,0 | −0,83 (−1,24..−0,31) | %36,3 | 2884 | 0,91 |
| E | D + meta/EV | −%5,0 | −0,20 (−0,60..0,13) | %22,9 | 2092 | 0,98 |
| F | E + Half-Kelly | +%0,6 | 0,05 (−0,12..0,23) | %8,8 | 1171 | 1,01 |
| G | C + meta/EV + Half-Kelly | −%7,7 | −0,38 (−0,60..−0,24) | %18,4 | 1539 | 0,94 |

Maliyet stresinde ortalama getiri şöyle:

| Kol | ×1,5 | ×2 |
|---|---|---|
| A | −%38,1 | −%44,1 |
| B | −%29,3 | −%35,4 |
| C | −%26,2 | −%33,6 |
| D | −%31,2 | −%36,9 |
| E | −%13,8 | −%19,4 |
| F | −%3,8 | −%7,7 |
| G | −%13,1 | −%18,1 |

Test bloklarına göre getiri (stres ×1, seed ortalaması):

| Kol | Blok 0 | Blok 1 | Blok 2 | Blok 3 | Blok 4 | Blok 5 |
|---|---|---|---|---|---|---|
| A | −6,4% | +0,1% | −10,0% | −2,0% | −7,4% | −2,2% |
| B | +3,8% | −7,3% | −1,8% | −8,4% | −3,7% | −2,9% |
| C | +1,8% | −8,7% | +2,4% | −9,0% | −2,5% | −1,6% |
| D | +2,3% | −8,3% | 0,0% | −8,4% | −4,8% | −3,5% |
| E | +6,2% | −6,6% | +3,1% | −3,6% | −0,6% | −3,0% |
| F | +1,4% | +0,4% | +1,3% | 0,0% | −1,0% | −1,5% |
| G | +2,0% | −4,3% | +0,6% | −3,9% | +0,2% | −2,5% |

## Okuma

1. **Maliyet sonrası kanıtlanmış bir avantaj yok.** Gerçekçi maliyette (×1) yalnız F başa baş. Sharpe −0,12 ile 0,23 arasında, PF 1,01. Maliyet ×1,5 veya ×2 olduğunda tüm kollar zarara geçiyor. Plandaki kabul ölçütü stres altında da pozitif kalmaktı; hiçbir kol bunu karşılamıyor.
2. **Yön modelleri tek başına zayıf.** B, C ve D'nin kâr faktörü 0,91–0,93; kazanma oranı %47 civarında. Model, maliyeti karşılayacak kadar yön isabeti üretmiyor.
3. **Meta/EV filtresi yardım ediyor, ama zararı azaltarak.** D'den E'ye geçişte getiri −%21'den −%5'e çıkıyor ve işlem sayısı %27 düşüyor. Half-Kelly (F) işlemleri daha da azaltıyor ve düşüşü %9'un altına indiriyor. Yani katmanlar "kötü işlemi elemekte" işe yarıyor, "iyi işlem bulmakta" değil.
4. **Distillation (D), filtreli HMM'ye (C) göre üstün değil.** Bu veri ve ayarlarla öğretmen→öğrenci rejim sinyali ek değer göstermedi.
5. **Sonuçlar seed'den çok bloğa bağlı.** Bloklar 1 ve 3 (2022 ile 2023-10 → 2024-08) tüm model kollarında zararlı.

## Sonraki adımlar (öneri, karar Onur'un)

Holdout'u açmak için bir neden yok; açılmamalı. Araştırma tarafında iki makul yol var:
- **Maliyet tabanını düşürmek.** Örneğin maker (limit) girişleri modellemek ya da daha uzun tutma süresi seçmek. Ancak işlem başına net getiri zaten sıfıra yakın, bu yüzden bunun tek başına yetmesi beklenmez.
- **Sinyali güçlendirmek.** Etiket ufku, bariyer oranları ve özellikler iç doğrulamada, sınırlı bir bütçeyle yeniden seçilebilir. Bu, çoklu deneme yanlılığını artırır; DSR/PBO ile raporlanmalı.

Bu rapor yatırım tavsiyesi değildir; yalnız geçmiş veride yapılmış bir simülasyonun sonucudur.
