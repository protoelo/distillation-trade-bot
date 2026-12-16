# Denetim düzeltmeleri: öncesi / sonrası

Başlangıç sürümü `61c636d`. Her adım ayrı commit'te: `git log` içindeki "Denetim N" mesajları. Risk limitleri, model mimarisi ve strateji parametreleri değişmedi; `allow_live: false` ve holdout kapalı.

## Test durumu

| | Önce | Sonra |
|---|---|---|
| Denetim testleri (7) | 5 kırmızı, 2 yeşil | 7 yeşil (beklenen değerler değiştirilmedi) |
| Proje testleri | 323 | 343 (323 + 7 denetim + 13 yeni regression) |
| Temiz git klonunda `make check` | Başarısız (eksik modüller, 19 lint hatası) | Geçti, 343 test (son commit `67c4ad5` ile tekrar doğrulandı) |

Denetim testlerinin çıktıları:

| Kontrol | Önce | Sonra |
|---|---|---|
| ETH kararında (özsermaye, miktar), BTC 01:01 açılışı 100 / 101 | (9.997,18; 18,787) / (9.978,37; 18,716) | (10.000; 18,796) / (10.000; 18,796) |
| Limit giriş mumunda TP | Aynı mumda kesin TP | Zaman aşımı (TP sayılmadı) |
| Çıkışla eşzamanlı funding, etiket / backtest | −2,0833 / 0 | 0 / 0 |
| Sınırı aşan etiketler (dış / iç / meta) | 0 / 48 / 39-39-34 | 0 / 0 / 0-0-0 |

## Adım adım

**0. `.gitignore`.** Önce: `data/` deseni `src/dtb/data` ve `tests/data` klasörlerini de gizliyordu. 18 dosya hiç commit edilmemişti ve ruff bu klasörleri hiç denetlememişti. Sonra: `/data/` ve `/artifacts/` olarak kök dizine sabitlendi, dosyalar eklendi ve lint borcu kapatıldı (davranış değişmedi).

**1. Bekleyen emir.** Önce: giriş karar anında simüle edilip deftere yazılıyordu. Aynı andaki diğer karar, gelecekteki dolum fiyatını ve komisyonu görüyordu; limit emrin dolup dolmayacağını da biliyordu. Sonra: karar yalnız bekleyen emir oluşturur ve riskini karar anındaki notional ile bütçeden ayırır. Dolum ya da ret kendi anında işlenir. Aynı andaki olayların sırası: çıkış → giriş sonucu → funding → karar (sembol sırasıyla).

**2. Limit dolum mumu.** Önce: mum içinde dolan limit emirde o mumun high değeri TP olarak kesin sayılıyordu. Sonra: dolum mumunda TP kâr sayılmıyor. Stop ihtiyatla stop seviyesinden işleniyor; aynı mumda TP de görüldüyse işlem "belirsiz" işaretleniyor. Etiket ve backtest aynı kuralı kullanıyor.

**Funding.** Önce: etikette `giriş < f ≤ çıkış`, backtestte `giriş < f < çıkış` kuralı vardı. Sonra: ikisinde de `giriş < f < çıkış`.

**3. Purge ve seçim yanlılığı.** Önce: dış ve iç bölmeler gerçek `label_end_time` ile temizleniyordu. Bu kural, sınırdan önce erken kapanan işlemleri tutup zaman aşımına gidenleri atıyordu. Yön-OOF ve meta aşamaları da parçaları birleştirirken purge uygulamıyordu. Sonra: tek kural `usable_before()` kullanılıyor:

`karar + max(azami etiket süresi, öğretmen ufku) < sınır`

Gerçek bitişin sınırdan önce olması ayrıca güvenlik kontrolü olarak aranıyor. Azami etiket süresi = tutma süresi + 1 saat. Daha uzun bir etiket çıkarsa koşu hata verir. Dış bölme, iç bölme, OOF birleştirme, meta/kalibrasyon ve holdout bu kuralı ortak kullanıyor.

**4. Holdout.** Önce: 1m mum ve funding verisi holdout başında kesilmiyordu.

Eski kayıtların incelemesi (`61c636d` kodu, son blok, momentum kolu; 24 ve 72 saatlik adaylar):
- Backtest'e holdout sonrasından 1.560–4.440 adet 1m mum ve 4–10 funding kaydı veriliyordu.
- Ancak çıkışı holdout içinde olan işlem sayısı 0'dı ve holdout tarihli günlük özsermaye noktası yoktu.
- Etiketlerde holdout'a taşan olaylar araştırma setinden atılıyordu, bu yüzden modeller holdout fiyatıyla eğitilmedi.
- Gerçek etki, son 25–73 saatteki sonuca bağlı seçimdi: erken kapananlar tutuldu, diğerleri atıldı.

Sonra: tüm girdiler okunurken holdout başında kesiliyor. Azami ufku holdout'a taşan kararlar sonuçtan bağımsız olarak hiç alınmıyor; bu dönem değerlendirme dışında.

**5. Kalibrasyon ayrımı.** Önce: aynı son iç parça kalibratör, payoff ve aday skoru için kullanılıyordu. Sonra: meta önceki parçalara fit ediliyor. Son parçanın ilk yarısı kalibrasyon ve payoff için, ikinci yarısı (purge'lı) aday skoru için kullanılıyor.

*Tasarım sınırlaması (belgelendi):* İç skor etiket tabanlı. F ve G'nin Kelly boyutlandırması, dolmayan emirler ve açık pozisyon kısıtı skora yansımıyor; bu yüzden E ve F aynı skoru alıyor.

**Tick yuvarlaması.** Etiket fiyatları artık backtest gibi tick'e aleyhe yuvarlanıyor; limit seviyesi de tick ızgarasında. Ölçülen etki (2020-03 → 2026-05, sembol başına yaklaşık 112 bin olay):
- Ortalama net fark −0,04 ile −0,10 bps arasında.
- Meta etiketi değişen olay sayısı 1–20.
- Limit adayında 31 olayda dolum/dolmama durumu değişti.

**6. Raporlama.**
- **Tek hesap (asıl sonuç):** Sermaye, zirve, açık pozisyon ve gün/hafta limitleri bloklar boyunca taşınıyor. Her blok kendi modelinin payoff'unu kullanıyor.
- **Bağımsız blok zinciri:** Karşılaştırma için korundu ve "tek hesap değildir" diye etiketlendi.
- **Günlük özsermaye:** Her olay türünde doğru takvim gününe yazılıyor.
- **Blok eşleme:** Bloklar kimlik ve tarihle eşleniyor.
- **İç seçimli sonuç:** Kaydedilmiş sinyallerle tek hesapta yeniden koşuluyor.
- **Risk retleri:** Alt gerekçesiyle sayılıyor.

## İç doğrulama sızıntısının test sonuçlarına dolaylı etkisi

Dış test verisi hiçbir modele girmedi. Ancak sızıntı E/F/G kollarının **test kararlarını** dolaylı olarak etkiledi:
- Meta-model, kalibratör ve payoff tahminleri sızıntılı iç veriyle kuruldu. Testte kullanılan olasılıklar ve EV eşikleri bunlardan geldi.
- Deney 02'deki aday seçimi de bu iyimser skorlarla yapıldı.

Bu yüzden eski E/F/G sonuçları ve Deney 02'nin iç seçimli sonucu geçersiz sayılmalı. A–D kolları bu sızıntıdan etkilenmedi. Ancak bekleyen emir (1), holdout (4) ve purge yanlılığı (3) düzeltmelerinden etkilenebilirler. Karşılaştırma yeniden koşumla yapıldı (aşağıda).

## Yeniden koşum

Kod: git `67c4ad5`. Holdout kapalı (2026-06-01 ve sonrası hiçbir girdiye girmedi). Ayarlar eski koşularla aynı: 6 dış blok, stres ×1 / ×1,5 / ×2, risk limitleri, model ve strateji parametreleri değişmedi. Deney 01: seed 11, 23, 37, 41, 53. Deney 02: 8 aday, seed 11, 24 deneme.

Koşu sırasında bulunan ek hata (7.): `run_search` günlük getirileri tarihlerle eşlerken bir gün kaydırıyordu (kayıt biçiminde başlangıç noktası tarihsiz). Yeni kayıtlarda hata verdi; düzeltildi ve kayıt biçimini doğrulayan regresyon testi eklendi. Testler: 343 geçti.

### İki ölçüm, iki anlam

- **Tek hesap (asıl sonuç):** 10.000 USDT tek hesap 2021-03'ten 2026-06'ya kadar işlem yapar. Sermaye, zirve ve risk limitleri bloklar boyunca taşınır.
- **Bağımsız blok zinciri:** Her blok kendi 10.000 USDT'si ile başlar ve sonuçlar çarpılır. Eski raporlar bu yöntemi kullanıyordu. Gerçek bir hesap değildir ama stratejiyi tüm dönem boyunca ölçtüğü için eskiyle karşılaştırma bununla yapılır.

**En önemli yeni bulgu:** Tek hesapta **her kol ve her seed, 2022 içinde %10 drawdown durdurma eşiğine çarptı** ve sonrasında hiç yeni işlem açmadı. Risk Governor tasarım gereği bu durumda insan onayı olmadan yeniden başlamaz. Bu yüzden tek hesap getirileri yaklaşık −%1 ile −%10 arasında sıkışıyor. Bu sonuçlar stratejinin iyi olduğunu değil, risk limitinin zararı sınırladığını gösteriyor. Eski raporlardaki %20–%45 düşüşler gerçek bir hesapta yaşanamazdı; hesap 2022'de dururdu.

Durma ayları (stres ×1, kol: ay):
- seed 11: A 2022-10, B 2022-05, C 2022-11, D 2022-05, E 2022-05, F 2022-05, G 2022-04
- seed 23: A 2022-10, B 2022-05, C 2022-05, D 2022-05, E 2022-06, F 2022-08, G 2022-06
- seed 37: A 2022-10, B 2022-06, C 2022-05, D 2022-05, E 2022-05, F 2022-05, G 2022-06
- seed 41: A 2022-10, B 2022-06, C 2022-02, D 2022-10, E 2022-10, F 2022-11, G 2022-01
- seed 53: A 2022-10, B 2022-06, C 2022-05, D 2022-10, E 2022-10, F 2022-09, G 2022-04

### Deney 01: eski ve yeni (5 seed ortalaması; A kolu seed'den bağımsız)

| Kol | Stres | Eski zincir | Yeni bağımsız zincir | Yeni zincir MDD (en kötü seed) | Yeni tek hesap | Tek hesap Sharpe | Tek hesap işlem |
|---|---|---|---|---|---|---|---|
| A | ×1 | −%25,2 | −%25,0 | %29,1 | −%7,7 | −0,34 | 1519 |
| B | ×1 | −%19,0 | −%21,6 | %33,9 | −%1,1 | −0,04 | 1025 |
| C | ×1 | −%16,9 | −%16,2 | %30,7 | −%2,4 | −0,12 | 1015 |
| D | ×1 | −%21,0 | −%23,3 | %34,5 | −%4,3 | −0,23 | 1085 |
| E | ×1 | −%5,0 | −%13,3 | %24,3 | −%4,3 | −0,22 | 1099 |
| F | ×1 | +%0,6 | −%6,3 | %17,9 | −%3,0 | −0,15 | 1112 |
| G | ×1 | −%7,7 | −%11,0 | %24,6 | −%3,1 | −0,18 | 912 |
| A | ×1,5 | −%38,1 | −%37,9 | %39,0 | −%9,2 | −0,65 | 775 |
| B | ×1,5 | −%29,3 | −%29,4 | %38,2 | −%2,8 | −0,15 | 980 |
| C | ×1,5 | −%26,2 | −%24,9 | %37,5 | −%4,0 | −0,24 | 870 |
| D | ×1,5 | −%31,2 | −%33,3 | %41,6 | −%5,2 | −0,31 | 900 |
| E | ×1,5 | −%13,7 | −%20,6 | %29,6 | −%5,3 | −0,30 | 959 |
| F | ×1,5 | −%3,8 | −%9,8 | %20,3 | −%4,8 | −0,26 | 1034 |
| G | ×1,5 | −%13,1 | −%15,3 | %26,2 | −%4,3 | −0,28 | 796 |
| A | ×2 | −%44,0 | −%44,2 | %44,3 | −%10,3 | −0,77 | 697 |
| B | ×2 | −%35,4 | −%35,6 | %41,9 | −%3,8 | −0,22 | 881 |
| C | ×2 | −%33,6 | −%31,6 | %41,1 | −%5,0 | −0,32 | 818 |
| D | ×2 | −%36,9 | −%39,3 | %45,2 | −%6,0 | −0,40 | 778 |
| E | ×2 | −%19,4 | −%25,7 | %34,4 | −%6,0 | −0,38 | 824 |
| F | ×2 | −%7,7 | −%12,8 | %22,5 | −%5,6 | −0,34 | 915 |
| G | ×2 | −%18,1 | −%18,5 | %28,3 | −%5,2 | −0,35 | 756 |

Okuma:
- **A (momentum) neredeyse aynı** (−%25,2 → −%25,0). Modelsiz kol olduğu için bu beklenen sonuç ve düzeltmelerin backtest motorunu bozmadığını gösteriyor.
- **B, C, D** küçük farklarla aynı yerde: hepsi zararda ve maliyet arttıkça kötüleşiyor.
- **E, F, G kötüleşti.** Bunlar iç doğrulama sızıntısından etkilenen kollardı. E −%5,0 → −%13,3, F +%0,6 → −%6,3, G −%7,7 → −%11,0 (×1). **Eski F'nin hafif pozitif sonucu sızıntılı meta/kalibrasyondan geliyordu ve düzeltmeden sonra kayboldu.**
- Hiçbir kol, hiçbir stres düzeyinde pozitif değil.

### Deney 02: eski ve yeni (iç doğrulamayla seçim)

| Kol | Eski iç seçimli (×1 / ×1,5 / ×2) | Eski DSR / PBO | Yeni tek hesap (×1 / ×1,5 / ×2) | Yeni Sharpe ×1 | Yeni MDD ×1 | Yeni bağımsız zincir ×1 | Yeni DSR / PBO (×1) |
|---|---|---|---|---|---|---|---|
| E | −%12,6 / −%14,8 / −%16,8 | 0,00 / 0,70 | −%7,4 / −%7,3 / −%7,5 | −0,69 | %10,2 | −%15,4 | 0,00 / 0,20 |
| F | +%2,1 / +%1,2 / +%0,6 | 0,14 / 0,50 | −%7,7 / −%7,8 / −%8,1 | −0,63 | %10,0 | −%10,4 | 0,00 / 0,40 |
| G | −%7,4 / −%9,6 / −%11,7 | 0,00 / 0,20 | +%2,1 / +%1,2 / +%0,0 | 0,21 | %3,9 | +%2,2 | 0,12 / 0,15 |

Her blokta seçilen aday (aynı seçim ×1,5 ve ×2'de de kullanıldı):
- E: blok 0 → l72_s15, blok 1 → m24_s1, blok 2 → m72_s15, blok 3 → l72_s1, blok 4 → m24_s15, blok 5 → m24_s1
- F: blok 0 → l72_s15, blok 1 → m24_s1, blok 2 → m72_s15, blok 3 → l72_s1, blok 4 → m24_s15, blok 5 → m24_s1
- G: blok 0 → l72_s15, blok 1 → l24_s1, blok 2 → m72_s15, blok 3 → l72_s15, blok 4 → m24_s1, blok 5 → m72_s15

Okuma:
- **Eski en iyi sonuç (F +%2,1) düzeltmeden sonra tersine döndü:** F tek hesapta −%7,7, bağımsız zincirde −%10,4. Bu kayıp sızıntının seçimi iyimser yaptığını doğruluyor.
- **G bu kez hafif pozitif:** tek hesapta +%2,1, ×2 maliyette +%0,0. Ancak **DSR 0,12** (kabul için ~0,95 gerekir). 24 deneme içinde bu Sharpe (0,21) şansla açıklanabilir. **Anlamlı bir kenar sayılmamalı.**
- PBO değerleri 0,15–0,40 arası. Ancak getiriler sıfır çevresinde olduğu için bunun tek başına bir anlamı yok.
- **E ve F aynı adayları seçti** (tasarım sınırlaması 4: ikisi de aynı iç skoru kullanıyor). Bu belgelendi, değiştirilmedi.

Adayların tek tek tek hesap sonucu (stres ×1, seçimsiz; test sonucuna bakılarak bir aday seçmek seçim yanlılığı olur, bu tablo yalnız bilgi içindir):

| Aday | E | F | G |
|---|---|---|---|
| l24_s1 | −%1,9 (MDD %10,0) | +%3,0 (MDD %6,3) | −%3,1 (MDD %6,4) |
| l24_s15 | −%6,0 (MDD %10,0) | −%3,9 (MDD %5,8) | −%1,7 (MDD %2,9) |
| l72_s1 | −%6,9 (MDD %10,1) | +%4,2 (MDD %4,2) | +%7,4 (MDD %4,2) |
| l72_s15 | +%4,1 (MDD %4,3) | −%3,1 (MDD %5,9) | +%0,8 (MDD %4,2) |
| m24_s1 | −%2,5 (MDD %10,2) | −%2,3 (MDD %10,1) | −%3,5 (MDD %10,1) |
| m24_s15 | −%6,3 (MDD %10,0) | −%5,6 (MDD %9,9) | −%6,1 (MDD %10,0) |
| m72_s1 | −%5,7 (MDD %10,0) | +%5,0 (MDD %5,9) | +%6,5 (MDD %6,5) |
| m72_s15 | −%4,0 (MDD %7,6) | −%7,6 (MDD %10,0) | +%0,2 (MDD %8,2) |

### Karıştırılmış etiket kontrolü

Etiketler rastgele karıştırıldı (karıştırma seed'i 7, model seed'i 11, temel yapılandırma) ve aynı hat yeni kodla koşuldu. Stres ×1:

| Kol | Eski zincir (işlem) | Yeni tek hesap (işlem) | Yeni bağımsız zincir (işlem) |
|---|---|---|---|
| A | −%25,2 (4125) | −%7,7 (1519) | −%25,0 (4124) |
| B | −%2,1 (711) | −%9,5 (500) | −%12,3 (672) |
| C | −%3,7 (641) | −%9,1 (420) | −%11,1 (606) |
| D | −%3,0 (625) | −%4,9 (602) | −%4,8 (602) |
| E | +%0,5 (77) | −%3,8 (138) | −%3,7 (138) |
| F | %0,0 (0) | %0,0 (0) | %0,0 (0) |
| G | %0,0 (0) | −%0,0 (10) | −%0,0 (10) |

Hiçbir kolda kâr yok; eski koşudaki E'nin küçük artısı da kayboldu. Gelecek bilgisi sızıntısı belirtisi yok. (A etiket kullanmadığı için normal koşuyla aynı.)

### Sonuç

Düzeltmelerden sonra sistem bilimsel olarak savunulabilir bir şekilde şunu söylüyor: **mevcut model ve strateji parametreleriyle, maliyetler sonrası kanıtlanmış bir kenar yok.** Eski raporlardaki tek pozitif sonuç (Deney 02 F) sızıntı kaynaklıydı. Yeni pozitif görünen G sonucu çoklu deneme düzeltmesinden geçmiyor. Risk limitleri ise beklendiği gibi çalıştı ve tek hesapta zararı ~%10'da durdurdu.

Kayıtlar: `artifacts/experiments/` altında `20261215T233449_*_m24_s1`, `20261216T000523_*`, `20261216T010020_*`, `20261216T0134*`–`20261216T0138*`, `search_20261216T014441`, karıştırılmış etiket: `20261216T021625_*_shuffle7`.
