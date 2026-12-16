# Kod denetimi: bağımsız doğrulama ve düzeltme planı

Sürüm `61c636d`. Gönderilen 7 kontrol mevcut kodda çalıştırıldı: 5'i kırmızı, 2'si yeşil. Raporla aynı sayılar çıktı (ETH özsermayesi 9.997,18 → 9.978,37; fonlama −2,0833 → 0; iç sızıntı 48; meta sızıntısı 39/39/34; zincirleme düşüş %37,36).

## Bulgu bulgu değerlendirme

| # | Bulgu | Karar | Gerekçe |
|---|---|---|---|
| 1 | Gelecekteki BTC dolumu ETH kararını değiştiriyor | **Katılıyorum (yüksek)** | `run_backtest` girişi karar anında simüle edip hemen deftere yazıyor. Aynı andaki ikinci karar, henüz olmamış dolumun komisyonunu ve gelecekteki giriş fiyatına göre gerçekleşmemiş kâr/zararı görüyor. Limit girişte ek sızıntı var: emrin 15 dakikada dolup dolmayacağı karar anında biliniyor; dolmayacaksa bütçe hiç ayrılmıyor. Etki tek dakikalık fiyat farkı kadar küçük, ama ilke ihlali. |
| 2 | İç doğrulamada kapanmamış etiketler | **Katılıyorum (orta)** | `inner_splits` eğitimi temizliyor. Ancak `_meta_arm` yön modelini `va₁..va_{j−1}` birleşimine fit ediyor ve bu parçaların son satırlarının etiketleri `va_j` içinde bitiyor (24 saat × 2 sembol = 48 satır). Meta-fit ile kalibrasyon sınırında da aynı durum var. Dış test temiz (0 satır). Bu, test sonuçlarını değil, meta kalibrasyonunu ve aday seçimini iyimser yapar. |
| 3 | Limit giriş mumunda doğrulanmamış kâr | **Katılıyorum (yüksek, limit adayları için)** | Market girişte dolum mumun açılışında olduğundan mumun high/low'u girişten sonradır. Bu varsayımı limit dolumlara da taşımışım; limit mum içinde dolduğu için o mumdaki high'ın dolumdan önce mi sonra mı olduğu bilinmez. Aynı hata `scan_barriers` (etiket) içinde de var. |
| 4 | Çıkış anındaki fonlama | **Katılıyorum (düşük etki, tutarlılık hatası)** | Etiket `giriş < funding ≤ çıkış` sayıyor, backtest aynı anda önce çıkışı işliyor (`giriş < funding < çıkış`). Tek kural seçilmeli. Fiyat yuvarlaması farkına (etikette 1e-8, backtestte tick) kısmen katılıyorum: fark tick'in altında, etkisi ihmal edilebilir ama eşitlenebilir. |
| 5 | %10 durdurma eşiği aşılabiliyor | **Katılıyorum (raporlama hatası)** | Her blok 10.000 USDT ve sıfırlanmış zirveyle başlıyor; `chain()` bunları tek hesapmış gibi birleştiriyor. Deney 01'deki %36,3 düşüş tek bir hesabın düşüşü değil. Gerçek tek hesapta governor %10'da yeni riski durdururdu. Ayrıca blok sonundan sonra kapanan işlemler 1–2 günlük takvim örtüşmesi yaratıyor (bloklar 321–322 gün). |
| 6 | `.gitignore` `data/` | **Katılıyorum (acil, benim hatam)** | Doğrulandı: `src/dtb/data/` ve `tests/data/` hiç commit edilmemiş, GitHub'daki repoda yoklar. Denetçinin gördüğü ruff, mypy ve "eksik modül" hataları bundan kaynaklanıyor. Tam yerel kopyada `make check` 323 testle geçiyor. |
| 7a | Kalibrasyon örneği 3 işte kullanılıyor | **Katılıyorum (orta)** | Aynı `vaₙ` parçası kalibratörü kuruyor, payoff tahminine giriyor ve aday seçim skorunu üretiyor. Seçim skoru bu yüzden iyimser. |
| 7b | E ve F aynı iç skoru kullanıyor | **Kısmen katılıyorum** | Doğru, F'nin Kelly boyutlandırması, dolmayan emirler ve açık pozisyon kısıtı skora yansımıyor. Ancak bu bir tasarım sınırlaması, hata değil. Düzeltme yeni bir değerlendirme yöntemi gerektirir; önerim bunu raporda açıkça belirtmek. |
| 8a | Veri holdout başında kesilmiyor | **Katılıyorum (orta)** | 1m ve funding verisi kesilmiyor. Son bloğun backtest'i, holdout'tan önce açılan işlemleri Haziran 2026 fiyatlarıyla kapatıyor. Holdout etiket/model eğitimi için kullanılmadı, ama fiyatlarına dokunuldu. |
| 8b | Etiket bitişine göre filtre sonuca bağlı | **Katılıyorum (düşük–orta)** | `research_events` `label_end_time < holdout` ile filtreliyor. Hızlı TP/stop olanlar kalıyor, zaman aşımına gidenler düşüyor. Sonuçtan bağımsız kural `t + azami ufuk < sınır` olmalı. |
| 8c | `run_search` blokları sıra numarasıyla eşliyor | **Katılıyorum (gizli risk)** | Bir kol bir blokta sinyal üretemezse liste kısalır ve bloklar kayar. Mevcut deneylerde 8 adayın hepsinde 6 blok tam olduğu için sonuçlar etkilenmedi, ama kod hatalı. |
| 9 | `_x` ve sembol sırası | **Katılıyorum: sorun yok** | Sütunlar adla seçiliyor, sembol başına ayrı dosya okunuyor. Rapor da kanıt bulmamış. |

## Raporda olmayan ek bulgular

- **E1 (orta) Purge kuralı sonuca bağlı.** Dış `split` ve `inner_splits` da gerçek `label_end_time` ile temizliyor. Bu kural, sınırdan önce erken kapanan işlemleri tutup zaman aşımına gidenleri atıyor; 8b ile aynı seçim yanlılığı. Önerim: `t + azami ufuk` ile temizlemek.
- **E2 (düşük) Stres testinde karar maliyeti.** `decide()` limit girişte bile risk hesabında taker + kayma kullanıyor. Bu ihtiyatlı ve tutarlı, hata değil; yalnız raporda belirtilecek.
- **E3 (düşük) Funding değerlemesi.** Etiket ve backtest mark price yerine son 1m işlem kapanışını kullanıyor. İkisi tutarlı ama gerçekten sapıyor. Bunu düzeltmek mark-price verisindeki boşlukları ele almayı gerektirir; şimdilik raporda sınırlama olarak not edilecek.

## Kök nedenler

1. Backtest'te "bekleyen emir" durumu yok. Giriş, karar olayının içinde ileriye bakılarak çözülüyor.
2. Temizleme (purge) yalnız bölme fonksiyonlarında yapılıyor. Sonraki aşamalar verileri yeniden birleştirirken kuralı yeniden uygulamıyor.
3. "Dolum mum açılışında" varsayımı, mum içinde dolan limit emirler için yeniden düşünülmedi.
4. Zaman sınırı kuralları (funding, purge, holdout) tek yerde tanımlı değil, her modülde ayrı yazılmış.
5. Bloklar ayrı hesaplar olarak koşuluyor, ama rapor tek hesapmış gibi birleştiriyor.
6. Kök dizine sabitlenmemiş `.gitignore` deseni.

## Düzeltme planı (öncelik sırasıyla; mimari ve risk limitleri korunur, parametre değişmez)

0. **`.gitignore`:** `/data/` ve `/artifacts/` olarak sabitle. Eksik `src/dtb/data` ve `tests/data` dosyalarını commit et, temiz bir klonda `make check` çalıştır.
1. **Bekleyen emir:** Karar anında yalnız bilinen bilgiyle emir oluştur ve riski ayır. Giriş dolumunu, dolmamayı ve süre aşımını kendi zamanlarında ayrı olay olarak işle. Komisyon ve pozisyon dolumda deftere yazılsın. Aynı andaki emirler sembol sırasına göre deterministik işlensin.
2. **Limit dolum mumu:** Dolum mumunda yalnız stop kontrol edilir (ihtiyatlı); TP aynı mumda görülürse kâr sayılmaz, işlem belirsiz olarak işaretlenir ve TP bir sonraki mumdan itibaren aranır. Aynı kural etiketlemede de uygulanır.
3. **Zaman sınırları tek modülde:** `t + azami ufuk < sınır` kuralı dış split, iç split, yön-OOF birleştirme, meta-fit/kalibrasyon ve holdout için ortak olsun. Funding kuralı `giriş < funding < çıkış` olsun ve etiket ile backtest aynı fonksiyonu kullansın.
4. **Holdout kesimi:** 1m, funding ve 1h verisi okunurken `holdout_start`'ta kesilsin. Holdout'tan önce açılıp sonra kapanacak işlemler zorla kapatılmasın; bu kararlar hiç alınmasın.
5. **Kalibrasyonun ayrılması:** Son iç parça ikiye bölünsün: ilk yarı kalibrasyon ve payoff, ikinci yarı aday seçim skoru. Bu parametre değil, değerlendirme düzeltmesi.
6. **Raporlama:** Bağımsız blok raporu korunsun. Ek olarak sermaye, zirve, açık pozisyonlar ve gün/hafta limitlerini bloklar boyunca taşıyan tek hesap raporu eklensin. Risk retleri alt gerekçesiyle kaydedilsin. `run_search` blokları kimlik ve tarihle eşlesin.
7. **Testler:** Denetçinin 7 testi `tests/audit/` altına aynen eklenir ve beklenen değerleri değiştirilmez. Her düzeltme için ek birim testleri yazılır. Sonra tüm testler çalıştırılır.
8. **Yeniden koşum:** Deney 01 (5 seed, 3 stres) ve Deney 02 (8 aday) aynı ayarlarla yeniden koşulur ve eski sonuçlarla yan yana karşılaştırılır. Holdout kapalı, canlı mod kapalı.

Not: 1. ve 6. düzeltmeler işlem sayısını ve sonuçları değiştirecek. Bu kârlılık ayarı değil, simülasyonun doğruluk düzeltmesi.
