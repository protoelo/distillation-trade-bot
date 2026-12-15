V1.1 / TEK ÖĞRENCİ MODELİ / RL YOK

Distillation Trade Bot  
10/10 Planı ve MVP

HMM Teacher + LightGBM Student + Meta-Label + Half-Kelly

14 Aralık 2026 • İki kişilik ekip • Revize uygulama planı

## Yönetici özeti

Amaç, Binance USDⓈ-M perpetual piyasasında BTCUSDT ve ETHUSDT için maliyetler sonrası ölçülebilir işlem avantajı arayan, deterministik ve denetlenebilir bir bot geliştirmektir. HMM öğretmen, tek LightGBM öğrenci katmanı, Meta-Label ve Half-Kelly mimarisi korunur. CatBoost ve RL ilk sürüm kapsamı dışındadır.

Önce tek LightGBM baseline ile maliyetli MVP kurulur. Öğretmen-öğrenci aktarımı, meta filtre ve Half-Kelly ayrı deneylerle doğrulanır; katkısı kanıtlanmayan katman üretimde zorunlu tutulmaz. Tek öğrenci, tek algoritma ailesi demektir; rejim ve yön için ayrı hedef başlıkları olabilir.

| **Tasarım kararı** | **V1.1 kapsamı**                                               |
|--------------------|----------------------------------------------------------------|
| **Piyasa / zaman** | BTCUSDT, ETHUSDT; 1 saat karar, 1 dakika dolum simülasyonu     |
| **Öğrenme**        | Sınırlı ufuklu HMM → LightGBM; OOF eğitim                      |
| **Karar / boyut**  | Kalibre Meta-Label, net EV filtresi, ihtiyatlı Half-Kelly      |
| **Güvenlik**       | Portföy limitleri, Risk Governor, borsa stopları, mutabakat    |
| **Süre**           | 4–6 hafta yazılım hedefi; eğitim ve nihai gözlem hariç         |
| **Canlı geçiş**    | Yalnızca test kapıları geçilirse; mikro-canlı, sonra ölçekleme |

## Tasarım değerlendirmesi: 96/100

Önceki değerlendirmedeki düzeltilmiş tek öğrenci tasarımı 96/100: düşük karmaşıklık, denetlenebilir kararlar ve güçlü doğrulama disiplini. Puan öznel tasarım notudur; kâr olasılığı veya gerçekleşmiş performans değildir. Henüz kod, eğitim ve backtest sonuçları yoktur. 10/10 başlığı kalite hedefidir, kâr garantisi değildir.

BÖLÜM 02

# Sistem mimarisi

Tek karar hattı; eğitim ve üretim birbirinden ayrılmıştır.

## Offline eğitim ve model paketleme

| **Aşama**           | **İşlev**                                                             |
|---------------------|-----------------------------------------------------------------------|
| **01 Geçmiş veri**  | Ham arşiv, UTC zamanları, veri kalite kontrolü; fold bazlı fit.       |
| **02 HMM Teacher**  | Sınırlı geleceğe bakan rejim olasılıkları; sadece eğitim hedefi.      |
| **03 Tek öğrenci**  | LightGBM rejim tahmini; ayrı yön hedefleri.                           |
| **04 OOF katmanı**  | Kronolojik tahminler, meta-label ve kalibrasyon.                      |
| **05 Model paketi** | Versiyonlu modeller, feature şeması, eşikler, maliyet ve config hash. |

## Online karar döngüsü

|        | **Piyasa verisi → Feature Engine**                         |
|--------|------------------------------------------------------------|
| **01** | Kapanmış 1h mumlar, geçmişe uygun funding ve veri tazeliği |

↓

|        | **LightGBM Student**                          |
|--------|-----------------------------------------------|
| **02** | Rejim olasılıkları ve long/short yön skorları |

↓

|        | **Meta-Label → EV**                                         |
|--------|-------------------------------------------------------------|
| **03** | Kalibre net kâr olasılığı, net beklenti, işlem yok seçeneği |

↓

|        | **Half-Kelly → Risk Governor**                             |
|--------|------------------------------------------------------------|
| **04** | Risk bütçesi, stop mesafesi, portföy ve kaldıraç tavanları |

↓

|        | **Execution → Borsa → Monitoring**                        |
|--------|-----------------------------------------------------------|
| **05** | Emir durum makinesi, stop doğrulama, olay bazlı mutabakat |

Backtest, testnet, shadow ve canlı aynı feature, karar, boyutlandırma ve risk fonksiyonlarını çalıştırır. Veri ve dolum adaptörleri değişir; aynı kod, aynı gerçekleşen dolumu garanti etmez. HMM hiçbir canlı girdiye veya emir yoluna bağlanmaz.

BÖLÜM 03

# Veri, etiket ve simülasyon

## Veri sözleşmesi

| **Veri**                        | **Kullanım / kural**                                                           |
|---------------------------------|--------------------------------------------------------------------------------|
| **1 saat OHLCV**                | Karar ve feature; kapanmadan kullanma. UTC, tekrar/boşluk kontrolü.            |
| **1 dakika OHLCV / mark price** | Etiket ve fill sırası, stop ve likidasyon kontrolü; karar feature’ı değildir.  |
| **Funding / OI**                | Gerçek ödeme zamanı; OI ve long/short yalnızca erişilebilir geçmiş yeterliyse. |
| **Spread / işlem verisi**       | Varsa tarihsel bid/ask ve işlem akışı; yoksa ihtiyatlı dolum varsayımı.        |
| **Veri sürümü**                 | Parquet manifest, kaynak, checksum, sembol ve available_at zaman damgası.      |

## Triple-barrier etiketleme

- Karar t anında kapanmış mumdan üretilir. Giriş fiyatı t sonrasındaki yürütülebilir fiyattır; aynı kapanıştan garantili fill varsayılmaz.

- Üst/alt bariyerler yalnızca t anında bilinen volatiliteyle; maksimum tutma süresi H önceden tanımlanır. Long ve short maliyetleri ayrı modellenir.

- 1 dakikalık mumda iki bariyer birden görülür ve sıra bilinmezse stop önce varsayılır veya örnek belirsiz olarak işaretlenir. Zaman aşımı gerçek çıkış getirisiyle etiketlenir.

- Meta-label: seçilen yönün gerçekleşen net PnL’si pozitifse 1, değilse 0. Sıfır sonuçlar ayrı raporlanır; Kelly için sıfır-kayıp varsayımı kullanılmaz.

## Maliyet ve dolum gerçekçiliği

Komisyon iki yönde, gerçek funding zamanında ve işaretine göre; spread, kayma, gecikme, kısmi dolum, tick/step size, minimum notional ve mark-price bakım marjı/likidasyon modellenir. Başlangıçta market emir simülasyonu; limit fill için dokunma tek başına yeterli değildir. Funding sabit 8 saat kabul edilmez. \[3\]

Temel maliyet + 1,5× ve 2× maliyet stres koşulları; ani fiyat sıçramaları ve bağlantı kaybı da senaryolara eklenir. Her fill muhasebesi elle hesaplanmış örnekle doğrulanır.

BÖLÜM 04

# Öğretmen, tek öğrenci ve kalibrasyon

## 1. HMM ve gelecek sızıntısı kontrolü

Her fold’da scaler ve HMM yalnızca eğitim verisine fit edilir. Rejim hedefi q(t) = P(zₜ \| x₁:ₜ₊ₕ) şeklinde sınırlı ufuklu smoothing ile üretilir; h için 12 saat bir araştırma başlangıcıdır. Eğitim sınırını aşan hedefler çıkarılır. HMM durumları eğitim özelliklerine göre hizalanır; rejim numarası fold’lar arasında sabit anlam taşımaz.

## 2. LightGBM öğrenci eğitimi

K rejimin her biri için \[0,1\] hedefli LightGBM native cross_entropy modeli kullanılır. Çıktılar toplamı 1 olacak şekilde normalize edilir; sıfır toplam veya geçersiz çıktı güvenli biçimde reddedilir. Standart multiclass sınıf etiketine soft vektör verilmez. \[1\]

Rejim olasılığı yön veya kâr olasılığı değildir. Ayrı long/short yön modelleri triple-barrier net sonuçlarını tahmin eder. Bu modellere yalnızca geçmiş feature’lar ve OOF öğrenci rejim tahminleri girer; öğretmen olasılığı asla feature olmaz.

## 3. Yön seçimi ve işlem yapmama

Long ve short adaylarının karşılaştırılabilir net sonuç skorları aynı etiket ve risk tanımıyla üretilir. Minimum skor ve fark eşiği iç doğrulamada belirlenir; test döneminde ayarlanmaz.

Yön = long / short / flat; eşikler yalnızca iç doğrulamada seçilir.

Aday yön, geçerli skorlar ve fark eşiği sağlanırsa seçilir; aksi halde flat. Rejim olasılıkları, yön skorları, skor farkı, volatilite ve maliyet tahmini meta-model girdileridir. Tek öğrenci hatası kalibrasyon, belirsizlik ve risk kontrolleriyle sınırlandırılır; bunlar doğru tahmini garanti etmez.

## 4. Kronolojik OOF ve kalibrasyon

Her outer fold içinde iç walk-forward ile öğrenci tahminleri üretilir; bu tahminlerle yön modellerinin OOF çıktıları, ardından meta-model eğitim örnekleri oluşturulur. Meta-modelin kendi OOF çıktıları veya daha sonraki ayrı kalibrasyon dilimiyle Platt/isotonic fit edilir. Aynı örnek hem model fit hem kalibrasyon için kullanılmaz.

Brier score, log loss, kalibrasyon eğrisi ve rejim bazlı güvenilirlik ölçülür. Isotonic az örnekte aşırı uyum gösterebilir; Platt başlangıç referansıdır. Meta-model tek LightGBM, lojistik regresyon challenger; ikinci meta-model zorunlu değildir. \[2\]

BÖLÜM 05

# İşlem kararı ve Half-Kelly

## Net avantaj filtresi

Meta-model p = P(net PnL \> 0 \| aday yön, mevcut bilgi) tahmin eder. G = pozitif net getirilerin ortalaması, L = negatif net getirilerin mutlak ortalamasıdır; ikisi aynı notional veya aynı risk birimiyle ölçülür. Sıfır getiriler varsa p₊ ve p₋ ayrı hesaplanır.

EV_net = p₊ × G − p₋ × L

Net EV ihtiyatlı hata marjını aşmıyorsa işlem yok. Komisyon ve funding G/L içinde yer alıyorsa tekrar düşülmez. Payoff ve olasılık dağılımları sadece sonucu kapanmış örneklerden, rejime göre ve gerekirse havuzlanmış geçmişten tahmin edilir.

## Half-Kelly: risk bütçesi, notional değil

İki sonuçlu yaklaşık modelde b = G/L. p ve b için ihtiyatlı alt tahminler (p_alt, b_alt) kullanılır; belirsizlik büyükse f sıfıra çekilir. Değişken getiriler ve kuyruk kayıpları nedeniyle bu formül yaklaşık bir boyutlandırıcıdır.

f_risk = 0,5 × max(0, p_alt − (1 − p_alt) / b_alt)

Örnek: p_alt = 0,58 ve b_alt = 1,50 ise f_risk = 0,15. Bu teorik %15 kayıp bütçesidir; doğrudan pozisyona çevrilmez. Sert işlem riski ve portföy limitleri önce uygulanır. Sıfır sonuç anlamlıysa iki sonuçlu formül yerine koşullu nonzero olasılık ve net EV veya ampirik log-growth kıyaslanır.

risk_budget = equity × min(f_risk, işlem_risk_limiti, kalan_portföy_riski)

notional = min(risk_budget / d_stress, kalan_notional_limiti, volatilite_tavanı)

d_stress: stop mesafesi + çıkış/giriş maliyeti + ihtiyatlı gap/kayma tamponu (notional oranı). Bu tahmini risk olup maksimum kaybı garanti etmez. Negatif/NaN d, yetersiz veri, geçersiz marj veya min notional altında kalan emir reddedilir. Lot aşağı yuvarlanır.

## Sayısal boyutlandırma örneği

| **Girdi**                     | **Örnek**                                                         |
|-------------------------------|-------------------------------------------------------------------|
| **Sermaye / işlem riski**     | 1.000 USDT / %0,25 = 2,50 USDT                                    |
| **Stresli stop mesafesi**     | %1,25 (maliyet ve tampon dahil)                                   |
| **Risk temelli üst notional** | 2,50 / 0,0125 = 200 USDT                                          |
| **Nihai emir**                | Portföy/volatilite/lot/marj kontrollerinden sonra en çok 200 USDT |

Kelly’nin yarısı, varyansın kesin olarak yarısı demek değildir. İlk sürümde parametre sayısı sınırlı tutulur; Kelly’ye karşı sabit risk referansı zorunludur.

BÖLÜM 06

# Risk Governor ve güvenli emir yönetimi

Aşağıdaki değerler başlangıç araştırma sınırlarıdır; kullanıcı tarafından belirlenmiş risk iştahı veya optimal sonuç değildir. Testten önce sabitlenir.

| **Kontrol**         | **Önerilen başlangıç**                                            |
|---------------------|-------------------------------------------------------------------|
| **Brüt kaldıraç**   | Toplam brüt notional / equity ≤ 2x; mikro-canlı ≤ 1x.             |
| **İşlem riski**     | %0,25; %0,50 yalnızca önceden tanımlı araştırma varyantı.         |
| **Portföy riski**   | Toplam stresli açık stop riski ≤ %0,75; aynı yön BTC+ETH ≤ %0,50. |
| **Kayıp limitleri** | Günlük %1,5; haftalık %4; drawdown uyarı %5, durdurma %10.        |
| **Margin / stop**   | Isolated; borsa tarafında doğrulanmış koruyucu stop.              |
| **Risk azaltma**    | Yeni risk yasak; reduce-only / uygun kapanış modu engellenmez.    |

Gün/hafta sınırı UTC; mark-to-market equity, gerçekleşmiş ve gerçekleşmemiş PnL, funding ve ücretler dahil. Drawdown, dış nakit hareketlerinden arındırılmış zirve equity’ye göre. Bekleyen emirler ve açık pozisyonlar birlikte risk bütçesine dahil edilir. Kayıp limitleri gap durumunda aşılabilir.

## Emir durum makinesi

| **Olay**                     | **Zorunlu davranış**                                                               |
|------------------------------|------------------------------------------------------------------------------------|
| **Emir cevabı belirsiz**     | Kalıcı clientOrderId ile sorgula; teyit olmadan tekrar gönderme.                   |
| **Kısmi dolum / stop reddi** | Gerçek dolum kadar koruma; teyit yoksa yeni girişleri durdur, riski azalt.         |
| **Veri/API kopması**         | Yeni giriş kapalı; var olan borsa stoplarını koru; reconnect + REST sync.          |
| **Restart / uyuşmazlık**     | Bakiye, açık emir, pozisyon ve fill’leri yeniden oluştur; çözülene dek flat-entry. |
| **Kill switch**              | Yeni girişleri iptal et; uygun reduce-only kapanış ve kapanışı doğrula.            |

User data stream olaylarında ve her emir öncesi mutabakat; ayrıca periyodik REST (ör. 30–60 sn, rate-limit uyumlu). SQLite işlemsel kayıt, durum geçişleri ve recovery için; Parquet geçmiş veri içindir. API anahtarları minimum yetki, IP kısıtlı, çekim kapalı; testnet ve canlı ayrı. Stop-loss sunucu tarafındadır, dolum garantisi değildir.

BÖLÜM 07

# Ablation ve istatistiksel doğrulama

Tüm kollar aynı dönem, maliyet, feature erişimi ve karşılaştırılabilir risk bütçesiyle çalışır. Sabit risk kollarında stop mesafesine göre aynı risk birimi kullanılır. Al-tut ve flat de ayrı referans raporlanır.

| **Kol** | **Yapı**                          | **Ölçülen katkı**                 |
|---------|-----------------------------------|-----------------------------------|
| **A**   | Momentum + sabit risk             | Basit referans                    |
| **B**   | LightGBM + sabit risk             | ML baseline                       |
| **C**   | LGBM + geçmiş filtreli HMM rejimi | Distillation dışı rejim referansı |
| **D**   | Distilled LightGBM + sabit risk   | C’ye karşı öğretmen katkısı       |
| **E**   | D + Meta-Label/EV + sabit risk    | Filtre katkısı (D)                |
| **F**   | E + Half-Kelly                    | Boyutlandırma katkısı (E)         |
| **G**   | C + Meta-Label/EV + Half-Kelly    | Tam sistemde öğretmen katkısı (F) |

## Test protokolü

Outer purged walk-forward + iç model seçimi; purge gerçek etiket bitişi ve öğretmen ufkuna göre, embargo bağımlılık/örtüşmeye göre belirlenir. İki sembol aynı zaman sınırlarıyla ayrılır. Son holdout kazanan seçildikten sonra bir kez açılır; başarısızsa yeni bağımsız veri gerekir.

Tüm denemeler kayıtlı; en az 5 seed (stokastik modeller için), sınırlı hiperparametre bütçesi. DSR çoklu deneme düzeltmesi; PBO hizalı strateji getiri matrisi ve CSCV ile araştırma verisinde, kronolojik OOS ayrıca korunur. Blok bootstrap ile net farkın güven aralığı ve seri bağımlılık ölçülür. \[4,5\]

Kural: D, C’ye; E, D’ye; F, E’ye; F ise G’ye karşı kıyaslanır. İyileşme maliyet sonrası ve karşılaştırılabilir riskte kanıtlanmazsa daha sade kol seçilir. Final holdout model seçmek için kullanılmaz. Tüm kollar aynı aday yön kuralları, maliyet ve risk limitleri altında ölçülür. D ile C arasındaki fark sadece rejim bilgisinin elde edilme yöntemidir; F/G aynı meta ve boyutlandırma protokolünü kullanır.

BÖLÜM 08

# Teknoloji ve paralel geliştirme

| **Katman**          | **Araç / karar**                                        |
|---------------------|---------------------------------------------------------|
| **Dil ve veri**     | Python 3.11+, Polars, Parquet; canlı state SQLite       |
| **Modeller**        | hmmlearn, LightGBM, scikit-learn                        |
| **Borsa / çalışma** | Tek USDⓈ-M adaptörü; REST + WebSocket, Docker, VPS      |
| **Config / deney**  | YAML, Pydantic, JSON/CSV, Git hash, veri/model manifest |
| **CI / güvenlik**   | pytest, GitHub Actions, ruff, gitleaks, sürüm kilidi    |
| **İzleme**          | Yapılandırılmış log + Telegram; dashboard sonraya       |

## Repo düzeni ve sorumluluklar

| **Kişi 1 — Quant & ML**                     | **Kişi 2 — Trading Engineer**            |
|---------------------------------------------|------------------------------------------|
| **data/, features/, labeling/**             | engine/, costs/, execution/              |
| **models/teacher, student_lgbm, direction** | sizing/, risk/, monitoring/              |
| **models/meta, calibration**                | state/ (SQLite), deployment/             |
| **validation/ (fold, metrics, ablation)**   | tests/ (fill, recovery, fault injection) |

## 4–6 haftalık yazılım hedefi (eğitim ve gözlem hariç)

| **Hafta** | **Quant & ML**               | **Trading Engineer**         |
|-----------|------------------------------|------------------------------|
| **1**     | Veri, schema, feature        | Arayüz, motor, muhasebe      |
| **2**     | Triple-barrier, baseline     | Maliyet, fill, risk iskeleti |
| **3**     | HMM + LightGBM               | Kelly, portföy limitleri     |
| **4**     | OOF meta + kalibrasyon       | API, emir state, stop        |
| **5**     | Ablation ve sızıntı testleri | Testnet, shadow, recovery    |
| **6**     | Nihai entegrasyon / düzeltme | Entegrasyon, fault injection |

İlk iki gün Bar, Signal, Order, Fill, Position ve timestamp sözleşmeleri dondurulur. Her PR diğer kişi tarafından incelenir; risk ve execution testleri olmadan merge yok. Ortak feature ve fold altyapısı tekrar yazılmaz. 4–6 hafta, düzenli çalışma ve Python deneyimi varsayımıdır; garanti değildir. Eğitim ve gözlem ayrıca yürütülür.

BÖLÜM 09

# Kapılar, izleme ve nihai değerlendirme

## Canlıya geçiş kapıları

| **Kapı**         | **Geçiş koşulu**                                                                                              |
|------------------|---------------------------------------------------------------------------------------------------------------|
| **MVP**          | Tek LightGBM, maliyetli motor, veri/etiket testleri; 1–2 hafta testnet ve 2 hafta MVP shadow paralel.         |
| **Model seçimi** | Ablation + OOS; nihai aday dondurulur, tek seferlik holdout geçilir.                                          |
| **Final shadow** | Seçilen modelle 4–8 hafta veya daha uzun; yeterli işlem ve farklı rejim; fill, risk, drift sapması incelenir. |
| **Mikro-canlı**  | Erişim ve yerel düzenleme kontrolü; küçük kaybedilebilir tutar, 1x tavan; en az 4–8 hafta gözlem.             |
| **Ölçekleme**    | Yalnız canlı net avantaj, risk ve operasyon kanıtıyla; altı sembol için yeniden doğrulama.                    |

## Önceden dondurulacak araştırma eşikleri

| **Metrik**                       | **Başlangıç hedefi**                                       |
|----------------------------------|------------------------------------------------------------|
| **Net EV / Sharpe / Sortino**    | Pozitif / ≥ 1,5 / ≥ 2 (günlük equity getirisi, 365 gün)    |
| **Profit factor / max drawdown** | ≥ 1,3 / ≤ %10                                              |
| **DSR / PBO**                    | ≥ 0,95 / ≤ %20 (yeterli deneme ve veri varsa)              |
| **Stres / güvenlik**             | 1,5–2× maliyet; 0 kritik risk ihlali, 0 çözümsüz mutabakat |
| **Kalibrasyon / belirsizlik**    | Brier/log loss referanstan iyi; blok bootstrap net farkı   |

Örneklem yeterliliği, işlem sayısı ve kapsanan rejimler başlangıçta belirlenir; eksik kanıt varsa kapı geçilmez. Drift: feature dağılımı, kalibrasyon, fill maliyeti ve net EV. İhlalde yeni girişleri durdur; yeniden eğitim yalnız offline ve yeni doğrulama sonrası. Eski model otomatik olarak güvenli sayılmaz.

## 96/100 — Tasarım puanı

Strateji 19/20 · doğrulama 19/20 · risk 19/20 · geliştirme 14/15 · canlı mimari 15/15 · bakım 10/10. Puan koşullu ve özneldir; gerçekleşmiş kâr veya başarı olasılığı değildir. Finansal danışmanlık değildir.

BÖLÜM 10

# Kırmızı çizgiler ve kaynaklar

## Değişmez kurallar

- Öğretmenin geleceği gören hedefleri sadece offline eğitimde kullanılır; tüm dönüşümler fold içinde fit edilir.

- Son holdout yalnız bir kez; model/threshold değişirse yeni bağımsız test gerekir.

- Net maliyetli sonuç dışında hiçbir strateji performansı geçiş kanıtı değildir.

- Her emir Risk Governor üzerinden geçer; risk azaltma yolu da test edilir.

- Çekim kapalı, IP kısıtlı, ayrı anahtarlar; gizli bilgi loglarda veya repoda bulunmaz.

- Model/konfigürasyon değişiklikleri versiyonlanır; otomatik canlı öğrenme yoktur.

- Erişim ve yerel düzenleme doğrulanmadan, test kapıları geçilmeden gerçek para kullanılmaz.

## Planın dayandığı belgeler

Distillation Trade Bot — 10/10 Planı ve MVP (Meta-Label + Half-Kelly), Aralık 2026, yüklenen 9 sayfalık plan.

Distillation Trade Bot — 10/10 Hibrit Planı ve MVP (LightGBM + CatBoost + Meta-Label/Half-Kelly + RL Danışman), Aralık 2026, yüklenen 9 sayfalık plan.

Distillation Trade Bot — 10/10 Planı ve MVP, 11 Aralık 2026, yüklenen 10 sayfalık orijinal RL planı.

Önceki karşılaştırma ve 11 hata düzeltmesi; tek öğrencili V1.1 için OOF, net EV, risk birimi ve operasyon güvenliği tanımları korunmuştur. V1.2 çift öğrenci belgesi sayfa düzeni için temel alınmıştır.

## Teknik başvuru kaynakları

\[1\] LightGBM – Parameters, cross-entropy objective. https://lightgbm.readthedocs.io/en/stable/Parameters.html

\[2\] scikit-learn – Probability calibration. https://scikit-learn.org/stable/modules/calibration.html

\[3\] Binance – Futures funding rates and funding interval information. https://www.binance.com/en/support/faq/detail/360033525031

\[4\] Bailey & López de Prado (2014), The Deflated Sharpe Ratio. https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551

\[5\] Bailey, Borwein, López de Prado & Zhu, The Probability of Backtest Overfitting. https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2326253

Sonuç: Yapay zekâ tahmin eder; matematik pozisyonu belirler; risk motoru sermayeyi korur. Hiçbir bileşen kanıt olmadan üretimde zorunlu kabul edilmez.
