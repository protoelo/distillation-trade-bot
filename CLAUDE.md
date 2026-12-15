# CLAUDE.md — Distillation Trade Bot V1.1

Bu dosya, bu repoda çalışan her yapay zekâ ajanı için kalıcı talimattır. Her oturumun başında oku.
Bir kural ile kullanıcının isteği çelişirse dur ve sor; kendi başına karar verme.

## Proje özeti

Binance USDⓈ-M perpetual piyasasında BTCUSDT ve ETHUSDT için, maliyetler sonrası ölçülebilir avantaj arayan,
deterministik ve denetlenebilir bir işlem botu. Mimari:

HMM öğretmen (yalnızca offline eğitim hedefi) → tek LightGBM öğrenci (rejim) → long/short yön modelleri
→ kalibre Meta-Label → net EV filtresi → ihtiyatlı Half-Kelly → Risk Governor → Execution.

- Karar zamanı: kapanmış 1 saatlik mum. Dolum, stop ve etiket simülasyonu: 1 dakikalık mum.
- CatBoost, RL ve canlı (online) öğrenme bu sürümde YOKTUR. Önerme, ekleme.
- Ana referans belge: `docs/plan/Distillation_Trade_Bot_V1_1_plan.md` (V1.1 planının Markdown hali).
  Belge ile bu dosya çelişirse sor.

## Değişmez kurallar (kırmızı çizgiler)

1. **Gelecek sızıntısı yok.**
   - t anındaki her hesap yalnızca `available_at <= t` olan veriyi kullanır. Kapanmamış mum kullanılmaz.
   - Scaler, HMM, LightGBM ve kalibratör dahil her `fit`, yalnızca o fold'un eğitim verisine yapılır.
   - Funding gerçek ödeme zamanında bilinir hale gelir; sabit 8 saat varsayılmaz.
2. **Öğretmen izole kalır.** `dtb.models.teacher` yalnızca offline eğitim hedefi üretir. Hiçbir feature'a,
   model paketine, `execution/`, `risk/`, `sizing/` veya `deployment/` koduna girmez ve oralardan import edilmez.
3. **Holdout kutsaldır.** Son holdout yalnızca `run_final_holdout()` ile, bir kez ve insan kararıyla açılır.
   Holdout'a erişen başka bir yol yazma.
4. **Kalibrasyon ayrı veriyle yapılır.** Aynı örnek hem model fit hem kalibrasyon için kullanılmaz.
5. **Her emir Risk Governor'dan geçer.** Reduce-only ve risk azaltan kapanış yolu hiçbir limit tarafından
   engellenmez.
6. **Belirsiz emirde tekrar gönderim yok.** Emir cevabı belirsizse `clientOrderId` ile sorgula; teyit olmadan
   aynı emri tekrar gönderme.
7. **Aynı karar kodu her yerde.** Backtest, testnet, shadow ve canlı aynı `decide()`, boyutlandırma ve risk
   fonksiyonlarını çalıştırır. Sadece veri ve emir adaptörleri değişir. Moda göre dallanan iş mantığı yazma.
8. **Gizli bilgi yok.** API anahtarı, secret veya token koda, teste, loga, commit'e veya çıktıya yazılmaz.
   Anahtarlar yalnızca `.env` içinden okunur. Canlı anahtarlarla asla çalışma; borsa işleri mock, kayıtlı
   örnek cevap (fixture) veya testnet ile yapılır.
9. **Sayılar config'te durur.** Risk limitleri, maliyetler, eşikler ve ufuklar `config/*.yaml` içindedir. Koda
   sabit olarak gömme.
10. **Canlı mod kapalıdır.** `allow_live: false` iken canlı mod başlatılamaz. Bu bayrağı değiştirme.

## Başlangıç risk sınırları (config/base.yaml ile aynı olmalı)

| Kontrol | Değer |
| --- | --- |
| Brüt kaldıraç | ≤ 2x (mikro-canlı ≤ 1x) |
| İşlem riski | %0,25 |
| Portföy stresli açık risk | ≤ %0,75; aynı yön BTC+ETH ≤ %0,50 |
| Kayıp limitleri | günlük %1,5 · haftalık %4 · DD uyarı %5 · DD durdurma %10 |
| Margin | isolated; borsa tarafında doğrulanmış koruyucu stop |

## Teknoloji

- Python 3.11+. Veri: **Polars** (pandas kullanma) + Parquet. Canlı durum: SQLite.
- Modeller: hmmlearn, LightGBM, scikit-learn. Config: YAML + Pydantic v2.
- Borsa: kendi ince USDⓈ-M adaptörümüz (httpx + websockets). Uç noktaları ve parametreleri yalnızca
  `docs/binance/` altındaki dokümandan al; bellekten uç nokta yazma, dokümanda yoksa sor.
- Log: structlog (JSON). Bildirim: Telegram (yalnızca bildirir, komut almaz).
- Para ve miktar hesapları `Decimal`. Tüm zamanlar timezone-aware UTC.
- Yeni bağımlılık eklemeden önce sor. Eklenen her bağımlılığın sürümü kilitlenir.

## Klasör düzeni ve sahiplik

```
src/dtb/
  contracts/      # ORTAK — Bar, Signal, Order, Fill, Position. İki kişinin onayı olmadan değiştirme.
  config/         # ORTAK — Pydantic ayarlar, config_hash
  data/           # K1 — indirme, manifest, kalite kontrol
  features/       # K1 — feature engine, feature_schema.json
  labeling/       # K1 — triple-barrier
  models/
    teacher/      # K1 — HMM (yalnızca offline)
    student_lgbm/ # K1
    direction/    # K1
    meta/         # K1 — meta-model, EV
    calibration/  # K1
  validation/     # K1 — folds, research_bt, stats, ablation
  engine/         # K2 — arayüzler, BacktestRunner, ledger, fill_sim
  costs/          # K2
  sizing/         # K2 — Half-Kelly, FixedRiskSizer
  risk/           # K2 — Risk Governor
  execution/      # K2 — borsa adaptörü, emir durum makinesi, koruyucu stop
  state/          # K2 — SQLite store, mutabakat
  monitoring/     # K2
  deployment/     # K2 — runner, Docker
config/           # YAML dosyaları
tests/            # birim testler; tests/leakage/, tests/fault_injection/
docs/             # plan, binance dokümanı, runbook
data/, artifacts/ # git dışında
```

K1 = Kişi 1 (Quant & ML), K2 = Kişi 2 (Trading Engineer). Görev sana hangi klasörü veriyorsa onun dışındaki
dosyalara dokunma. Başka klasörde değişiklik gerekiyorsa dur ve sor.

## Çalışma biçimi

1. **Önce plan.** Kod yazmadan önce kısa bir plan yaz: hangi dosyalar, hangi fonksiyonlar, hangi testler.
   Onay bekle.
2. **Küçük adımlar.** Bir görev = bir modül + testleri. Kapsam büyüyorsa böl ve söyle.
3. **Test zorunlu.** Testi olmayan kod tamamlanmış sayılmaz. Görevde verilen el hesabı vakaları testlere
   birebir girer; beklenen değerleri testi geçirmek için asla değiştirme. Uyuşmazlık varsa dur ve raporla.
4. **Bitirmeden önce** `make check` çalıştır (ruff check, ruff format --check, mypy, pytest) ve çıktıyı
   göster. Çıktı göstermeden "tamamlandı" deme.
5. **Sessiz düzeltme yok.** Geçersiz girdi (NaN, negatif mesafe, sıfır toplam olasılık, uyuşmayan şema)
   açık bir istisna veya enum ret nedeniyle döner.
6. **Determinizm.** Rastgelelik kullanan her yerde seed parametresi var. Aynı girdi + aynı seed = aynı çıktı.
7. **Deney kaydı.** Her deney `artifacts/experiments/<tarih>_<config_hash>/` altına config, seed, veri manifest
   hash'i, git commit ve sonuçlarla kaydedilir. Başarısız denemeler de silinmez.
8. **Emin değilsen sor.** Finansal hesap, zaman hizalaması veya borsa davranışı konusunda varsayım yapman
   gerekiyorsa varsayımı açıkça yaz ve onay iste.

## Kod stili

- Tip ipuçları zorunlu; `mypy --strict` temiz olmalı.
- Fonksiyonlar saf (pure) olsun; G/Ç (dosya, ağ, saat) kenar katmanlarda kalsın. Saat `Clock` arayüzünden gelir,
  `datetime.now()` doğrudan çağrılmaz.
- Docstring'ler kısa ve Türkçe olabilir; formül uygulayan fonksiyonlarda denklem docstring'de yazılı olsun.
- Yorum satırı "ne"yi değil "neden"i anlatır.

## Yapma listesi

- Öğretmen olasılıklarını feature yapma.
- Test dönemine bakarak eşik veya hiperparametre ayarlama.
- `contracts/`, `CLAUDE.md` veya `allow_live` bayrağını değiştirme.
- Gerçek ağ çağrısı yapan test yazma.
- Sonuçları güzelleştirmek için maliyetleri, stres çarpanlarını veya testleri gevşetme.
- Bir yatırım tavsiyesi veya kâr beklentisi yazma; bu bir araştırma ve yazılım projesidir.
