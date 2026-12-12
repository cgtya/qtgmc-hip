# `qtgmc-hip` Kullanım ve Ayar Rehberi (Çözünürlük & İçerik Türüne Göre)

Bu rehber, **`qtgmc-hip`** (AMD ROCm/HIP & NVIDIA CUDA GPU Deinterlacer) üzerinde farklı çözünürlüklerdeki (SD / 720p / 1080p / 4K) ve farklı içerik türlerindeki videolar için hangi presetlerin ve detaylı parametrelerin en iyi sonucu verdiğini, yapılan gerçek ölçüm ve görsel testlere dayanarak özetler.

### Derleme (AMD ROCm ve NVIDIA CUDA)
```bash
# AMD ROCm (RDNA 1-4 fat binary + RDNA 4 native):
cmake -B build -G Ninja
cmake --build build -j

# NVIDIA CUDA (Turing/Ampere/Ada/Hopper/Blackwell - ROCm gerektirmez!):
cmake -B build-cuda -G Ninja -DQTGMC_BACKEND=CUDA
cmake --build build-cuda -j
# Tek RTX kart için hızlı derleme örneği (ör. RTX 40xx Ada = 89, RTX 50xx = 120):
cmake -B build-cuda -G Ninja -DQTGMC_BACKEND=CUDA -DCMAKE_CUDA_ARCHITECTURES="native"
```

> **Önemli Not — Alan Sırası (`--order`) ve Çıkış Kare Hızı (`--fps-divisor`):**
> - Yayınların büyük çoğunluğu (DVD, HDV, 1080i TV, Blu-ray) **TFF (`--order tff`)**, standart DV / MiniDV kasetler ise **BFF (`--order bff`)** olur. Hareketler ileri-geri zıplıyorsa `--order bff` deneyin.
> - Varsayılan `--fps-divisor 1` **çift kare hızı** (25i → 50p, 29.97i → 59.94p) üretir; en akıcı hareket budur. Orijinal kare hızında kalmak (25p / 29.97p) isterseniz `--fps-divisor 2` ekleyin.
> - Kalite karşılaştırması veya arşivleme için `--crf 12` (veya kayıpsız `--codec ffv1`), günlük kullanım için `--crf 16` önerilir.

---

## 1. Hızlı Karar Matrisi

| Çözünürlük | Video Türü | Önerilen Başlangıç Komutu (Özet) | Neden? |
| :--- | :--- | :--- | :--- |
| **360p–576i (SD)** | Temiz DVD / arşiv | `--preset Slower --edi BWDIF+NNEDI3 --source-match 2 --refine-motion --lossless 1` | En yüksek keskinlik, küçük nokta kontrastı koruması ve en düşük combing |
| **360p–576i (SD)** | VHS / analog / gürültülü | `--preset Slower --edi NNEDI3 --ez-denoise 2.5 --denoiser dfttest --chroma-noise --border --source-match 1` | Analog parazit + renk gürültüsünü ME öncesinde temizler, kenar titreşimini keser |
| **720i / 1080i (HD)** | Genel en iyi kalite ("Altın Ayar") | `--preset Slower --edi BWDIF+NNEDI3 --source-match 2 --refine-motion --lossless 1` | FFmpeg BWDIF'ten +0.6 dB daha yüksek PSNR, %89 nokta kontrastı, ~95–100 GPU FPS |
| **720i / 1080i (HD)** | Hızlı dönüştürme / canlıya yakın | `--preset Fast --edi BWDIF+NNEDI3` | ~220–270 GPU FPS (1080p), çok yüksek VMAF (98.8–99.6), hafif ve keskin |
| **720i / 1080i (HD)** | Film / doğal grenli kaynak | `--preset Slower --edi BWDIF+NNEDI3 --source-match 2 --ez-keep-grain 0.8 --stabilize-noise --lossless 1` | Film grenini plastikleştirmeden korur ve zamansal olarak sabitler |
| **720i / 1080i (HD)** | Çok karmaşık/hızlı spor & aksiyon | `--preset Slower --edi BWDIF+NNEDI3 --me-fusion medium --fusion-mode adaptive --lossless 1` | 4 farklı ME ölçeğiyle zorlu çapraz hareketlerde blok hatasını en aza indirir (`--me-fusion` ile `--source-match` birlikte kullanılamaz) |
| **2160i (4K UHD)** | Hızlı + çok yüksek kalite (Önerilen) | `--preset Fast --edi BWDIF+NNEDI3 --block-size 32` | RX 9070 XT'de **60–75 GPU FPS** (gerçek zamanlı!), yüksek VMAF (99.1+) |
| **2160i (4K UHD)** | Maksimum arşiv kalitesi | `--preset Slower --edi BWDIF+NNEDI3 --block-size 32 --refine-motion --source-match 2 --lossless 1` | 4K hareket genliğine uygun 32→16 ME ızgarası + kayıpsız kaynak satırı |
| **Her Çözünürlük** | Anime / çizgi film / keskin hatlar | `--preset Slower --edi NNEDI3 --nsize 1 --nns 2 --qual 2 --source-match 2 --sharpness 0.5 --svthin 0.5` | Saf NNEDI3 çapraz çizgilerde merdivenlenmeyi yok eder, `SVThin` çizgi kalınlaşmasını engeller |

---

## 2. Çözünürlüğe Göre Detaylı Rehber ve Hazır Komutlar

### A. SD ve Düşük Çözünürlük (360p, 480i NTSC, 576i PAL)

Düşük çözünürlükte her satır görüntünün büyük bir yüzdesini taşır. Özellikle 1–2 piksellik küçük detaylar (yazılar, ince ışık noktaları, desenler) interlacing yüzünden bir alanda var olup diğer alanda kaybolur.
- **`Lossless=0` (`Slower` varsayılanı)** kaynak satırları da zamansal yumuşatmadan geçirdiği için küçük noktaların kontrastını ~%35–40 düşürebilir ve birbirine yakın iki noktayı birleştirebilir.
- **Küçük detay ve keskinlik önemliyse** mutlaka `--lossless 1` ekleyin.
- **Eski analog kaynaklarda** kenar satırlarında titreşim çok yaygındır → `--border` açın.

#### 1) Temiz SD (DVD, stüdyo çekimi, küçük detaylı sahneler)
```bash
./qtgmc-hip -i input_sd.mkv -o output_sd.mp4 \
  --preset Slower --edi BWDIF+NNEDI3 \
  --source-match 2 --refine-motion --lossless 1 \
  --crf 14
```
*Beklenen hız (RX 9070 XT): ~450–500 GPU FPS.*

#### 2) Gürültülü VHS / Hi8 / MiniDV / Eski TV Kaydı
```bash
./qtgmc-hip -i vhs_capture.mkv -o vhs_clean.mp4 \
  --order bff \
  --preset Slower --edi NNEDI3 --nns 2 \
  --ez-denoise 2.5 --denoiser dfttest --noise-preset Slow --chroma-noise \
  --source-match 1 --border --svthin 0.5 \
  --crf 14
```
- **Neden `--edi NNEDI3`?** Çok gürültülü VHS kayıtlarında BWDIF'in zamansal dokuması gürültüyü sabit sanıp hafif hayalet/tarak bırakabilir; saf `NNEDI3` + `DenoiseMC` (`--noise-preset Slow`) analog kasetlerde daha temiz kenar verir.
- **Aşırı karıncalı/parazitli VHS için:** `--denoiser nlmeans --ez-denoise 3.5` (3D Non-Local Means uzamsal dokuyu daha iyi korur).
- **Kasetin en üst/alt satırı titriyorsa:** `--border` aktif kalmalı.

#### 3) Süper Yumuşak / Titremesiz SD (Shimmer giderme öncelikli)
Eğer kaynakta çok fazla ince yatay çizgi (panjur, tuğla, şeritli gömlek) titreşiyorsa `--lossless 1` yerine `Lossless=0` + `SourceMatch=2` kullanın:
```bash
./qtgmc-hip -i shimmer_sd.mkv -o shimmer_smooth.mp4 \
  --preset Slower --edi BWDIF+NNEDI3 \
  --source-match 2 --refine-motion --svthin 0.5 \
  --crf 14
```

---

### B. HD ve Full HD (720i, 1080i)

1080i, QTGMC'nin en verimli çalıştığı çözünürlüktür. `block-size 16` + `--refine-motion` (16×16 → 8×8) hareket sınırlarını çok hassas yakalar.

#### 1) Genel Amaçlı "Altın Ayar" (Maksimum Sadakat + Sıfır Kontrast Kaybı)
```bash
./qtgmc-hip -i input_1080i.mkv -o output_1080p.mp4 \
  --preset Slower --edi BWDIF+NNEDI3 \
  --source-match 2 --refine-motion --lossless 1 \
  --crf 14
```
*Ölçülen performans (1080p Jellyfish, RX 9070 XT): PSNR 44.13 dB (FFmpeg BWDIF'ten +0.61 dB yukarıda), SSIM 0.9858, VMAF 98.86, küçük nokta kontrastı %88.5, ~95–100 GPU FPS.*

#### 2) Hızlı & Çok Temiz (Toplu İşleme / Günlük Kullanım)
```bash
./qtgmc-hip -i input_1080i.mkv -o output_1080p_fast.mp4 \
  --preset Fast --edi BWDIF+NNEDI3 \
  --crf 16
```
*Ölçülen performans: ~220–270 GPU FPS (gerçek zamanlının ~4× katı!), VMAF 98.8–99.6.*
> İpucu: `Fast` preset'inde `TR2=0` olduğu için aşırı yumuşatma yapmaz; sadece son dokunuş için `--lossless 1` eklerseniz yüksek hızda neredeyse birebir kaynak kontrastı elde edersiniz.

#### 3) Sinema / Belgesel / Doğal Film Grenini Koruma
```bash
./qtgmc-hip -i film_1080i.mkv -o film_1080p.mp4 \
  --preset Slower --edi BWDIF+NNEDI3 \
  --source-match 2 --refine-motion --lossless 1 \
  --ez-keep-grain 0.8 --noise-preset Medium --stabilize-noise \
  --crf 14
```
- `--ez-keep-grain` (`0.5` hafif, `1.0` orta, `1.5` güçlü): Deinterlacing öncesinde greni ayırır, hareket tahminini temiz görüntü üzerinde yapar ve işlem sonunda greni geri ekler.
- `--stabilize-noise`: Geri eklenen grenin kareler arasında yanıp sönmesini azaltır.

#### 4) Hızlı Spor / Karmaşık Çapraz Hareketler (M_QTGMC Fusion)
```bash
./qtgmc-hip -i sports_1080i.mkv -o sports_1080p.mp4 \
  --preset Slower --edi BWDIF+NNEDI3 \
  --me-fusion medium --fusion-mode adaptive \
  --lossless 1 \
  --crf 14
```
- `--me-fusion low` (2× geçiş) veya `medium` (4× geçiş): Hem 16×16 hem 8×8 blok boyutlarıyla, hem ön-filtreli hem ön-filtresiz hareket kestirimi yapıp piksel bazında en tutarlı sonucu seçer.
- *Not:* `--me-fusion` aktifken kendi 16×16 + 8×8 birleşimini yaptığı için `--refine-motion` kullanmanıza gerek yoktur (otomatik devre dışı kalır).
- *Not:* `--me-fusion`, `--source-match 1..3` ile **birlikte kullanılamaz** (`D3`): Fusion+SourceMatch kalite kapısını geçemediği için bu kombinasyon net bir `[Error]` ile reddedilir. Fusion'da kaynak sadakati için `--lossless 1` kullanın.

---

### C. 4K UHD (2160i / 3840×2160)

4K'da nesneler piksel cinsinden 1080p'ye göre **2× daha büyük** yer değiştirir ve her alanın piksel sayısı 4× artar:
- 4K'da `Slower`'ın varsayılan `BS=16` ayarı büyük kamera hareketlerinde dar kalabilir ve agresif `TR1=2/TR2=1` ince 4K dokularını hafifçe yumuşatabilir.
- Bu yüzden 4K'da ya **`Fast` + `BWDIF+NNEDI3`** (en iyi hız/VMAF dengesi) ya da **`Slower` + `--block-size 32` + `--refine-motion` + `--source-match 2` + `--lossless 1`** (32×32 kaba arama → 16×16 ince arama) önerilir.

#### 1) 4K Önerilen Standart (Gerçek Zamanlı 60p Üstü + Yüksek VMAF)
```bash
./qtgmc-hip -i input_4k.mkv -o output_4k.mp4 \
  --preset Fast --edi BWDIF+NNEDI3 --block-size 32 \
  --crf 16
```
*Ölçülen performans (RX 9070 XT): **~60–75 GPU FPS**, SSIM 0.9918 (kayıpsız), VMAF 99.38.*

#### 2) 4K Maksimum Arşiv Kalitesi
```bash
./qtgmc-hip -i input_4k.mkv -o output_4k_hq.mp4 \
  --preset Slower --edi BWDIF+NNEDI3 \
  --block-size 32 --refine-motion \
  --source-match 2 --lossless 1 \
  --crf 14
```
*Not: 4K'da encoder (`libx264` CPU) GPU'dan daha yavaş kalabilir. En hızlı arşivleme için `--codec libx265 --crf 16` veya GPU hardware encoder'a Y4M pipe (`-o - | ffmpeg -f yuv4mpegpipe -i - ...`) kullanabilirsiniz.*

---

## 3. Özel İçerik Türlerine Göre İnce Ayarlar

### Anime / Çizgi Film / Keskin 2D Çizgiler
Anime ve 2D grafiklerde ince siyah konturların merdivenlenmemesi (aliasing) ve kalınlaşmaması en kritik konudur:
```bash
./qtgmc-hip -i anime.mkv -o anime_clean.mp4 \
  --preset Slower --edi NNEDI3 --nsize 1 --nns 2 --qual 2 \
  --source-match 2 --sharpness 0.5 --svthin 0.5 \
  --crf 14
```
- `--edi NNEDI3 --nns 2 --qual 2`: 64 nöronlu çift-ağ (ensemble) NNEDI3, eğik anime çizgilerinde en pürüzsüz sonucu verir.
- `--sharpness 0.5`: Çizgi etrafında beyaz hare (ringing/halo) oluşmasını engeller (daha da yumuşak isterseniz `0.2`).
- `--svthin 0.5`: Deinterlacing sonrası 1px kalınlaşan yatay çizgileri inceltir.

### Karanlık Sahneler / Su Altı / Gece Çekimleri
- `DitherLumaRebuild` varsayılan olarak açıktır (`--luma-str 2.0 --luma-amp 0.0625`). Hareket kestirimi sırasında karanlık bölgelerin kontrastını geçici olarak güçlendirir (çıkış görüntüsünün parlaklığını değiştirmez).
- Aralık giriş dosyasının `color_range` bilgisinden otomatik algılanır: **limited / belirtilmemiş** → TV aralığı eğrisi (`ChromaMotion` açıkken arama klibinin kromasına TV→PC genişletmesi de uygulanır); **full / pc** → tam aralık eğrisi.
- Çok parlak, yüksek kontrastlı gün ışığı sahnelerinde (ör. 4K dış çekim) kapatmak isterseniz `--luma-str 1.0` verebilirsiniz (kroma genişletmesi de kapanır).
- Karanlık arka plandaki yıldız, su altı taneciği, şehir ışığı gibi küçük noktaların sönmemesi için **`--lossless 1`** kullanın.

### Gürültü Giderme (`Denoiser` ve `Sigma` Seçimi)
Doğru `--sigma` değerini gözle görerek seçmek için önce kısa bir klipte **`--show-noise`** kullanabilirsiniz:
```bash
./qtgmc-hip -i noisy.mkv -o noise_preview.mp4 --ez-denoise 2.0 --show-noise 8.0
```
Ekranda gri zemin üzerinde **sadece karıncalanma/gürültü** görünüyorsa `sigma` idealdir; nesne kenarları ve yüz hatları belirgin şekilde görünmeye başladıysa `--ez-denoise` değerini düşürün.

| Denoiser (`--denoiser`) | Karakteri | En Uygun Kullanım |
| :--- | :--- | :--- |
| `fft3d` | En hızlı 3D-FFT Wiener filtresi | Hafif–orta dijital gürültü (`--ez-denoise 1.0–2.0`) |
| `dfttest` | Daha temiz 3D-DFT, bloklama yapmaz | Orta–yüksek TV/DVD/VHS gürültüsü (`--ez-denoise 2.0–3.5`) |
| `nlmeans` | 3D Non-Local Means, ince dokuyu en iyi korur | Ağır analog/düşük ışık gürültüsü (`--ez-denoise 2.5–4.5`) |

- Renkli karıncalanma (VHS/kaset) varsa `--chroma-noise` ekleyin.
- Hareketli sahnelerde gürültü temizliğinin iz (ghosting) bırakmaması için `--denoise-mc` (veya `--noise-preset Slow` / `Slower`) kullanın.
- `--ez-denoise` (`NoiseProcess=1`) ile birlikte `--lossless` veya `--source-match` kullanıldığında kaynak satırı referansı olarak **temizlenmiş** klip kullanılır; gürültü son aşamada geri eklenmez.
- `--stabilize-noise`, gürültü işleme açık (`NoiseProcess` 1 veya 2) **ve** geri eklenen gürültü ağırlığı sıfırdan büyük (`--grain-restore` + `--noise-restore` > 0) olduğu sürece etkindir: ör. `--ez-keep-grain`, `--noise-process 1/2` veya `--ez-denoise` ile birlikte açık `--grain-restore` / `--noise-restore` > 0. Yalnızca çıplak `--ez-denoise` her iki geri yükleme ağırlığını `0` yaptığından onunla etkisiz kalır (`[Config]` satırında `Stab=0`).
- `Placebo` ve `VerySlow` preset'leri QTGMC'deki gibi varsayılan olarak `NoiseProcess=2` (gren ayır & geri yükle) ile çalışır; istemiyorsanız `--noise-process 0` verin.

---

## 4. Önemli Parametrelerin Pratik Sözlüğü

| Parametre | Değerler | Ne Yapar? Ne Zaman Değiştirilir? |
| :--- | :--- | :--- |
| `--preset` | `Placebo`, `VerySlow`, `Slower` *(vars.)*, `Slow`, `Medium`, `Fast`, `Faster`, `VeryFast`, `SuperFast`, `UltraFast`, `Draft` | `TR0/TR1/TR2`, `Rep`, `NNEDI3` boyutu ve ME hassasiyetini toplu ayarlar. Pratikte **`Fast`** (hızlı/keskin) ve **`Slower`** (en dengeli kaliteli) işlerin %95'ini görür. `VerySlow`/`Placebo` hızı belirgin düşürürken çoğu videoda gözle görülür fark çok azdır; bu iki preset varsayılan olarak `NoiseProcess=2` açar (`--noise-process 0` ile kapatılır). |
| `--edi` | `NNEDI3` *(vars.)*, `BWDIF+NNEDI3`, `BWDIF+EDI`, `EDI`, `BWDIF`, `Yadif`, `RepYadif`, `Bob` | **Çoğu gerçek video için `BWDIF+NNEDI3` en iyi seçimdir** (statik dokuda BWDIF keskinliği + harekette NNEDI3 temizliği). Anime ve çok gürültülü VHS için saf `NNEDI3` tercih edin. `Yadif` = mode 3 (uzamsal denetimsiz) düz Yadif; `RepYadif` (`UltraFast` varsayılanı) = mode 3 + Bob'a karşı yalnızca luma `Repair` mode 2 (kroma dokunulmaz) — ikisi ayrı modlardır. |
| `--source-match` | `0` *(vars.)*, `1`, `2`, `3` | Tam QTGMC `SourceMatch` paritesi: çıktıyı orijinal kaynak alanlarla karşılaştırıp kaybedilen keskinliği geri yükler (ayrıntı: aşağıdaki *SourceMatch* bölümü). **`2`** en iyi kalite/hız noktasıdır (`Slower` 360p Jellyfish: SM0 38.52 → SM1 38.96 → **SM2 39.19** dB). **`3`** ek `errorAdjust2` + ikinci MDegrain geçişi yapar; sonuç içeriğe göre SM2 ile aynı düzeydedir (39.15 dB). `1+` açıkken `TR2=0` olan preset'lerde `TR2` otomatik `1`'e çıkar; açıkça verilen `--tr2 0` ise korunur. `--preset Draft` ve `--me-fusion` ile kullanılamaz. |
| `--match-tr2` | `0`, `1` *(vars.)*, `2` | SM2/SM3 rafine eşleşmenin (`match2`/`match3`) MDegrain zamansal yarıçapı. `0` = doğrudan `match2Edi` kısayolu (en hızlı), `2` = daha güçlü zamansal stabilizasyon (daha fazla VRAM/süre). |
| `--match-preset` / `--match-preset2` | `Placebo` … `UltraFast` | Ana interpolasyon (`MatchPreset`, vars. `--preset`'ten 3 adım hızlı) ve rafine eşleşme (`MatchPreset2`, vars. `MatchPreset`'ten 2 adım hızlı) preset'i. `--match-preset`, `--preset`'ten daha yavaş olamaz (reddedilir). |
| `--match-edi` / `--match-edi2` | `--edi` modları | `MatchEdi` (ana interpolasyon; vars. `--edi`, `MatchPreset=UltraFast` iken `Yadif`; kullanıcının `--edi` değeri temel eşleşmeyi/`match1Edi`'yi sürer) ve `MatchEdi2` (ikinci geçiş `SM≥2` fark interpolasyonu; vars. `NNEDI3`, `MatchPreset2=UltraFast` iken `Bob`). 4-alanlı modlar uzamsal yedeğe düşer (`BWDIF+NNEDI3` → `NNEDI3`, diğerleri → `EDI`). |
| `--lossless` | `0` *(vars.)*, `1`, `2` | **`1`**: İşlem sonunda orijinal kaynak satırlarını birebir geri yerleştirir → **küçük nokta/yazı kontrastını ve ince dokuyu maksimum korur** (en yüksek PSNR/SSIM). **`2`**: Keskinleştirme öncesinde yerleştirir (daha yumuşak geçiş). **`0`**: Tüm satırları zamansal yumuşatır (en düşük titreşim, ama ince detay kontrastı düşer). |
| `--refine-motion` | *(bayrak)* | `MRecalculate` 2. geçişi: yüksek hatalı blokları yarı blok boyutunda yeniden arar (`16→8` veya `32→16`). Karmaşık hareketli kenarlarda PSNR ve VMAF'ı belirgin artırır (~%20 hız maliyeti). |
| `--me-fusion` | `off`, `low` (2×), `medium` (4×), `high` (8×) | Birden fazla ME ızgarasını piksel bazında birleştirir. Sadece çok zorlu hareketli sahnelerde önerilir (`--fusion-mode adaptive` en dengelisidir). `--source-match 1..3` ile birlikte kullanılamaz (`D3`). |
| `--block-size` | `8`, `16`, `32` | SD/HD için `16` (veya `--refine-motion` ile `16→8`), **4K için `32`** (veya `--refine-motion` ile `32→16`). |
| `--subpel` | `1` (tam), `2` (yarım), `4` (çeyrek) | `2` (HPEL) çoğu içerikte idealdir. Yavaş kamera kaymalarında (pan) `4` (QPEL) ek hassasiyet sağlar. |
| `--sharpness` | `0.0` – `2.0` (`1.0` vars., SM>0 iken `0.2`) | Deinterlacing sonrası yeniden keskinleştirme. `--source-match 1..3` açıkken zaten otomatik `0.2`'ye düşer; aşırı keskinlik/halo görürseniz `0.0` yapın. |
| `--svthin` | `0.0` *(vars.)*, `0.5` – `1.0` | Dikeyde 1 piksel kalınlaşan ince yatay kenarları inceltir. Anime, ince yazı ve mimari çizgilerde `0.5` önerilir. |
| `--border` | *(bayrak)* | İşlem sırasında üst ve alta 4'er satır geçici dolgu ekler. Videonun en üst veya en alt 1–2 satırında yanıp sönme görüyorsanız açın (çıkış çözünürlüğü değişmez). |

### QTGMC/MVTools Uyumluluk Notları
- `ChromaMotion` açıkken (`Slower` ve üstü, `[Config]` içinde `CM=1`) `th_scd1` / `th_sad1` / `th_sad2` eşikleri MVTools'taki kroma SAD kuralına uygun olarak **×1.5** ölçeklenir.
- `TR0` ön-filtre zamansal yumuşatması kare düzeyinde sahne değişimi algılar (ortalama luma farkı `28/255`); keskin kesimlerde yeni sahne hareket arama klibine sızmaz.

### SourceMatch (Tam QTGMC 1/2/3 Paritesi)
`--source-match`, QTGMC'nin `SourceMatch` zincirinin birebir GPU karşılığıdır:
- **`SM1` (temel eşleşme):** Önce `errorAdjust1` (`match1Update`) uygulanır, ardından kullanıcının / preset'in `--edi` + NNEDI3 ayarlarıyla üretilen `match1Edi` (`MatchEdi`), `MatchTR1 = TR1` yarıçaplı binom MDegrain ile **komşu alanların kendi `match1Edi`'leri** üzerinden zamansal yumuşatılır (`O-1`). `--tr1 0` iken `match1Update = Source` olur (hata ayarı yok).
- **`SM2` (rafine eşleşme, `O-2`):** `+128` merkezli `match2Diff = MakeDiff(Source, match2Clip)` → `MatchEdi2` → `MatchTR2` MDegrain (`match2`) → keskinleştirilmiş temel eşleşmeye geri eklenir (`AddDiff(match1Shp, …)`).
- **`SM3`:** `errorAdjust2` (`match3Update` = `match2Edi`'nin `match2`'ye göre ekstrapolasyonu) + ikinci `MatchTR2` MDegrain (`match3`). `--match-tr2 0` iken SM2/SM3 doğrudan `match2Edi` kısayolunu kullanır.
- **`MatchPreset` / `MatchPreset2` takası:** QTGMC'deki gibi ana interpolasyon `MatchPreset` tablosuyla (NNEDI3 boyutu/nöron, `EdiQual`, `EdiMode`; `MatchPreset=UltraFast` → `Yadif`) çalışır; sizin `--edi`/`--nsize`/`--nns`/`--qual` ayarlarınız temel eşleşmeye (`MatchEdi`) taşınır. Çözümlenen değerler `[Config]` satırında görünür: `| SM: MatchTR2=1 MatchEdi=NNEDI3(16x6,nns=32,q=1) MatchEdi2=NNEDI3(8x4,nns=16,q=1) MP=Fast/VeryFast` (`Slower`).

**Tasarım kararları ve kısıtlar:**
- **`D1`:** Fark düzlemleri `+128` merkezlidir (AVS 8-bit `mt_makediff` / `mt_adddiff` eşdeğeri; bit derinliğinden bağımsız sabit).
- **`D2`:** 4-alanlı modların tek-kare karşılığı olmadığından `MatchEdi` / `MatchEdi2` için uzamsal yedek kullanılır: `BWDIF+NNEDI3` → `NNEDI3`, diğer 4-alanlılar (`BWDIF`, `BWDIF+EDI`, `Yadif`, `RepYadif`) → `EDI`.
- **`D3`:** `--me-fusion` ile `--source-match >= 1` birlikte kullanılamaz; net bir `[Error]` ile (`rc=1`) reddedilir.
- `--preset Draft` + `--source-match` ve `--match-preset`'in `--preset`'ten yavaş olması reddedilir.
- `nnedi3_weights.bin` bulunamazsa varsayılan `MatchEdi2=NNEDI3`, bir `[Warning]` ile `EDI`'ye düşer (ör. `--edi EDI --source-match 2` çalışmaya devam eder); ana `--edi` zaten NNEDI3 gerektiriyorsa uyarı yerine doğrudan `[Error]` verilir.
- `--source-match 0` sıfır maliyetlidir: SourceMatch alt-ring'leri hiç ayrılmaz (`--benchmark` çıktısında `[Ring] ring=11 src=8 sm=0/0/0`, `Slower`).

*Ölçülen GPU hızı (RX 9070 XT, `--benchmark --preset Slower`, out-fps):*

| Çözünürlük | SM0 | SM1 | SM2 | SM3 |
| :--- | ---: | ---: | ---: | ---: |
| 640×360 | 779 | 712 | 613 | 571 |
| 1280×720 | 331 | 291 | 262 | 242 |
| 1920×1080 | 166 | 145 | 130 | 121 |

*`[Ring]` (`Slower`): SM0 `ring=11 src=8 sm=0/0/0`, SM1 `ring=13 src=9 sm=6/0/0`, SM2 `ring=14 src=9 sm=6/4/0`, SM3 `ring=15 src=10 sm=6/4/4`.*

---

## 5. Hızlı Sorun Giderme

| Gördüğünüz Sorun | Muhtemel Sebep | Çözüm |
| :--- | :--- | :--- |
| Hareketler ileri-geri zıplıyor / titriyor | Yanlış alan sırası (TFF/BFF) | `--order bff` veya `--order tff` değiştirin |
| Hareketli kenarlarda taraklanma (combing) | Zayıf uzamsal tahmin veya yanlış alan sırası | Önce `--order` doğrulayın; sonra `--edi BWDIF+NNEDI3 --source-match 2 --refine-motion` kullanın |
| Küçük noktalar / yazılar soluklaşıyor | `Slower` (`TR1/TR2`) orijinal satırları da yumuşatıyor | **`--lossless 1`** ekleyin (veya `--preset Fast --edi BWDIF+NNEDI3`) |
| İnce yatay çizgilerde titreşim (shimmer) | `Lossless=1` veya düşük `TR` | `--lossless 0 --preset Slower --source-match 2 --svthin 0.5` kullanın |
| En üst veya en alt satırda yanıp sönme | Dikey kenar sınır etkisi | **`--border`** ekleyin |
| Görüntü fazla keskin / kenarlarda beyaz hare (halo) | Yüksek `--sharpness` | `--sharpness 0.0` veya `0.2` yapın; `--source-match 2` kullanın |
| Gürültü giderme sonrası plastik / mumsu yüzler | Yüksek `--ez-denoise` | `--ez-denoise` düşürün veya `--ez-keep-grain 0.7` / `--grain-restore 0.4` ekleyin |
| GPU çok hızlı ama toplam FPS yavaş | CPU `libx264` encoder darboğazı | `--profile` ile kontrol edin; hızlı encode için `--crf 16` veya Y4M pipe ile harici VAAPI/NVENC/x265 encoder'a aktarın |

### Harici Encoder'a (ör. FFmpeg VAAPI GPU Encode) Doğrudan Pipe Örneği
4K veya uzun arşiv videolarında CPU encoding darboğazını aşmak için `qtgmc-hip` çıktısını doğrudan `ffmpeg`'e aktarabilirsiniz:
```bash
./qtgmc-hip -i input_4k.mkv -o - \
  --preset Fast --edi BWDIF+NNEDI3 --block-size 32 | \
ffmpeg -f yuv4mpegpipe -i - \
  -vaapi_device /dev/dri/renderD128 -vf 'format=nv12,hwupload' \
  -c:v hevc_vaapi -qp 18 output_4k_hevc.mp4
```
