# Uçta Tehlikeli Nesne Tespiti: T3 Gemstone O1 C7x üzerinde YOLOv8s-ReLU

Kameradan gelen görüntüde ateşli silah, bıçak, balta ve beyzbol sopasını, çıkarımın tamamını T3-GEM-O1'in C7x hızlandırıcısında yaparak gerçek zamanlı tespit eden bir sistem.

## Problem ve kullanım senaryosu

Okul girişi, koridor, mağaza gibi alanlarda bir kameranın görüş alanına tehlikeli bir nesne (ateşli silah, bıçak, balta, beyzbol sopası) girdiğinde bunu anında fark edip uyarı üretmek amaçlanır.

Neden bulut ya da bilgisayar değil de kart üzerinde (uçta)?

- **Gizlilik:** Kamera görüntüsü kartın dışına çıkmaz; yalnızca "uyarı" bilgisi paylaşılabilir. İnsanların görüntüsü bir sunucuya gönderilmez.
- **Gecikme ve süreklilik:** İnternet kesilse de sistem çalışır; ağ gecikmesi yoktur.
- **Maliyet ve enerji:** Her kamera noktasına bir GPU'lu bilgisayar koymak yerine düşük güçlü tek bir kart yeter. Model 4 TOPS'luk C7x/MMA hızlandırıcısında INT8 olarak çalışır; CPU büyük ölçüde boş kalır.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A / J722S; 4× Cortex-A53, 2× C7x DSP + MMA).
- **Kamera:** Creality CRCC-S7 USB kamera (UVC, USB 2.0). Uygulama kameranın 640×480 MJPEG çıkışını kullanır.
- **Bağlantı:** Kamera kartın USB portuna takılı. Görüntü, aynı ağdaki bir tarayıcıdan `http://<kart-ip>:8090/` adresinden izlenir; uyarılar terminale de yazılır.
- Geliştirme sırasında OV5647 MIPI CSI-2 kamera da denendi; teslim edilen uygulama USB kamerayla çalışır.

![Akış şeması](docs/akis_semasi.png)

Kartın USB kamerasından alınmış canlı kareler; kutuları C7x üzerinde çalışan model çizdi (görseller monitörde gösterildi, sahne eğitimde kullanılmayan Wikimedia Commons görselleriydi):

![Kartın canlı tespit örneği](docs/kart_canli_ornek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum: ek paket gerekmez. Referans ortamda gelen onnxruntime-tidl, numpy ve opencv-python yeterlidir.
# Model ve derlenmiş TIDL dosyaları repodadır (model/); indirme ya da kartta derleme yoktur.
# requirements.txt ve apt.txt bu yüzden boştur.

# Uygulamayı çalıştırma (USB kamera; görüntü http://<kart-ip>:8090/ adresinde)
cd takimlar/kou-edge
sudo python3 src/canli_tespit.py --kamera /dev/video0

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim kou-edge
```

Notlar:

- TIDL hızlandırıcısı root yetkisi ister (`sudo`).
- C7x'i aynı anda yalnızca bir süreç kullanabilir. `src/yolo_tidl_common.py` içindeki `c7x_kilitle()` bunu `/run/c7x_tidl.lock` ile denetler; başka bir süreç C7x'i kullanıyorsa açıkça hata verir.
- Varsayılan C7x çekirdeği 1'dir. İsteğe bağlı `TIDL_CORE=2` ortam değişkeniyle ikinci C7x çekirdeği seçilebilir.
- USB kamera farklı bir aygıt numarasıyla gelirse `v4l2-ctl --list-devices` ile bakıp `--kamera` değerini değiştirin.

## Model

- **Mimari:** YOLOv8s (11,1 M parametre). Tüm aktivasyonlar SiLU yerine **ReLU**: TIDL'de ReLU, konvolüsyonun içine kaynaşır ve INT8'de kayıpsız çalışır. Giriş 640×640.
- **Model biçimi:** ONNX (opset 11), uint8 giriş, 6 ham çıkış (her ölçek için kutu ve sınıf). SPPF'deki 5×5 MaxPool, TIDL desteği için iki 3×3 MaxPool'a çevrildi.
- **Model dosyaları:** `model/c6r_yolov8s_relu_tidl.onnx` (43 MB), `model/c6r_yolov8s_relu_tidl.json` (sınıflar, ölçekler), `model/artifacts/` (TIDL derleme çıktıları).
- **Görev türü:** Nesne tespiti, 4 sınıf: `firearm` (ateşli silah), `knife` (bıçak), `axe` (balta), `baseball_bat` (beyzbol sopası).
- **Başarım metriği ve gerekçesi:** Ana metrik **mAP@0.5**. Nesne tespitinde hem yerini (kutu) hem sınıfı birlikte ölçen, eşikten bağımsız standart metrik budur; IoU 0,5 eşiği, uyarı sisteminde "nesne doğru yerde bulundu mu?" sorusu için yeterlidir. Uyarı sistemi tek bir güven eşiğiyle (0,50) çalıştığı için `ek_metrikler`'de o eşikteki **kesinlik** (yanlış alarm ne kadar az), **geri çağırma** (kaçırılan nesne ne kadar az) ve **nesnesiz görüntülerde yanlış alarm oranı** da verilir. Hız (FPS, gecikme) ikincil referanstır.
- **Eğitim verisi:** "V5" veri seti, 8.625 görsel (eğitim 6.456 / doğrulama 1.300 / test 869), YOLO txt etiketleri, 4 sınıf. Kaynaklar: COCO 2017, LVIS v1, Open Images V7, Wikimedia Commons, HOD (Harmful Object Detection) veri seti, açık lisanslı CCTV silah veri setleri, YouTube iç mekân videolarından kareler, ev/iç mekân sahnelerinden zor negatifler (nesnesiz görüntüler; eğitimin %21'i). Bölümler arası sızıntı denetimi: SHA-256, dHash ve aynı-video denetimlerinde 0 sızıntı. Veri seti paylaşılmamıştır.
- **Test verisi:** `test-seti/` içindeki 186 görsel ve 249 nesne, yalnızca V5'in **test** bölümünden alındı; eğitim ve doğrulamada hiç kullanılmadı. Kişisel veri kuralı için:
  - Yalnızca lisansı açık kaynaklardan (COCO, LVIS, Open Images, Wikimedia Commons, CC BY CCTV veri seti) seçildi.
  - YuNet yüz dedektörüyle yüz bulunan görseller çıkarıldı.
  - Kalan görseller tek tek gözle denetlendi; tanınabilir yüz ya da çocuk görünen 20 görsel daha çıkarıldı.

  Sınıflara göre görsel sayısı: ateşli silah 38, bıçak 58, balta 81, beyzbol sopası 8, nesnesiz 3. Etiketler YOLO txt, biçim [Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats)'ne uygundur.
- **Eğitim süreci:** Google Colab, NVIDIA L4 GPU, Ultralytics 8.3.228. COCO ön eğitimli `yolov8s.pt`'den başlandı; tüm aktivasyonlar ReLU'ya çevrilip ince ayar yapıldı (eğitim başında `SiLU` sayısının 0 olduğu doğrulanır). Ayarlar: 60 epoch, erken durdurma 18, AdamW, lr0 0,0008, kosinüs öğrenme oranı, batch 32, seed 42. Veri artırma: mozaik, mixup 0,05, copy-paste 0,05, döndürme ±18°, ölçek 0,55, yatay çevirme. Betik: `training/c6r_egit.py`. Sonuç: doğrulamada mAP@0.5 0,800, V5 test bölümünün tamamında (869 görsel) mAP@0.5 0,799 / mAP@0.5:0.95 0,541.
- **Hızlandırıcıya derleme:** TI edgeai-tidl-tools (AM67A, SDK `11_00_06_00`, kartın TIDL sürümüyle aynı: `0x20250429`), WSL Ubuntu 22.04. INT8 nicemleme, doğrulama bölümünden sınıf başına 16 olmak üzere 64 dengeli kalibrasyon görseli ve 12 kalibrasyon turuyla yapıldı. Betikler: `training/compile_model.sh` ve `training/compile_tidl.py`. `compile_tidl.py`, `src/yolo_tidl_common.py`'yi kullanır; kalibrasyon ve kartta aynı ön işleme kodu çalışır.
- **Hızlandırıcıda / CPU'da çalışan kısım:**
  - **C7x/MMA'da:** ONNX grafiğinin **165 düğümünün 165'i**, tek bir TIDL alt grafiği olarak çalışır; bu 121 TIDL katmanı eder (`model/artifacts/allowedNode.txt`, `runtimes_visualization.svg`). Bu kısım tüm konvolüsyonları, ReLU'ları, MaxPool'ları, birleştirme ve yeniden boyutlandırma katmanlarını ve giriş ölçeklemesini (uint8 → /255) kapsar.
  - **CPU'da (Cortex-A53, numpy):** Yalnızca ön işleme (letterbox ile 640×640'a getirme, BGR→RGB) ve son işleme (DFL kutu çözme, sigmoid, sınıf bazlı NMS) yapılır. Kod: `src/yolo_tidl_common.py`.
- **Hazır model kullanıldıysa:** Ultralytics'in COCO üzerinde ön eğitilmiş `yolov8s.pt` ağırlıkları başlangıç noktası olarak kullanıldı (AGPL-3.0). Ağırlıklar bizim veri setimizle, ReLU'lu mimaride yeniden eğitildi.

## Sonuçlar

`sudo python3 olcum/calistir.py --takim kou-edge` ile T3 Gemstone O1 kartında, C7x/MMA üzerinde, `test-seti/`'nin 186 görselinde elde edilen sonuçlar (`sonuc.json`, durum `basarili`):

| | Değer |
|---|---|
| mAP@0.5 (INT8, TIDL, kart C7x) | 0,700 |
| FPS (uçtan uca: okuma + ön işleme + çıkarım + son işleme) | 19,5 |
| Gecikme ortalama / p95 (ms, uçtan uca) | 51,4 / 62,5 |
| Model çıkarımı ortalama / p95 (ms, yalnız C7x) | 35,5 / 36,3 |

Ölçümlerin nerede yapıldığı:

- **Kart (C7x):** `olcum/calistir.py` internetsiz ad alanında, sanal ortamda tam 186 görselle çalıştı; çalışma süresi 17 sn. Ölçüm sırasında kartta başka çıkarım yoktu.
- **PC emülasyonu:** Aynı INT8 TIDL dosyaları TI'ın PC emülasyonunda (edgeai-tidl-tools `AM67A_11_00_06_00`) mAP@0.5 0,695 verdi; kartla fark 0,005.
- **Canlı servis:** Kamera yayını (1080p HEVC) açıkken aynı model C7x'te görsel başına ~36–39 ms, uçtan uca ~17 tespit/sn çalışır.

Sınıf bazında sonuçlar, kartta C7x (INT8):

| Sınıf | AP@0.5 |
|---|---|
| Ateşli silah | 0,805 |
| Bıçak | 0,656 |
| Balta | 0,757 |
| Beyzbol sopası | 0,583 (test setinde yalnızca 8 görsel, 11 nesne) |

Güven ≥ 0,50 eşiğinde (canlı uygulamadaki uyarı eşiği):

- Kesinlik: 0,855
- Geri çağırma: 0,590
- Nesnesiz görüntülerde yanlış alarm: 0/3

**Hızlandırıcılı ve yalnız CPU çalışmanın karşılaştırması:**

| Çalışma | mAP@0.5 | Model çıkarımı (görsel başına) |
|---|---|---|
| FP32 ONNX, ONNX Runtime CPU (PC, aynı değerlendirme kodu) | 0,698 | — |
| INT8 TIDL (C7x emülasyonu, PC) | 0,695 | — |
| Kart, yalnız CPU (Cortex-A53, 1 iş parçacığı, FP32) | — | ~8.900 ms |
| Kart, C7x/MMA (INT8 TIDL) | 0,700 | 35,5 ms (p95 36,3 ms) |

- **Doğruluk farkı:** INT8 nicemleme mAP@0.5'i değiştirmedi (FP32 0,698, kartta INT8 0,700). Bunun nedenleri:
  - Tüm aktivasyonlar ReLU'dur; ReLU konvolüsyona kaynaşır ve INT8'de neredeyse kayıpsızdır. İlk denediğimiz SiLU→HardSiLU yaması ise arka plan skorlarını şişiriyordu.
  - Kalibrasyon seti 4 sınıfa dengeli dağıtıldı (sınıf başına 16 görsel).
  - Modelin tamamı tek alt grafik olarak C7x'te çalışır; CPU'ya geri dönen ara katman yoktur.
- **Hız farkı:** C7x'te model çıkarımı, tek çekirdekli CPU'ya göre yaklaşık 250 kat daha hızlıdır.
- **Kart CPU'sunun dört çekirdeğiyle ölçüm:** Kart CPU'sunda dört çekirdekle uzun süre FP32 çalıştırmak kartı aşırı yükledi; canlı yayın açıkken yapılan bir denemede kart kendiliğinden yeniden başladı. CPU ölçümü bu yüzden tek iş parçacığıyla yapıldı.
- **Değerlendirme yöntemi:** Aynı model ve test seti Ultralytics'in kendi `val` aracıyla (FP32, PC) 0,669 verir. Fark değerlendirme yönteminden gelir; Ultralytics görüntüleri dikdörtgen gruplar hâlinde ölçekler. Bu README'deki tüm karşılaştırmalar aynı kodla (`src/degerlendir.py`) yapılmıştır.

## Demo videosu

[Demo videosu (YouTube, liste dışı, 52 sn)](https://youtu.be/0D4RxxqtxRQ)

Tek parça, kurgusuz çekim. Görüntüde T3 Gemstone O1 kartı, Creality CRCC-S7 USB kamera ve kartın web arayüzü (`http://169.254.10.10:8081/?mod=mjpeg`) görünür. Kamera önüne tabletten gösterilen görüntülerde dört sınıf (ateşli silah, beyzbol sopası, bıçak, balta) kartın C7x DSP'sinde canlı tespit edilir.

## Bu yarışmadaki katkı

Proje, bir üniversitenin "Makine Öğrenmesine Giriş" dersi kapsamında Kasım 2026'da başladı. Yarışma süresinde (Kasım–Aralık 2026) yapılanlar:

- Kartın kurulması, kameranın kart ISP'siyle çalıştırılması, USB kamera desteği.
- Model ilk denemede SiLU→HardSiLU yamasıyla C7x'e taşındı; arka plan skorlarını şişirip yanlış alarm ürettiği görüldü. Bu yüzden ReLU'lu modellerin baştan eğitilmesine geçildi.
- TIDL derleme hattının kurulması. Grafiğin tamamı C7x'e alındı: 235 yerine 121 katman, PyTorch ile kart arasında INT8 sapması yok.
- 4 sınıflı veri setinin hazırlanması ve modelin eğitilmesi.
- Monitör→kamera düzeneğiyle kart üzerinde nesne bazlı doğruluk testleri.

## Kullanılan yapay zekâ araçları

- **Claude (Anthropic, Claude Code):** Python ve Bash betikleri, TIDL derleme ve değerlendirme kodu, kart üzerindeki servislerin hata ayıklaması, test setinin hazırlanması, belgeler ve bu README.
- **Gemini (Google, Antigravity):** Veri seti hazırlama betikleri ve Colab eğitim defterleri, görsel denetim, belgeler.

Tüm çıktılar takım tarafından kartta denenerek doğrulandı.

## Takım ve lisans

- **Takım:** KOU Edge (klasör: `kou-edge`; Kocaeli Üniversitesi, Elektronik ve Haberleşme Mühendisliği)
- **Takım Kaptanı:** virtueose
- **Üyeler:** virtueose, Synhlmq
- **Danışman:** yok
- **Lisans:** Bu klasördeki kod ve belgeler MIT lisanslıdır; [LICENSE](LICENSE) dosyasına bakın. Model dosyası için aşağıdaki AGPL-3.0 notu geçerlidir.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - Ultralytics YOLOv8 ve `yolov8s.pt` ön eğitimli ağırlıklar: AGPL-3.0. Yalnızca eğitimde kullanıldı; kart üzerindeki çıkarım kodu Ultralytics kullanmaz. Model dosyası bu ağırlıklardan türetildiği için AGPL-3.0 koşulları model dosyası için de geçerli olabilir.
  - TI edgeai-tidl-tools: BSD-3-Clause. ONNX Runtime: MIT. OpenCV: Apache-2.0. NumPy: BSD-3-Clause.
  - YuNet yüz dedektörü (OpenCV Zoo): MIT. Yalnızca test setinden yüzlü görselleri ayıklamak için PC'de kullanıldı.
  - Veri setleri:
    - COCO 2017 ve LVIS v1: etiketler CC BY 4.0, görseller Flickr kullanım koşulları.
    - Open Images V7: etiketler CC BY 4.0, görseller CC BY 2.0.
    - Wikimedia Commons: her görsel kendi CC lisansıyla.
    - HOD veri seti ve CCTV silah veri setleri: kaynaklarının lisanslarıyla.
    - YouTube karelerinden oluşan bölüm yalnızca eğitimde kullanıldı; test setine konmadı.
  - `test-seti/` görselleri yukarıdaki açık lisanslı kaynaklardan alınmıştır ve kendi lisanslarına tabidir.
