# Moving Object Detection — Tu et al. (2015) Pipeline

2D camera / video ကနေ ရွေ့လျားနေတဲ့ object တွေကို **Bounding Box** ဖြင့် ဖော်ထုတ်ပေးတဲ့ Python implementation ဖြစ်ပါတယ်။

Pipeline (4 stages):

1. **Horn-Schunck Dense Optical Flow** — frame resolution ကို လျှော့ပြီး flow field `(u, v)` တွက်ခြင်း
2. **FastICA** — consecutive flow နှစ်ခုကနေ foreground / background component ခွဲထုတ်ခြင်း
3. **3×3 Sliding-Window PCA** — foreground flow ပေါ်မှာ $\lambda_1$ (major motion saliency) map ထုတ်ခြင်း
4. **Threshold + Morphology + Canny Fusion** — moving region mask နဲ့ spatial edges ပေါင်းပြီး contours ကနေ bounding boxes ထုတ်ခြင်း

---

## Project Structure

```text
vision_research/
├── run.sh                      # Runner script (root မှာ)
├── README.md
├── research_papers/
└── src_python/
    ├── main.py                 # Implementation + CLI
    ├── requirements.txt
    └── .venv/                  # Python virtual environment
```

---

## Setup

```bash
cd src_python
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Packages: `opencv-python`, `numpy`, `scikit-learn`, `threadpoolctl`

---

## Usage

`run.sh` ကို project root ကနေ ဘယ် directory မှာမဆို ခေါ်နိုင်ပါတယ်။ Relative input path နဲ့ `--output` ဟာ **run.sh ခေါ်တဲ့ current directory** ကိုအခြေခံပါတယ်။ ဒါကြောင့် output video ဟာ စမ်းသပ်တဲ့ directory ထဲမှာပဲ သိမ်းပါတယ်။

```bash
# Argument မထည့်ရင် webcam (source 0)
./run.sh

# Video file (preview window ဖွင့်)
./run.sh ../path/to/video.mp4

# Video file → annotated output (headless)
./run.sh ../path/to/video.mp4 --no-display --output out.mp4

# Parameters ချိန်ညှိခြင်း
./run.sh ../path/to/video.mp4 --no-display --output out.mp4 \
  --threshold 80 --min-area 300 --alpha 1.5 --iters 20

# မြန်မြန် စမ်းကြည့်ဖို့ frame ၁၀၀ ပဲ process လုပ်ခြင်း
./run.sh ../path/to/video.mp4 --no-display --output out.mp4 --max-frames 100

# CPU thread ကို 4 thread ပဲ ကန့်သတ်ခြင်း
./run.sh ../path/to/video.mp4 --no-display --output out.mp4 --threads 4
```

Preview window သုံးချင်ရင် `--no-display` ကို မထည့်ပါနဲ့။ Display မရှိတဲ့ environment မှာတော့ script က အလိုအလျောက် headless mode ကို ပြောင်းပေးပါတယ်။

`main.py` ကို တိုက်ရိုက်ခေါ်ချင်ရင်လည်း ရပါတယ်:

```bash
cd src_python
.venv/bin/python main.py ../path/to/video.mp4 --no-display -o ../out.mp4
```

---

## Parameters — Default Values

| Option | Default | အဓိပ္ပာယ် |
|---|---:|---|
| `source` (positional) | `0` | Camera index (ဥပမာ `0`, `1`) သို့မဟုတ် video file path |
| `-o`, `--output` | မရှိ | Annotated video (`.mp4`) သိမ်းမယ့် path |
| `--no-display` | off | OpenCV preview window မဖွင့်ဘဲ run လုပ်ခြင်း |
| `--scale` | `0.5` | Flow တွက်တဲ့အခါ frame ကို ချုံ့မယ့် factor (`0 < scale <= 1`) |
| `--alpha` | `1.5` | Horn-Schunck smoothness weight |
| `--iters` | `20` | Horn-Schunck iteration အရေအတွက် |
| `--threshold` | `65` | $\lambda_1$ map ပေါ်က binary threshold (0–255) |
| `--min-area` | `250` | သိမ်းထားမယ့် contour အနည်းဆုံး area (small-image pixel ယူနစ်) |
| `--max-frames` | `0` | အများဆုံး process လုပ်မယ့် frame အရေအတွက် (`0` = အားလုံး) |
| `--threads` | မကန့်သတ် | OpenCV / NumPy / BLAS / FastICA သုံးမယ့် CPU thread အများဆုံးအရေအတွက် (`>= 1`) |

---

## Parameter Tuning Guide (အသေးစိတ်)

### 1. `--threshold` (default `65`)

$\lambda_1$ map ကို frame တစ်ခုချင်းစီရဲ့ 99.5 percentile နဲ့ normalize လုပ်ထားတဲ့ `[0, 255]` ပေါ်မှာ threshold ဖြတ်ပါတယ်။

- **တန်ဖိုး မြင့်ရင် (75–100):** ရွေ့လျားမှု အားနည်းတာတွေ၊ noise တွေ ဖယ်ထွက်ပြီး box အရေအတွက် လျော့မယ်။ ဒါပေမယ့် နှေးတဲ့/သေးတဲ့ object တွေ လွတ်နိုင်တယ်။
- **တန်ဖိုး နိမ့်ရင် (40–55):** နှေးတဲ့ object၊ သေးတဲ့ object ပိုဖမ်းနိုင်တယ်။ ဒါပေမယ့် camera noise၊ မြူ/နှင်း၊ မိုးရွာတာ၊ lighting ပြောင်းတာကြောင့် false box တွေ များလာနိုင်တယ်။

**ဘယ်အချိန်ညှိမလဲ**
- Box တွေ အရမ်းများပြီး noise များနေရင် → `75–100`
- Object ရွေ့တာ နှေးပြီး လွတ်နေရင် → `40–55`
- ရလဒ်က frame တစ်ခုနဲ့တစ်ခု မတည်ငြိမ်ရင် → နည်းနည်းချင်း (5–10 စီ) စမ်းပါ

### 2. `--min-area` (default `250`)

ဒါက **flow တွက်တဲ့ small-image pixel** ယူနစ်ဖြစ်ပြီး original frame pixel မဟုတ်ပါဘူး။  
`--scale 0.5` ဆိုရင် small image က မူလရဲ့ တစ်ဝက်ဖြစ်လို့ `min_area = 250` က မူလ resolution ရဲ့ pixel area 1000 နဲ့ ညီပါတယ်။

- **မြင့်ရင်:** သေးငယ်တဲ့ noise box တွေ ဖယ်ထွက်မယ်။ ဝေးနေတဲ့ object လည်း လွတ်နိုင်တယ်။
- **နိမ့်ရင်:** သေးတဲ့/ဝေးတဲ့ object ဖမ်းနိုင်တယ်။ noise box တွေ ပါလာနိုင်တယ်။

**အရေးကြီး:** `--scale` ကိုပြောင်းရင် `min-area` ကိုလည်း area ratio $(scale)^2$ အတိုင်း ညှိပါ။  
ဥပမာ `scale` ကို `0.5` ကနေ `0.75` တင်ရင် area က $(0.75/0.5)^2 = 2.25$ ဆ တိုးလို့ `min-area` ကို `250 × 2.25 ≈ 560` လောက်တင်သင့်ပါတယ်။

### 3. `--alpha` (default `1.5`)

Horn-Schunck ရဲ့ smoothness weight ဖြစ်ပါတယ်။ Equation ထဲမှာ $\alpha^2$ အဖြစ်ပါဝင်လို့ တန်ဖိုးပြောင်းတဲ့အကျိုးသက်ရောက်မှု အတော်သိသာပါတယ်။

- **မြင့်ရင် (2.0–3.0):** flow field ပိုချောမွေ့၊ noise နည်း၊ ရွေ့လျားမှုကို ပိုပြန့်စေတယ်။ ဒါပေမယ့် သေးငယ်တဲ့/အမြန်မြင့်တဲ့ object ရဲ့ ရွေ့လျားမှု ပျောက်သွားနိုင်တယ်။
- **နိမ့်ရင် (0.5–1.0):** အသေးစိတ် ပိုထင်ရှားတယ်။ ဒါပေမယ့် noise/edges တွေ ပိုများလာနိုင်တယ်။

### 4. `--iters` (default `20`)

Horn-Schunck iteration အရေအတွက်ဖြစ်ပါတယ်။

- **မြင့်ရင် (25–50):** flow ပိုတည်ငြိမ်ပြီး ရွေ့လျားမှု ပိုပြန့်နိုင်တယ်။ ဒါပေမယ့် frame rate ကျနိုင်တယ်။
- **နိမ့်ရင် (10–15):** မြန်တယ်။ ဒါပေမယ့် flow မပြည့်စုံဘဲ box ခွဲထွက်တာ/လွတ်တာ ဖြစ်နိုင်တယ်။

### 5. `--scale` (default `0.5`)

Paper မှာလို width/height ကို တစ်ဝက်ချုံ့ပြီး flow တွက်ပါတယ်။

- **လျှော့ရင် (ဥပမာ `0.35–0.45`):** ပိုမြန်တယ်။ ဒါပေမယ့် သေးငယ်တဲ့ object ရဲ့ အသေးစိတ် ဆုံးရှုံးနိုင်တယ်။
- **တင်ရင် (ဥပမာ `0.65–1.0`):** သေးငယ်တဲ့ object ပိုဖမ်းနိုင်တယ်။ ဒါပေမယ့် နှေးလာပြီး `min-area` ကိုလည်း ညှိဖို့လိုတယ်။

### 6. `--output`, `--no-display`, `--max-frames`

- `--output out.mp4` → annotated video ကို **run.sh ခေါ်တဲ့ directory** ထဲမှာ သိမ်းတယ်။
- `--no-display` → GUI မလိုဘဲ run လုပ်တယ် (server/SSH/headless အတွက်)။
- `--max-frames 100` → video ရဲ့ ပထမ frame ၁၀၀ ပဲ စမ်းပြီး parameter ချိန်ညှိရလွယ်တယ်။

### 7. `--threads` (default: မကန့်သတ်)

CPU thread အသုံးပြုမှုကို ကန့်သတ်ချင်ရင် `--threads N` ပေးပါ။ `N` က `1` နဲ့အထက် ဖြစ်ရပါမယ်။

```bash
./run.sh video.mp4 --no-display --output out.mp4 --threads 2
./run.sh video.mp4 --no-display --output out.mp4 --threads=4
```

ဒီ option က အောက်ပါ thread အသုံးပြုမှုတွေကို ကန့်သတ်ပါတယ်:

- **OpenCV** — `cv2.setNumThreads(N)` (filter, resize, morphology စသည်)
- **NumPy / BLAS / OpenMP / MKL** — `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS` ကို import မလုပ်ခင် set လုပ်ခြင်း
- **scikit-learn / FastICA** — `threadpoolctl` ဖြင့် runtime မှာ thread limit ချခြင်း

**ဘယ်အချိန်သုံးသင့်လဲ**
- အခြား app / server process တွေနဲ့ CPU မျှဝေသုံးရင် → `--threads 2` သို့မဟုတ် `3`
- CPU အပြည့်အသုံးချပြီး fan/heat မလိုချင်ရင် → `--threads 1`–`2`
- Background မှာ job များစွာ တစ်ပြိုင်နက် run ချင်ရင် → job တစ်ခုချင်းစီကို thread နည်းနည်းသတ်မှတ်ပါ
- **မထည့်ရင်** available CPU core အားလုံးကို အသုံးချပြီး အမြန်ဆုံးဖြစ်ပါတယ်။

> **မှတ်ချက်:** Thread နည်းလေ အမြန်နှုန်း နည်းလာနိုင်ပါတယ် (အထူးသဖြင့် `--threads 1`)။ ဒါပေမယ့် result (boxes) ကတော့ thread အရေအတွက်ပေါ် မူတည်ပြီး မပြောင်းလဲပါဘူး။

---

## Tuning Workflow (အကြံပြုနည်းလမ်း)

1. **Default နဲ့ အရင်စမ်းပါ**
   ```bash
   ./run.sh video.mp4 --no-display --output out.mp4 --max-frames 100
   ```
2. **`out.mp4` ကိုကြည့်ပြီး ပြဿနာခွဲပါ**
   - Box များလွန်း / noise box များ → `--threshold` တင်ပါ (75–100)၊ `--min-area` တင်ပါ၊ `--alpha` တင်ပါ (1.8–2.5)။
   - Object လွတ်နေတယ် → `--threshold` လျှော့ပါ (40–55)၊ `--min-area` လျှော့ပါ၊ `--scale` တင်ပါ (0.6–0.75)။
   - Frame rate နည်းလွန်း → `--scale` လျှော့ပါ (0.35–0.4)၊ `--iters` လျှော့ပါ (10–15)။
   - CPU အသုံးများလွန်း / အခြား app နှေးနေတယ် → `--threads 2` သို့မဟုတ် `--threads 3` ဖြင့် ကန့်သတ်ပါ။
   - Box ခွဲထွက်နေတယ် (object တစ်ခုကို box နှစ်ခု) → `--iters` တင်ကြည့်ပါ (25–40)၊ `--alpha` နည်းနည်းတင်ကြည့်ပါ။
3. **တစ်ခါကို parameter တစ်ခုပဲ ပြောင်းပြီး နှိုင်းယှဉ်ပါ**
4. **အဆင်ပြေတဲ့တန်ဖိုးတွေကို မှတ်ထားပြီး run.sh command မှာ အမြဲထည့်ပါ**

ဥပမာ နေ့ခင်းနေရောင်အောက် ကားလမ်းဗီဒီယိုအတွက်:

```bash
./run.sh road.mp4 --no-display --output road_out.mp4 \
  --threshold 80 --min-area 300 --alpha 1.5 --iters 20
```

---

## Code ထဲက ချိန်ညှိနိုင်တဲ့ အခြား constants (main.py)

CLI option မဟုတ်ဘဲ code ထဲမှာ ရှိတဲ့ constants တွေဖြစ်လို့ လိုအပ်မှသာ ပြင်ပါ:

| Constant | တန်ဖိုး | နေရာ | အကျိုးသက်ရောက်မှု |
|---|---:|---|---|
| FastICA `max_iter` | `200` | `separate_foreground_ica` | ICA convergence အများဆုံး iteration |
| FastICA `tol` | `1e-3` | `separate_foreground_ica` | Convergence tolerance |
| PCA window | `3×3` | `pca_major_eigenvalue_map` | Paper အတိုင်း pixel ၉ ခု |
| Normalization percentile | `99.5` | `pca_major_eigenvalue_map` | $\lambda_1$ ကို `[0,255]` ပြောင်းတဲ့အခါ သုံးတဲ့ percentile |
| `kernel_close` | `9×9` ellipse | `detect_moving_boxes` | Motion mask အပေါက်တွေ ပိတ်တဲ့ kernel |
| `kernel_dilate` | `5×5` ellipse | `detect_moving_boxes` | Canny edges ကို motion area နဲ့ ပေါင်းတဲ့အခါ သုံးတဲ့ dilation |
| Canny thresholds | `50, 150` | `detect_moving_boxes` | Spatial edge detection |

> **အကြံပြုချက်:** Object တစ်ခုတည်းက box နှစ်ခုခွဲထွက်တဲ့ပြဿနာက မကြာခဏ H-S flow က texture မဲ့ object ရဲ့ အတွင်းပိုင်းမှာ အားနည်းပြီး edge တွေမှာပဲ မြင့်နေတာကြောင့် ဖြစ်တတ်ပါတယ်။ ဒီအခါ `kernel_close` ကို `15×15`–`25×25` လောက်တင်ကြည့်တာ သို့မဟုတ် `--iters` ကို 25–40 လောက်တင်ကြည့်တာ စမ်းနိုင်ပါတယ်။ ဒါပေမယ့် kernel အရမ်းကြီးရင် နီးနားချင်း object နှစ်ခုကို box တစ်ခုတည်း ပေါင်းသွားနိုင်ပါတယ်။

---

## သတိပြုရမည့် ကန့်သတ်ချက်များ

- **Object နဲ့ camera ရွေ့နှုန်းတူနေရင်** (relative motion မရှိရင်) optical flow မထွက်လို့ detect လုပ်ရခက်ပါတယ်။
- **Camera shake / လှုပ်ရှားနေတဲ့ background** မှာ background flow ကြီးလာလို့ false box တွေ များနိုင်ပါတယ်။ ICA က ကူညီပေမယ့် အကန့်အသတ်ရှိပါတယ်။
- Object ရဲ့ **အရှိန်ပြင်းအား** ကို optical flow ကနေတွက်တာမို့ frame rate နဲ့ object အမြန်နှုန်းပေါ် မူတည်ပြီး နှေးတဲ့ object တွေ လွတ်နိုင်ပါတယ်။
- **Min-area ယူနစ်** က small-image pixel ဖြစ်တာကို သတိထားပါ။ `--scale` ပြောင်းရင် `--min-area` ပါ ညှိပါ။
- Processing သည် frame တစ်ခုချင်းစီကို real-time ထက် နှေးနိုင်တာမို့ `--output` နဲ့ offline ပြန်ကြည့်ဖို့ အကြံပြုပါတယ်။
- `--output` မပေးထားရင် result ကို preview window မှာပဲ မြင်ရမှာဖြစ်ပြီး video file မသိမ်းပါဘူး။
