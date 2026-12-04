# VideoFinder

[English](README.md) | **繁體中文**

[![Tests](https://github.com/yu-ken0207/VideoFinder/actions/workflows/test.yml/badge.svg)](https://github.com/yu-ken0207/VideoFinder/actions/workflows/test.yml) [![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

上傳影片、描述要找的東西（例如「穿紅衣服的人」），VideoFinder 會每秒擷取一張畫面，交給本機 Ollama 的視覺模型（gemma4:12b）判斷有沒有出現，結果即時顯示在網頁上。用 FastAPI 和 OpenCV 寫，影片不會離開你的電腦。

![VideoFinder 示範：上傳影片、輸入「a black SUV」，每秒的結果一張張出來，第 5 秒找到](docs/demo.gif)

示範找的是 `a black SUV`（黑色休旅車）：第 0～4 秒都沒有，第 5 秒找到後就停止。等模型的部分有快轉，用 RTX 5070（12 GB）每張約 20 秒。

示範影片：Pexels 上 [Marc Espejo](https://www.pexels.com/@badkz777/) 拍的 [Man Cycling on Town Streets](https://www.pexels.com/video/man-cycling-on-town-streets-12076839/)。影片本身沒有放在這個 repo，想試一樣的搜尋請到 Pexels 下載。

## 功能

- 上傳影片並輸入要搜尋的目標描述
- 以 FastAPI 提供 Web 服務
- 使用 OpenCV 每秒擷取一張畫面
- 使用 Ollama `gemma4:12b` 分析圖片內容
- 即時串流回傳每張畫面的分析結果

## 技術組成

- Python 3.12
- FastAPI
- Uvicorn
- OpenCV
- Ollama Python client
- Jinja2

## 專案結構

```text
VideoFinder/
├── app.py
├── main.py
├── requirements.txt
├── docs/
│   └── demo.gif
├── templates/
│   └── index.html
└── tests/
```

說明：

- `main.py`：主要 Web 應用入口
- `app.py`：較早期的命令列版本，用來直接分析單支影片
- `templates/index.html`：前端頁面
- `uploads/`、`frames/`：第一次執行時自動建立，放上傳的影片和擷取的畫面，不會進 git

## 環境需求

啟動本專案前，請先確認：

1. 已安裝 Conda
2. 已建立名為 `VideoFinder` 的 conda 環境
3. 已安裝本專案需要的 Python 套件
4. 本機 Ollama 服務已啟動
5. 已下載模型 `gemma4:12b`

## 建立環境

如果尚未建立環境，可執行：

```bash
conda create -y -n VideoFinder python=3.12 pip
conda activate VideoFinder
pip install -r requirements.txt
```

如果你的 shell 尚未初始化 conda，先執行：

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate VideoFinder
```

## 安裝 Ollama 模型

請先啟動 Ollama，並下載視覺模型：

```bash
ollama pull gemma4:12b
```

想換別的視覺模型，改 `main.py` 的 `VISION_MODEL`（`app.py` 裡的模型名稱也要一起改）。舊版說明用的 `llama3.2-vision` 在新版 Ollama 已經載入不了（`unknown model architecture: 'mllama'`）。

## 啟動專案

進入專案後執行：

```bash
cd VideoFinder
conda activate VideoFinder
uvicorn main:app --host 127.0.0.1 --port 8000
```

啟動後可在瀏覽器開啟：

```text
http://127.0.0.1:8000
```

Ollama 在另一台電腦的話，啟動前先指定位址：

```bash
export OLLAMA_HOST=http://<Ollama 那台電腦>:11434
```

## 使用方式

1. 開啟首頁
2. 上傳影片檔
3. 輸入想搜尋的目標描述
4. 點「開始分析這支影片」
5. 系統會顯示每秒擷取的一張畫面與分析結果

例如可輸入：

- `a person wearing a red shirt`
- `a man riding a bicycle`
- `a white car`
- `a black SUV`

## API

### `GET /`

回傳首頁 HTML。

### `POST /analyze`

上傳影片並開始分析。

表單欄位：

- `video`：影片檔案
- `object_str`：要搜尋的目標描述

回應方式：

- 使用串流 JSON 回傳每張畫面的分析結果

## 分析流程

1. 接收上傳影片
2. 將影片存到 `uploads/`
3. 使用 OpenCV 每秒擷取一張畫面
4. 對畫面做基礎影像前處理
5. 呼叫 Ollama 模型分析這張畫面
6. 將分析結果以串流方式回傳到前端

模型回答 YES 且信心 9 分以上（模型沒給分數也算）才算找到；找到第一張就停止，分析完會把模型從記憶體卸載。

## 注意事項

- 分析速度取決於影片長度、硬體效能與 Ollama 模型速度
- 本專案目前每秒只分析一張畫面
- 若 `gemma4:12b` 未下載或 Ollama 未啟動，分析會失敗
- `main.py` 內使用本機資料夾 `uploads/` 與 `frames/` 儲存中間檔

## 常見問題

### 1. `conda activate VideoFinder` 無法使用

先執行：

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate VideoFinder
```

### 2. 啟動後分析失敗

請檢查：

- Ollama 是否正在執行
- `gemma4:12b` 是否已下載
- 上傳影片格式是否可被 OpenCV 正常讀取

### 3. Python import 行為異常

如果你的 shell 另外設定了 `PYTHONPATH`，可能會載入到其他地方的套件。必要時可先執行：

```bash
unset PYTHONPATH
```

再重新啟用環境。

## 命令列版本

不開網頁、直接分析一支影片，可以用 `app.py`：

```bash
python app.py man-cycling-on-town-streets.mp4 "a black SUV"
```

## 測試

```bash
PYTHONPATH=. python -m unittest discover -s tests -p 'test_*.py'
```

測試用假的 Ollama 回答，不需要真的模型，檢查回答怎麼解析、信心分數門檻，以及每張畫面的結果有沒有一張一張串流回傳。每次 push 會在 GitHub Actions 自動跑。

## License

Apache-2.0，見 [LICENSE](LICENSE)。
