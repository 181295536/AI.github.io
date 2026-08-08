# 织音 · AI 歌词生成器

在线版本：<https://181295536.github.io/AI.github.io/>

这是根据原始 PyTorch RNN 脚本重构的完整 Web 项目。它保留了“中文分词、构建数据集、训练 RNN、根据起始文字续写”的核心流程，并提供交互式网页和独立 REST API。

## 项目结构

```text
app/
  api/routes.py                # 独立 API 路由
  ml/data.py                   # 分词、词表与数据集
  ml/model.py                  # RNN 网络
  ml/training.py               # 训练流程
  services/lyrics_generator.py # 模型加载和生成服务
  main.py                      # FastAPI 入口
data/lyrics.txt                # UTF-8 训练语料（可替换）
static/                        # 交互式网页
train.py                       # 训练命令
```

## 安装与运行

推荐 Python 3.10～3.12。在项目目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train.py --epochs 30
python -m uvicorn app.main:app --reload
```

打开 <http://127.0.0.1:8000> 使用网页，打开 <http://127.0.0.1:8000/docs> 查看并调试接口。

当前电脑上如果存在你提供的旧模型与语料：

- `D:\PythonProject\python_to_object\nlp\model\model.pth`
- `D:\PythonProject\python_to_object\nlp\jaychou_lyrics.txt`

服务会自动识别并加载它们，无需重新训练。旧版 `state_dict` 的参数名和词表会自动转换。也可通过环境变量指定其他位置：

```powershell
$env:LYRICS_MODEL_PATH = "D:\path\model.pth"
$env:LYRICS_CORPUS_PATH = "D:\path\jaychou_lyrics.txt"
python -m uvicorn app.main:app --reload
```

如需使用自己的歌词语料，把 UTF-8 文本放到 `data/lyrics.txt`（建议一行一句），再重新运行训练命令。也可指定其他文件：

```powershell
python train.py --corpus D:\your-data\lyrics.txt --epochs 80
```

## 路由接口

### 生成歌词

`POST /api/v1/lyrics/generate`

```json
{
  "start_text": "夜风吹过安静的长街",
  "length": 40,
  "temperature": 0.85,
  "top_k": 12,
  "seed": 42
}
```

`temperature` 越小越稳定，越大越随机；设置相同 `seed` 可复现结果。

### 其他接口

- `GET /api/v1/health`：服务健康检查
- `GET /api/v1/model/status`：查看模型状态、词表大小和训练信息
- `GET /docs`：FastAPI 自动生成的交互式接口文档

## 测试

```powershell
python -m pytest
```

## GitHub Pages 部署

仓库根目录的 `index.html` 和 `web-app.js` 是纯静态版本。PyTorch 模型通过
`scripts/export_web_model.py` 转换为 `web-model/lyrics_rnn.onnx`，使用 ONNX Runtime Web
直接在访问者浏览器中推理，因此 GitHub Pages 不需要 Python 后端。

重新导出网页模型：

```powershell
python -m pip install -r requirements-export.txt
python scripts\export_web_model.py
```

推送到 `main` 后，`.github/workflows/pages.yml` 会自动发布网站。
