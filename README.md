# 中文商品评论情感分析系统（ChnSentiCorp）

基于 **PyTorch + BERT-base-Chinese** 的中文评论情感二分类项目，包含真实数据清洗与零泄漏划分、三组对照实验、TensorBoard 日志、最佳权重保存、独立推理脚本与 Flask + 原生 HTML/CSS/JS 前端实时推理。

> 选题依据：超星课程通知明确允许「文本分类等任意人工智能相关项目」；《深度学习案例项目要求》的视觉/图片上传条款在本项目中按文本模态做等价适配（文本输入与长度校验、12 张真实评论样例卡片、文本二分类混淆矩阵、Attention 关键词可解释性），评分项一一对应。

## 1. 开源平台链接

- 平台：GitHub
- 项目地址：https://github.com/CJF0916/ChnSentiCorp-Sentiment-Analysis （公开仓库，与 `source_repository.txt` 一致）
- 模型权重获取：`models/best_model.pth`（391 MB）超过 GitHub 单文件 100 MB 限制，未随仓库提交，已随交付压缩包提供，也可在仓库 Releases 页面下载后放回 `models/` 目录。TensorBoard 日志（`runs/` 下的 `events.out.tfevents.*`）与全部源代码均在仓库内。

## 2. 目录结构

```
├── README.md                  # 本文件（与报告第 11 节运行说明一致）
├── requirements.txt           # 依赖清单
├── source_repository.txt      # 开源平台链接登记
├── Dockerfile                 # 容器化部署
├── push_to_github.sh          # 一键推送到本人 GitHub 仓库
├── src/
│   ├── config.py              # 路径、种子与三组实验配置
│   ├── prepare_data.py        # 下载、清洗、哈希去重、划分与样例卡片生成
│   ├── dataset.py             # Dataset / DataLoader、字符词表、文本增强
│   ├── model.py               # TextCNN / BertClassifier（训练与推理共用）
│   ├── train.py               # 完整训练循环 + TensorBoard + 最佳权重保存
│   ├── evaluate.py            # 测试指标、混淆矩阵、案例与 Attention 可视化
│   ├── predict.py             # 单条评论独立推理
│   ├── predict_helper.py      # 公用推理函数
│   └── app.py                 # Flask 后端与 REST API
├── frontend/
│   ├── macaron.html           # 默认首页：粉色马卡龙风格，单文件自包含
│   ├── index.html             # 经典版页面（/classic 可访问）
│   ├── style.css
│   └── script.js
├── dataset/
│   ├── dataset_manifest.csv   # 划分清单（split, label, text_hash, char_len）
│   ├── clean_data.csv         # 清洗后的真实文本与标签
│   ├── char_vocab.json        # E1 字符词表
│   └── samples/               # 12 张真实评论样例卡片图
├── runs/                      # 3 组真实 TensorBoard 日志与训练历史
├── models/
│   ├── best_model.pth         # 最佳权重
│   └── model_config.json      # 模型配置与版本
├── outputs/                   # 曲线、混淆矩阵、测试指标、真实页面截图
├── report/                    # 项目设计报告 .docx 与生成脚本
└── video/                     # 演示视频 MP4 与链接说明
```

## 3. 环境安装

实测环境：Python 3.11.1、PyTorch 2.15.0+cu132（CPU 模式）、transformers 5.22.1、TensorBoard 2.22.0、Flask 3.1.3。

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 4. 数据集获取

数据来自公开真实语料 [lansinuote/ChnSentiCorp](https://huggingface.co/datasets/lansinuote/ChnSentiCorp)，仅限课程学习与学术评测。首次运行自动下载并清洗：

```bash
python src/prepare_data.py
```

脚本完成 HTML/URL 清洗、按 SHA-256 哈希去重（含跨集合重复剔除）、校验三集合交集为 0，并生成 `dataset_manifest.csv`、12 张样例卡片与类别/长度分布图。清洗后划分：train 8249 / validation 843 / test 814。

## 5. 模型训练（三组实验，写入 TensorBoard）

```bash
python src/train.py --exp E1                 # 字符级 TextCNN 基线
python src/train.py --exp E2                 # BERT 冻结主干 + 分类头
python src/train.py --exp E3 --save-global   # 解冻末2层 + 词遮盖，保存 models/best_model.pth
```

每组实验独立写入 `runs/<实验名>/`（`events.out.tfevents.*`、`training_history.json`、`best_model.pth`），记录 `Loss/train`、`Loss/val`、`Accuracy/train`、`Accuracy/val`、`LearningRate`。随机种子固定为 42，最佳权重按验证集准确率选择。

## 6. TensorBoard

```bash
tensorboard --logdir runs --port 6006
# 浏览器打开 http://localhost:6006
```

## 7. 模型评估与单条推理

```bash
python src/evaluate.py
python src/predict.py --text "房间干净整洁，前台服务热情" --json
```

## 8. 前端启动（本地环境）

**在线体验（无需安装）**：https://a8e51d02860bed6cd.app.workbuddy.host/?sharecode=S6LEVATDHK
打开即可对任意评论实时推理。该地址由课程沙箱临时发布，随沙箱回收可能失效，正式提交与评分复现请以本地运行为准；链接中的 `?sharecode=...` 为访问凭据，复制时需完整保留。若把本项目推到公开仓库，等同于公开此演示地址。

需要 Python 3.10–3.11（64 位），在解压后的项目根目录执行：

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
python src/app.py
# 浏览器打开 http://127.0.0.1:5000
```

首次启动需加载 391 MB 权重，约 10–30 秒；端口被占用时可用 `PORT=5001 python src/app.py` 更换端口。若只想跑网页、不复现训练与图表，仅安装 `torch transformers flask` 即可。

默认首页为粉色马卡龙风格（`macaron.html`，单文件自包含，可直接双击打开离线示例）；原经典界面保留在 `http://127.0.0.1:5000/classic`。双击打开 HTML 时无法调用本地后端，需通过上述地址访问才能对任意文本实时推理。

接口：`GET /`、`GET /classic`、`GET /health`、`GET /model-info`、`POST /predict`（JSON `{"text": "..."}`）。前端结果全部由 `models/best_model.pth` 实时推理得到，包含类别、置信度、全部类别概率、耗时与 Attention 关键词；空值、超长与非法请求会返回明确错误提示。

## 9. 模型文件说明

- `models/best_model.pth`：包含 `state_dict`、`cfg`、`best_epoch`、`val_acc`、`label_names`；由 `src/app.py` 与 `src/predict.py` 共同加载。
- `models/model_config.json`：模型名称、版本、类别顺序、max_length、最佳验证准确率。

## 9.1 实测结果（独立测试集 814 条，未参与训练与调参）

| 实验 | 模型与关键设置 | 最佳 Epoch | 验证准确率 | 验证 Loss |
|---|---|---|---|---|
| E1 | 字符级 TextCNN（从零训练） | 5 | 87.90% | 0.2902 |
| E2 | BERT 冻结主干 + 分类头 | 3 | 87.07% | 0.4226 |
| E3 | 解冻末 2 层 + 随机词遮盖 + warmup（最终模型） | 3 | **91.10%** | **0.2275** |

最终模型测试指标：Accuracy **93.86%**（764/814）、Macro-Precision 93.36%、Macro-Recall 94.11%、Macro-F1 **93.68%**、ROC-AUC **0.9755**、测试 Loss 0.1891、CPU 单条推理平均 133.95 ms（batch=1，不含网络传输）。混淆矩阵、5 个正确案例与 2 个错误案例、Attention 关键词权重图见 `outputs/` 与报告第 7 节。

## 10. 容器化部署（可选）

```bash
docker build -t chnsenti-classifier:v1 .
docker run -d --name chnsenti-app -p 5000:5000 chnsenti-classifier:v1
```

## 11. 推送源码到个人 GitHub 仓库

```bash
./push_to_github.sh <你的GitHub用户名> <仓库名>
# 将输出的真实 URL 填入 source_repository.txt 与报告封面
```

## 12. 已知问题

- 无 GPU 环境下 BERT 训练较慢（约数十分钟），但 CPU 单条推理在 1 秒内。
- 首次运行需联网下载 `lansinuote/ChnSentiCorp` 与 `google-bert/bert-base-chinese`；离线复现请保留 Hugging Face 缓存目录。
- 二分类任务仅有 2 个类别，前端按概率降序展示全部类别（等价于 Top-3 的完整信息）。
- 转折句与隐含否定评论仍是主要误判来源，详见报告第 7.3 节。
