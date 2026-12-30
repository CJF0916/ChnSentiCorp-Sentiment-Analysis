# 中文商品评论情感分析系统（基于 ChnSentiCorp 数据集）
基于 **PyTorch + BERT-base-Chinese** 的中文评论情感二分类项目，包含真实数据清洗与零泄漏划分、三组对照实验、TensorBoard 训练日志、最佳权重保存、独立推理脚本与 Flask + 原生 HTML/CSS/JS 前端实时推理。

> 选题依据：超星课程通知明确允许「文本分类等任意人工智能相关项目」；《深度学习案例项目要求》的视觉/图片上传条款在本项目中按文本模态做等价适配（文本输入与长度校验、12 张真实评论样例卡片、文本二分类混淆矩阵、Attention 关键词可解释性），评分项一一对应。

## 1. 开源平台链接
- 平台：GitHub
- 项目地址：[https://github.com/CJF0916/ChnSentiCorp-Sentiment-Analysis](https://github.com/CJF0916/ChnSentiCorp-Sentiment-Analysis)（公开仓库，与 `source_repository.txt` 内容一致）
- 模型权重说明：`models/best_model.pth`（391 MB）大于 GitHub 单文件 100 MB 限制，已写入 `.gitignore`，不提交至仓库；权重文件随交付压缩包一并提供。后续可自行上传至仓库 Releases 页面，下载后放回 `models/` 目录即可。TensorBoard 日志（`runs/` 下 `events.out.tfevents.*`）与全部源代码均保存在仓库内。
- 百度网盘链接：通过网盘分享的文件：深度学习案例期末作业
  链接: [https://pan.baidu.com/s/1lRX6cpjD8Tq9oJJfXqBJ2g?pwd=1111](https://pan.baidu.com/s/1lRX6cpjD8Tq9oJJfXqBJ2g?pwd=1111)
  提取码: 1111

## 2. 目录结构
```
├── README.md                  # 本文件（与报告第 11 节运行说明一致）
├── requirements.txt           # 依赖清单
├── source_repository.txt      # 开源平台链接登记
├── Dockerfile                 # 容器化部署（拓展可选）
├── push_to_github.sh          # 一键推送到本人 GitHub 仓库
├── src/
│   ├── config.py              # 路径、随机种子与三组实验配置
│   ├── prepare_data.py        # 下载、清洗、哈希去重、划分数据集、生成样例卡片
│   ├── dataset.py             # Dataset / DataLoader、字符词表、文本增强
│   ├── model.py               # TextCNN / BertClassifier（训练与推理共用）
│   ├── train.py               # 完整训练循环 + TensorBoard 记录 + 最佳权重保存
│   ├── evaluate.py            # 测试指标、混淆矩阵、案例与 Attention 可视化
│   ├── predict.py             # 单条评论独立推理
│   ├── predict_helper.py      # 公用推理函数
│   └── app.py                 # Flask 后端与 REST API
├── frontend/
│   ├── macaron.html           # 默认首页：粉色马卡龙风格，单文件自包含
│   ├── index.html             # 经典版页面（/classic 路由访问）
│   ├── style.css
│   └── script.js
├── dataset/
│   ├── dataset_manifest.csv   # 划分清单（split, label, text_hash, char_len）
│   ├── clean_data.csv         # 清洗后的真实文本与标签
│   ├── char_vocab.json        # E1 字符词表
│   └── samples/               # 12 张真实评论样例卡片图
├── runs/                      # 3 组真实 TensorBoard 日志与训练历史
├── models/
│   ├── best_model.pth         # 最佳权重（.gitignore 忽略，不上传 GitHub）
│   └── model_config.json      # 模型配置与版本
├── outputs/                   # 训练曲线、混淆矩阵、测试指标、页面截图
├── report/                    # 项目设计报告 .docx 与图表生成脚本
└── video/                     # 演示视频 MP4 与链接说明
```

## 3. 环境安装
依赖版本以 `requirements.txt` 为准。参考实测环境：Python 3.11，PyTorch、transformers、TensorBoard、Flask 配套版本。
```bash
python -m venv .venv
# Windows 激活环境
.venv\Scripts\activate
# macOS / Linux 激活环境
# source .venv/bin/activate

pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## 4. 数据集获取
数据来自公开语料 [lansinuote/ChnSentiCorp](https://huggingface.co/datasets/lansinuote/ChnSentiCorp)，仅用于课程学习与学术评测。本项目不重新分发数据集，脚本运行时在线拉取。
```bash
python src/prepare_data.py
```
脚本完成 HTML/URL 清洗、SHA-256 哈希去重（剔除跨集合重复样本），校验训练、验证、测试集无交集，生成 `dataset_manifest.csv`、12 张样例卡片、类别分布与文本长度分布图。
清洗后划分：train 8249 / validation 843 / test 814。

## 5. 模型训练（三组对照实验，写入 TensorBoard）
```bash
python src/train.py --exp E1                 # 字符级 TextCNN 基线
python src/train.py --exp E2                 # BERT 冻结主干，仅训练分类头
python src/train.py --exp E3 --save-global   # 解冻末 2 层 + 随机词遮盖，保存 best_model.pth
```
每组实验日志独立保存至 `runs/<实验名>/`，包含 `events.out.tfevents.*`、`training_history.json`。记录训练损失、验证损失、训练准确率、验证准确率、学习率变化。随机种子固定为 42，依据验证集准确率保存最优权重。

## 6. TensorBoard 可视化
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
> 在线体验地址：[https://a8e51d02860bed6cd.app.workbuddy.host/?sharecode=S6LEVATDHK](https://a8e51d02860bed6cd.app.workbuddy.host/?sharecode=S6LEVATDHK)
> 【课程临时沙箱，仅供作业评审，服务随时回收失效，正式复现以本地部署为准】

推荐 Python 3.10~3.11（64 位），项目根目录执行：
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
python src/app.py
# 浏览器打开 http://127.0.0.1:5000
```
首次加载权重（391 MB）耗时约 10–30 秒；端口占用时可更换端口：`PORT=5001 python src/app.py`。
若仅运行网页演示、不需要复现训练绘图，只安装 `torch transformers flask` 即可。

默认首页为粉色马卡龙风格 `macaron.html`；经典界面访问 `http://127.0.0.1:5000/classic`。
直接双击 HTML 只能查看静态页面，无法调用后端推理；必须启动 Flask 服务才可以实时预测文本。

接口列表：
- `GET /`：默认首页
- `GET /classic`：经典页面
- `GET /health`：服务健康检测
- `GET /model-info`：读取模型基础信息
- `POST /predict`：文本预测，入参 JSON `{"text": "..."}`

前端推理结果由 `models/best_model.pth` 实时计算，返回分类标签、置信度、全部类别概率、推理耗时、Attention 关键词；空文本、超长文本、非法请求会返回明确错误提示。

## 9. 模型文件说明
- `models/best_model.pth`：保存 `state_dict`、配置信息、最优轮次、验证集准确率、标签名称，`app.py`、`predict.py` 共用加载。
- `models/model_config.json`：记录模型名称、版本、类别顺序、最大文本长度、最佳验证准确率。

## 10. 实验结果（独立测试集 814 条，全程未参与训练、调参）
| 实验 | 模型与关键设置 | 最佳 Epoch | 验证准确率 | 验证 Loss |
|---|---|---|---|---|
| E1 | 字符级 TextCNN（从零训练） | 5 | 87.90% | 0.2902 |
| E2 | BERT 冻结主干 + 分类头 | 3 | 87.07% | 0.4226 |
| E3 | 解冻末 2 层 + 随机词遮盖 + warmup（最终选用模型） | 3 | **91.10%** | **0.2275** |

最终模型测试指标：Accuracy **93.86%**（764/814）、Macro-Precision 93.36%、Macro-Recall 94.11%、Macro-F1 **93.68%**、ROC-AUC **0.9755**、测试 Loss 0.1891。
CPU 单条推理平均 133.95 ms（batch=1，不含网络传输延迟）。
混淆矩阵、5 个正确样例、2 个错误样例、Attention 权重可视化图，存放于 `outputs/`，详细分析见报告第 7 节。

> 补充说明：测试集准确率高于验证集，由数据集随机划分带来的分布差异造成，属于正常现象。

## 11. 容器化部署（拓展可选）
```bash
docker build -t chnsenti-classifier:v1 .
docker run -d --name chnsenti-app -p 5000:5000 chnsenti-classifier:v1
```
该功能为拓展内容，未强制要求复现。

## 12. 配置 Git 身份（推送源码到个人 GitHub）
```bash
git config --global user.name "CJF0916"
git config --global user.email "1798415897@qq.com"
```
仓库地址填写到 `source_repository.txt` 和报告封面保持一致。

## 13. 已知问题
1. 无 GPU 环境时 BERT 训练速度偏慢（数十分钟），但 CPU 单条推理耗时在 1 秒以内，满足演示要求。
2. 首次运行需要联网下载 ChnSentiCorp 数据集、`google-bert/bert-base-chinese` 模型权重；离线复现需要提前保留 Hugging Face 本地缓存。
3. 本任务为二分类，前端展示全部两个类别的概率。
4. 带有转折、隐含否定的评论容易误判，错误案例分析详见报告第 7.3 节。

---
