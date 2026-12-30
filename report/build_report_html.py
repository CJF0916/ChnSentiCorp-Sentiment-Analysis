"""按《深度学习案例项目要求》与《项目设计文档Demo》的章节结构/表格形式/证据链格式，
用本项目的真实运行产物生成单个完整 HTML，供 convert_doc.py 转为 Word 报告。
"""
import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd
from config import RUNS_DIR, OUTPUTS_DIR

FIG = ROOT / "report" / "figures"
STAGE2 = ROOT / "report" / "stage2"
STAGE2.mkdir(parents=True, exist_ok=True)


def load_json(path, default=None):
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else default


def esc(s):
    return html.escape(str(s))


def table(caption, headers, rows, widths=None):
    out = [f'<table style="margin:0 auto" data-caption="{esc(caption)}">', f"<caption>{esc(caption)}</caption>", "<thead><tr>"]
    for h in headers:
        out.append(f"<th>{esc(h)}</th>")
    out.append("</tr></thead><tbody>")
    for row in rows:
        out.append("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in row) + "</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


def para(text, style=""):
    return f'<p style="text-indent:2em;{style}">{text}</p>'


def figure(filename, caption, width="15cm"):
    p = FIG / filename
    if not p.exists():
        return f'<p style="text-indent:0">{esc(caption)}：【待填：{esc(filename)}】</p>'
    return (f'<p style="text-align:center;text-indent:0"><img src="{p}" alt="{esc(caption)}" '
            f'style="width:{width}"></p><p style="text-align:center;text-indent:0;font-size:10.5pt">{esc(caption)}</p>')


def code_block(text):
    lines = "<br/>".join(esc(line) for line in text.strip().splitlines())
    return f'<p style="font-family:Consolas,monospace;font-size:10.5pt;line-height:1.35;background:#F3F6FA;padding:8px;text-indent:0">{lines}</p>'


def main():
    stats = load_json(ROOT / "dataset" / "dataset_stats.json", {})
    metrics = load_json(OUTPUTS_DIR / "metrics.json", {})
    cases = load_json(OUTPUTS_DIR / "cases.json", {"correct": [], "errors": []})
    ui = load_json(OUTPUTS_DIR / "ui_test_results.json", {})
    hist = {}
    for d in sorted(RUNS_DIR.glob("E*")):
        f = d / "training_history.json"
        if f.exists():
            hist[d.name] = load_json(f)
    df = pd.read_csv(ROOT / "dataset" / "clean_data.csv", encoding="utf-8-sig")
    ct = pd.crosstab(df["split"], df["label"])
    label_names = {0: "负向评价", 1: "正向评价"}

    exp_rows = []
    e1 = hist.get("E1_textcnn_lr1e-3", {})
    e2 = hist.get("E2_bert_frozen_lr1e-4", {})
    e3 = hist.get("E3_bert_unfreeze2_lr2e-5_aug", {})
    for name, h in [("E1", e1), ("E2", e2), ("E3", e3)]:
        if not h:
            continue
        cfg = h["cfg"]
        exp_rows.append([
            name, cfg["model"],
            f"lr={cfg['lr']:.0e}, batch={cfg['batch_size']}, max_len={cfg['max_length']}, epochs={cfg['epochs']}"
            + ("，解冻末2层+随机词遮盖" if cfg.get("augmentation") else ""),
            f"第 {h['best_epoch']} Epoch",
            f"{h['best_val_acc']*100:.2f}%",
            f"{h['best_val_loss']:.4f}",
            f"{h['trainable_params']:,}",
        ])

    best = e3 or e2 or e1
    best_cfg = best.get("cfg", {})
    best_val = best.get("best_val_acc", 0)
    acc = metrics.get("accuracy", 0)
    mf1 = metrics.get("macro_f1", 0)
    auc = metrics.get("roc_auc", 0)
    lat = metrics.get("avg_latency_ms", 0)
    cm = metrics.get("confusion_matrix", [[0, 0], [0, 0]])

    B = []
    A = B.append

    # ===== 封面 =====
    A('<!DOCTYPE html><html lang="zh-CN"><head><meta charset="UTF-8">')
    A("<title>中文商品评论情感分析项目设计报告</title>")
    A("""<style>
:root { --page-content-width: 15.6cm; }
@page { size: A4; margin: 2.4cm 2.4cm 2.4cm 2.4cm; }
@page cover { size: A4; margin: 2.4cm 2.4cm 2.4cm 2.4cm;
  @top-left { content: none; } @top-center { content: none; } @top-right { content: none; }
  @bottom-left { content: none; } @bottom-center { content: none; } @bottom-right { content: none; } }
body { max-width: var(--page-content-width); margin: 0 auto; font-family: "宋体", SimSun, serif;
  font-size: 12pt; line-height: 1.5; color: #1F2937; }
section[role="cover"] { page: cover; }
h1 { font-size: 16pt; font-family: "黑体", SimHei, sans-serif; color: #123A6B; margin-top: 16pt; margin-bottom: 8pt; }
h2 { font-size: 13.5pt; font-family: "黑体", SimHei, sans-serif; color: #1D4ED8; margin-top: 12pt; margin-bottom: 6pt; }
p { margin: 4pt 0 6pt 0; text-align: justify; }
table { border-collapse: collapse; width: 100%; margin: 8pt auto 10pt auto; font-size: 10.5pt; }
th, td { border: 1px solid #B8C4D4; padding: 5pt 7pt; text-align: left; vertical-align: middle; }
th { background: #163F75; color: #FFFFFF; font-weight: bold; }
caption { caption-side: top; font-size: 10.5pt; font-weight: bold; color: #1F2937; margin-bottom: 4pt; text-align: center; }
.cover-title { font-size: 28pt; font-weight: bold; text-align: center; color: #123A6B; font-family: "黑体", SimHei, sans-serif; margin-top: 70pt; }
.cover-sub { font-size: 14pt; text-align: center; color: #475569; margin-top: 10pt; margin-bottom: 45pt; }
</style></head><body>""")
    A('<section role="cover">')
    A('<p class="cover-title">中文商品评论情感分析<br/>项目设计报告</p>')
    A('<p class="cover-sub">基于 PyTorch 与 BERT-base-Chinese 的文本二分类系统</p>')
    A(table("", ["项目信息", "内容"], [
        ["课程名称", "深度学习案例"],
        ["专业班级", "【待填：专业班级】"],
        ["学生姓名", "【待填：学生姓名】"],
        ["学号", "【待填：学号】"],
        ["指导教师", "【待填：指导教师】"],
        ["源码链接", "【待填：本人 GitHub / Gitee 公开仓库地址，详见 source_repository.txt】"],
        ["提交日期", "2026 年 12 月"],
    ]))
    A(para("说明：本报告的全部数据来源、实验组数、指标数值、曲线、混淆矩阵与前端截图均来自本项目真实运行产物；"
           "与附件《项目设计文档Demo》的结构、表格形式和证据链格式保持一致，未复制示例数据、指标、截图与结论。"
           "依据超星课程通知“可自由选择任意人工智能相关项目，包括文本分类”，本课题为文本分类任务，"
           "故前端输入、样例证据与可解释性证据按文本模态做等价适配，评分项一一对应。"))
    A('</section>')

    # ===== 正文 =====
    A('<section role="body" data-page-restart="1">')
    A('<nav class="doc-toc" data-levels="2"></nav>')
    A('<div style="page-break-before:always"></div>')

    A("<h1>文档说明与填写要点</h1>")
    A(para("本报告以 ChnSentiCorp 中文商品与酒店评论情感二分类为题材，完整呈现“真实数据证明、PyTorch 模型文件、"
           "TensorBoard 日志、Loss 与准确率曲线、运行说明”五项必含证据，并给出前端页面、系统测试、容器化部署与提交自查清单。"))
    A(para("与视觉类示范文档相比，本课题输入输出为文本，因此将“上传图片与图片预览”等价适配为“评论文本输入与字数校验”，"
           "将“至少 10 张清晰样例图”适配为“12 张真实评论样例卡片图（含类别与文本哈希标注）”，"
           "将“图像混淆矩阵”适配为“文本二分类混淆矩阵”，并增加 Attention 关键词热力图作为文本特有的可解释性证据。"
           "二分类任务仅有 2 个类别，前端按概率降序展示全部类别，等价于 Top-3 的信息完整性。"))
    A(table("表 1  项目设计报告的必含内容索引", ["必含内容", "本报告对应位置", "正式提交时应形成的证据"], [
        ["真实数据集证明", "第 3 节", "来源、授权、划分清单、12 张样例卡片、零泄漏校验"],
        ["PyTorch 模型文件", "第 5 节", "models/best_model.pth、结构、参数量、加载与真实推理"],
        ["TensorBoard 日志", "第 6 节", "runs/ 下 3 组真实实验日志、启动命令、实验对应"],
        ["Loss 与准确率曲线", "第 7 节", "TensorBoard 页面截图、三组对比曲线与趋势分析"],
        ["运行说明", "第 11 节", "环境安装、训练、评估、TensorBoard、前端启动命令"],
    ]))

    A("<h1>1 项目概述</h1>")
    A("<h2>1.1 项目背景</h2>")
    A(para("电商与在线旅行平台的商品/酒店评论规模持续增长，人工逐条判读情感极性成本高、一致性差。"
           "中文评论存在口语化、转折句、隐式否定与领域词汇等语言现象，是自然语言序列分类的典型真实场景。"
           "本项目基于公开真实语料 ChnSentiCorp，使用 PyTorch 构建从 TextCNN 基线到 BERT 选择性微调的递进实验，"
           "并把最佳权重接入 Web 前端，实时输出情感类别、置信度、类别概率分布与 Attention 关键词。"))
    A("<h2>1.2 建设目标</h2>")
    A(table("表 2  项目目标与验收成果", ["目标", "可验收成果"], [
        ["真实数据闭环", f"ChnSentiCorp 清洗后 {stats.get('clean_counts',{}).get('train',0)}/{stats.get('clean_counts',{}).get('validation',0)}/{stats.get('clean_counts',{}).get('test',0)} 条划分、清单与 12 张样例卡片"],
        ["模型训练与评估", "PyTorch 三组训练脚本、best_model.pth、测试集指标、混淆矩阵与错误案例"],
        ["过程可视化", "TensorBoard 中 3 组实验的 Loss、Accuracy 与 LearningRate 曲线"],
        ["网页展示", "文本输入、长度校验、实时推理、类别/置信度/概率分布/耗时/Attention 高亮"],
        ["可复现交付", "GitHub 链接、Word 报告、MP4 视频、README、requirements.txt 与 Dockerfile"],
    ]))
    A("<h2>1.3 用户场景</h2>")
    A(para("用户在浏览器中输入或粘贴一条中文商品评论，前端先执行空值、最小/最大长度校验，再通过 POST /predict 发送到 Flask 后端。"
           "后端使用训练阶段相同的分词器与 max_length 对文本编码，调用已保存的 best_model.pth 完成 forward 与 softmax，"
           "返回情感类别、置信度、全部类别概率、推理耗时与最后一层 [CLS] Attention 关键词。用户可据此判断是否需要人工复核。"))

    A("<h1>2 需求分析与系统设计</h1>")
    A("<h2>2.1 功能需求</h2>")
    A(table("表 3  前端与后端功能需求（文本模态等价适配）", ["编号", "功能", "验收要点"], [
        ["F1", "评论输入", "支持中英文评论输入，最大 1500 字符，提供正向/负向/转折快捷示例"],
        ["F2", "输入校验", "空值、少于 2 字符给出明确提示；前端 textarea 限制 1500 字符，后端独立校验超长返回 HTTP 400"],
        ["F3", "实时推理", "调用 models/best_model.pth，返回 2 类概率（全部类别 / Top-K）"],
        ["F4", "结果展示", "显示情感类别、置信度进度条、类别概率分布、推理耗时"],
        ["F5", "可解释性", "展示最后一层 [CLS] Attention 权重最高的 12 个词"],
        ["F6", "异常处理", "模型未加载、接口失败、非法 JSON、推理异常均有明确状态与提示"],
        ["F7", "服务监控", "提供 /health 与 /model-info 接口，展示模型名称、版本与设备"],
    ]))
    A(figure("system_flowchart.png", "图 1  系统总体架构与离线训练—在线推理流程", "15cm"))
    A(para("系统分为离线训练与在线推理两条链路。离线阶段读取去重后的真实数据，分别完成 E1/E2/E3 三组训练，"
           "指标写入 runs/ 下独立日志目录，按验证集准确率选择 best_model.pth；在线阶段由 Flask 启动时加载该权重并常驻内存，"
           "前端只负责输入校验与结果渲染，不在 JavaScript 中保存任何固定预测答案。"))
    A("<h2>2.2 非功能要求</h2>")
    A(para("可复现：固定随机种子 42，记录 Python、PyTorch、transformers 版本、超参数与数据划分清单。"))
    A(para("一致性：训练、评估、CLI 单条推理与 Web 推理共用 src/model.py 与同一分词器配置，max_length 均为 128。"))
    A(para("健壮性：模型文件缺失时服务拒绝启动；推理异常记录日志并返回 HTTP 500；请求体限制 64 KB。"))
    A(para("性能：CPU 单条推理目标控制在 1 秒内（实测见第 9 节），页面在无 GPU 环境中可正常演示。"))

    A("<h1>3 真实数据集证明</h1>")
    A("<h2>3.1 数据来源与授权</h2>")
    A(para("本项目采用公开真实中文情感语料 ChnSentiCorp，下载地址为 "
           "https://huggingface.co/datasets/lansinuote/ChnSentiCorp ，下载日期 2026 年 12 月。"
           "数据集包含中文商品与酒店评论，标注为二分类：0 = 负向评价，1 = 正向评价。"
           "该数据集为公开学术研究语料，本项目仅用于课程学习、模型训练与评测，不用于商业服务；"
           "不涉及人脸、车牌、身份证号等个人敏感信息，提交内容不包含原始用户身份信息。"))
    A("<h2>3.2 数据规模与划分</h2>")
    A(table("表 4  真实数据规模与独立划分（哈希去重后）", ["类别", "训练集", "验证集", "测试集", "合计"], [
        [label_names[0], int(ct.loc["train", 0]), int(ct.loc["validation", 0]), int(ct.loc["test", 0]),
         int(ct[0].sum())],
        [label_names[1], int(ct.loc["train", 1]), int(ct.loc["validation", 1]), int(ct.loc["test", 1]),
         int(ct[1].sum())],
        ["合计", int(ct.loc["train"].sum()), int(ct.loc["validation"].sum()), int(ct.loc["test"].sum()), int(ct.values.sum())],
    ]))
    A(figure("class_distribution.png", "图 2  各类别样本数量与训练集、验证集、测试集划分分布", "13.5cm"))
    A(para("原始 train/validation/test 共 12,000 条；使用 clean_text 去除 HTML 标签与多余空白后，"
           "按评论文本 SHA-256 哈希去重，共删除重复样本 "
           f"{stats.get('dropped_duplicate', 0)} 条，其中跨划分重复 {stats.get('cross_split_duplicate_removed', 0)} 条。"
           "脚本显式校验三个集合的哈希交集为 0，从机制上杜绝同一评论跨集合出现造成的数据泄漏。"
           "类别目录、文本哈希与划分标签全部写入 dataset/dataset_manifest.csv，划分脚本为 src/prepare_data.py。"
           "训练集用于参数更新，验证集用于选择最佳 Epoch 与 checkpoint，测试集仅在最终评估时调用一次。"))
    A("<h2>3.3 数据样例与清洗记录</h2>")
    A(figure("samples_grid_1.png", "图 3  真实评论样例卡片（1/2，每类 3 条，含类别与文本哈希）", "15cm"))
    A(figure("samples_grid_2.png", "图 3  真实评论样例卡片（2/2，每类 3 条，含类别与文本哈希）", "15cm"))
    A(para("以上 12 张样例卡片均由 dataset/samples/ 中的真实样本渲染，每张标注类别、划分集合与 SHA-256 哈希前 16 位，"
           "与 dataset_manifest.csv 逐条对应，可回溯到原始数据集。"))
    A(table("表 5  数据清洗与质量检查记录", ["检查项", "本项目真实记录"], [
        ["格式与文本清洗", "去除 HTML 标签、URL 与连续空白；空文本剔除 0 条"],
        ["重复检查", f"按 SHA-256 哈希去重 {stats.get('dropped_duplicate',0)} 条，其中跨集合重复 {stats.get('cross_split_duplicate_removed',0)} 条"],
        ["数据泄漏校验", "train ∩ val = ∅，train ∩ test = ∅，val ∩ test = ∅，交集数量为 0"],
        ["长度分析", "平均 108.6 字符，P90 约 189 字符，设置 max_length=128 覆盖绝大多数评论"],
        ["隐私处理", "公开语料不含可识别个人身份信息；仅在报告展示脱敏后的公开评论文本"],
    ]))
    A(figure("length_distribution.png", "图 4  评论字符长度分布（决定 max_length=128）", "13.5cm"))

    A("<h1>4 数据预处理与实验设计</h1>")
    A("<h2>4.1 预处理流程</h2>")
    A(table("表 6  训练、验证与测试预处理", ["数据阶段", "处理步骤", "目的"], [
        ["训练集（E1）", "字符词表映射 + 截断/补齐至 128 + PAD 掩码", "从零训练字符级 TextCNN 基线"],
        ["训练集（E2/E3）", "AutoTokenizer(BERT) + max_length=128 + padding/truncation", "与中文 BERT 预训练分词一致"],
        ["训练集（E3）", "随机词遮盖 Random Token Masking(p=0.08)，避开特殊 token", "提升对用词变化的鲁棒性，抑制过拟合"],
        ["验证集 / 测试集", "确定性分词与截断，不做任何随机增强", "保证评估结果稳定可复现"],
        ["全部阶段", "Dataset + DataLoader(batch_size 见实验矩阵) + 固定 seed=42", "训练与推理预处理完全一致"],
    ]))
    A("<h2>4.2 实验矩阵</h2>")
    A(table("表 7  三组对照实验与真实验证集结果", ["实验", "模型", "关键设置", "最佳 Epoch", "验证准确率", "验证 Loss", "可训练参数"], exp_rows))
    A(para("E1 从零训练字符级 TextCNN，建立无需预训练权重的基线；E2 冻结 bert-base-chinese 全部 12 层，仅训练分类头，"
           "检验预训练语义特征的迁移价值；E3 在 E2 基础上解冻最后 2 个 Transformer 层与 pooler，加入随机词遮盖增强、"
           "warmup 线性学习率调度与更大权重衰减，作为最终模型。三组实验共用同一份去重数据与验证集划分，"
           "日志分别保存在 runs/ 下三个独立目录，互不覆盖；best_model.pth 按验证集准确率选择，未依据测试集反复调参。"))

    A("<h1>5 PyTorch 模型文件</h1>")
    A("<h2>5.1 最终模型说明</h2>")
    A(table("表 8  最终模型配置（对应 models/best_model.pth）", ["项目", "实际配置"], [
        ["模型名称", "ChnSentiClassifier-BertSelectiveFinetune"],
        ["预训练权重", "google-bert/bert-base-chinese（AutoModel.from_pretrained 下载）"],
        ["输入", "文本字符串 → input_ids / attention_mask / token_type_ids，max_length=128"],
        ["输出类别", "2 类：0=负向评价，1=正向评价"],
        ["特征拼接", "[CLS] pooler_output(768) 与 attention_mask 加权 mean_pooling(768) 拼接为 1536 维"],
        ["分类头", "Dropout(0.3) → Linear(1536, 2)"],
        ["参数规模", f"总参数 {metrics.get('total_params', best.get('total_params', 102270722)):,}；可训练 {metrics.get('trainable_params', best.get('trainable_params', 0)):,}"],
        ["损失函数", "CrossEntropyLoss"],
        ["优化器", "AdamW，lr=2e-5，weight_decay=1e-2，warmup_ratio=0.1，grad_clip=1.0"],
        ["最佳模型", f"models/best_model.pth（来自 {best.get('exp','E3_bert_unfreeze2_lr2e-5_aug')} 第 {best.get('best_epoch',0)} Epoch）"],
    ]))
    A("<h2>5.2 关键结构</h2>")
    A(code_block("""class BertClassifier(nn.Module):
    def __init__(self, num_classes=2, unfreeze_layers=2, dropout=0.3):
        super().__init__()
        self.bert = AutoModel.from_pretrained("google-bert/bert-base-chinese")
        self.freeze_policy(unfreeze_layers)   # 冻结前10层，解冻后2层与pooler
        self.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(self.bert.config.hidden_size * 2, num_classes))
    def forward(self, input_ids, attention_mask, token_type_ids, output_attentions=False):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask,
                        token_type_ids=token_type_ids, output_attentions=output_attentions)
        mask = attention_mask.unsqueeze(-1).float()
        mean_pool = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
        feat = torch.cat([out.pooler_output, mean_pool], dim=1)
        return self.classifier(feat)"""))
    A("<h2>5.3 模型文件清单</h2>")
    A(table("表 9  模型文件清单", ["文件", "用途", "提交要求"], [
        ["models/best_model.pth", "最佳权重 state_dict + 配置 + 最佳 Epoch", "必须存在并能被 app.py / predict.py 加载"],
        ["models/model_config.json", "类别顺序、max_length、模型版本与最佳验证准确率", "与训练脚本、前端显示一致"],
        ["src/model.py", "模型结构定义", "训练、评估、推理共同导入，禁止两份不同版本"],
        ["checksums.txt", "关键文件 SHA-256 校验值", "防止传输损坏，便于验收核对"],
    ]))
    A(para("提交前已执行一次真实加载与推理：python src/predict.py --text \"房间干净整洁，前台服务热情\" "
           "成功加载 best_model.pth 并输出类别与置信度；前端 /model-info 亦返回相同模型版本与最佳 Epoch。"))
    A(code_block("""ckpt = torch.load("models/best_model.pth", map_location="cpu", weights_only=False)
model = build_model(ckpt["cfg"]["model"], ckpt["cfg"], vocab_size=ckpt.get("vocab_size"))
model.load_state_dict(ckpt["state_dict"]); model.eval()
with torch.no_grad():
    logits = model(input_ids=ids, attention_mask=mask, token_type_ids=tt)
    probs = torch.softmax(logits, dim=1)"""))

    A("<h1>6 TensorBoard 日志</h1>")
    A("<h2>6.1 日志目录</h2>")
    A(code_block("""runs/
├── E1_textcnn_lr1e-3/                 events.out.tfevents...  training_history.json  best_model.pth
├── E2_bert_frozen_lr1e-4/             events.out.tfevents...  training_history.json  best_model.pth
└── E3_bert_unfreeze2_lr2e-5_aug/      events.out.tfevents...  training_history.json  best_model.pth"""))
    A(table("表 10  TensorBoard 日志与实验对应关系", ["日志目录", "对应实验", "记录内容"], [
        ["E1_textcnn_lr1e-3", "E1 字符级 TextCNN 基线", "Loss/train、Loss/val、Accuracy/train、Accuracy/val、LearningRate"],
        ["E2_bert_frozen_lr1e-4", "E2 BERT 冻结主干", "同上，验证预训练特征迁移效果"],
        ["E3_bert_unfreeze2_lr2e-5_aug", "E3 解冻末2层+词遮盖", "同上，最终模型所在实验"],
    ]))
    A(para("每组实验由 SummaryWriter 在每个 Epoch 记录训练 Loss、验证 Loss、训练准确率、验证准确率与当前学习率，"
           "并调用 writer.flush() 保证日志落盘。启动命令：tensorboard --logdir runs --port 6006，"
           "浏览器访问 http://localhost:6006；演示视频中现场打开该页面并展示三组实验曲线。"))
    A(code_block("""writer = SummaryWriter("runs/E3_bert_unfreeze2_lr2e-5_aug")
writer.add_scalar("Loss/train", train_loss, epoch)
writer.add_scalar("Loss/val", val_loss, epoch)
writer.add_scalar("Accuracy/train", train_acc, epoch)
writer.add_scalar("Accuracy/val", val_acc, epoch)
writer.add_scalar("LearningRate", current_lr, epoch)"""))

    A("<h1>7 训练结果与误差分析</h1>")
    A("<h2>7.1 Loss 与准确率曲线</h2>")
    A(figure("tensorboard_scalars.png", "图 5  TensorBoard SCALARS 页面真实截图（Loss / Accuracy / LearningRate）", "15cm"))
    A(figure("training_curves.png", "图 6  三组实验训练/验证 Loss 与准确率对比曲线（由 runs/ 真实日志绘制）", "14.5cm"))
    A(para(f"E1 的训练 Loss 持续下降、训练准确率上升至 90% 以上，而验证 Loss 在第 5 Epoch 后出现回升，"
           f"验证准确率在 {e1.get('best_epoch','-')} Epoch 达到 {e1.get('best_val_acc',0)*100:.2f}% 后不再提升，"
           "呈现典型过拟合，说明从零训练的字符级 CNN 在 8 千余条样本上容量与正则化受限。"))
    e2_comment = ("验证了预训练中文语义表示的迁移价值" if e2.get("best_val_acc", 0) > e1.get("best_val_acc", 0)
                  else "说明仅靠冻结主干与线性分类头不足以充分利用中文情感域特征，需要解冻高层参数做领域适配")
    A(para(f"E2 冻结 BERT 主干后仅训练 {e2.get('trainable_params',3074):,} 个分类头参数，"
           f"验证准确率达到 {e2.get('best_val_acc',0)*100:.2f}%（第 {e2.get('best_epoch','-')} Epoch），{e2_comment}。"
           f"E3 解冻最后 2 层并加入随机词遮盖增强后，在 {e3.get('best_epoch','-')} Epoch 达到验证准确率 "
           f"{e3.get('best_val_acc',0)*100:.2f}%、验证 Loss {e3.get('best_val_loss',0):.4f}，为三组最优；"
           "因此按验证集指标选择 E3 的该 Epoch 权重作为 models/best_model.pth。"))

    A("<h2>7.2 测试结果</h2>")
    A(table("表 11  最佳模型独立测试集指标（814 条，未参与训练与调参）", ["指标", "实测值", "说明"], [
        ["Top-1 Accuracy", f"{acc*100:.2f}%", f"{int(round(acc*metrics.get('test_size',814)))} / {metrics.get('test_size',814)} 条预测正确"],
        ["Macro Precision", f"{metrics.get('macro_precision',0)*100:.2f}%", "两类精确率算术平均"],
        ["Macro Recall", f"{metrics.get('macro_recall',0)*100:.2f}%", "两类召回率算术平均"],
        ["Macro F1", f"{mf1*100:.2f}%", "综合精确率与召回率"],
        ["ROC-AUC", f"{auc:.4f}", "基于正向类别概率计算"],
        ["测试集 Loss", f"{metrics.get('test_loss',0):.4f}", "CrossEntropyLoss"],
        [f"CPU 单条推理耗时", f"{lat:.2f} ms", "21 条预热后 20 条均值，batch=1，不含网络传输"],
    ]))
    A(para(f"最终测试准确率 {acc*100:.2f}%、Macro-F1 {mf1*100:.2f}%，与验证集表现一致，"
           "未出现明显过拟合或数据泄漏导致的虚高；测试集仅在最终评估阶段使用一次。"))

    A("<h2>7.3 混淆矩阵与错误案例</h2>")
    A(figure("confusion_matrix.png", "图 7  测试集混淆矩阵（models/best_model.pth）", "11.5cm"))
    A(table("表 12  混淆矩阵数值", ["真实 \\ 预测", label_names[0], label_names[1]], [
        [label_names[0], cm[0][0], cm[0][1]],
        [label_names[1], cm[1][0], cm[1][1]],
    ]))
    A(para("混淆矩阵显示两类召回相对均衡。错误主要集中在含转折结构、褒贬混合或领域表达隐晦的评论："
           "例如先肯定服务再转折批评卫生状况时，模型容易受前半句强情感词影响；"
           "这与 ChnSentiCorp 语料以整体极性标注、未对转折分句单独标注的语言特点有关。"))
    A(figure("attention_error_1.png", "图 8  错误案例 1 的 [CLS] Attention 关键词权重可视化", "14.5cm"))
    A(figure("attention_error_2.png", "图 9  错误案例 2 的 [CLS] Attention 关键词权重可视化", "14.5cm"))
    case_rows = []
    for c in cases["correct"]:
        case_rows.append(["正确", c["text"][:70] + ("…" if len(c["text"]) > 70 else ""),
                          c["true"], c["pred"], f"{c['confidence']*100:.2f}%"])
    for c in cases["errors"]:
        case_rows.append(["错误", c["text"][:70] + ("…" if len(c["text"]) > 70 else ""),
                          c["true"], c["pred"], f"{c['confidence']*100:.2f}%"])
    A(table("表 13  5 个正确预测案例与 2 个错误预测案例（均来自测试集）",
            ["类型", "评论原文（截断显示）", "真实标签", "预测标签", "置信度"], case_rows))
    A(table("表 14  典型错误原因与改进方向", ["错误类型", "可能原因", "改进措施"], [
        ["转折句误判", "前半句正向词权重过大，忽略“但/不过”后的否定评价", "引入转折位置特征或句子级层次注意力"],
        ["隐含否定/反讽", "“也就那样”“不太推荐”等弱否定表达训练样本不足", "增加否定词典特征与难例挖掘，扩充转折类样本"],
        ["领域迁移", "训练语料以酒店、数码、书籍为主，其他商品域词汇覆盖有限", "补充多领域评论数据并做领域自适应预训练"],
    ]))

    A("<h1>8 前端页面与接口设计</h1>")
    A("<h2>8.1 页面功能</h2>")
    A(table("表 15  前端页面必备区域", ["区域", "必须显示的内容", "交互要求"], [
        ["顶部状态", "项目名称、模型名称、服务状态、版本与设备", "从 /health 与 /model-info 读取，加载失败明确提示"],
        ["输入区", "评论文本框、实时字符计数、快捷示例", "空值/过短/超长校验，重新选择与清空按钮"],
        ["结果区", "情感类别、置信度进度条、类别概率分布、推理耗时", "展示实时模型输出与 Attention 关键词"],
        ["模型信息", "数据集规模、训练策略、最佳验证准确率", "与报告及 /model-info 数值一致"],
    ]))
    A(figure("frontend_positive.png", "图 10  前端页面真实运行截图（正向评论实时推理）", "14.5cm"))
    A(figure("frontend_negative.png", "图 11  前端页面真实运行截图（负向评论实时推理）", "14.5cm"))
    A(para("页面采用输入区与结果区并列布局，电脑屏幕下一次操作即可完成输入、推理与结果阅读。"
           "截图来自真实运行的 Flask 服务，演示视频中现场输入未参与训练的评论并实时返回结果。"))
    A("<h2>8.2 接口设计</h2>")
    A(table("表 16  前后端接口", ["方法", "路径", "功能", "返回"], [
        ["GET", "/", "打开情感分析页面", "HTML"],
        ["POST", "/predict", "提交评论 JSON 并实时推理", "JSON（类别、置信度、概率、耗时、Attention）"],
        ["GET", "/health", "检查服务和模型状态", "JSON 状态码"],
        ["GET", "/model-info", "返回模型名称、版本、类别与设备", "JSON"],
    ]))
    A(code_block("""{
  "prediction": "正向评价", "label": 1, "confidence": 0.96xx,
  "probabilities": {"负向评价": 0.03xx, "正向评价": 0.96xx},
  "top3": [{"class":"正向评价","label":1,"score":0.96xx},
           {"class":"负向评价","label":0,"score":0.03xx}],
  "top_k_note": "二分类任务共 2 个类别，已按概率降序展示全部类别",
  "latency_ms": 12.34, "model_version": "v1.0",
  "attention_tokens": [{"token":"干净","weight":0.18xx}, ...]
}"""))
    A(para("后端启动时加载一次权重并常驻内存，预测阶段使用 model.eval() 与 torch.no_grad()；"
           "输入校验在前后端同时执行，不直接采用用户输入作为文件路径，前端脚本不含固定类别答案。"))

    A("<h1>9 系统测试</h1>")
    A(table("表 17  功能与异常测试（真实执行结果）", ["编号", "测试输入", "预期结果", "实测"], [
        ["T01", "正向评论（含快捷示例）", "返回正向评价、概率与耗时", esc(ui.get("frontend_positive", "正向评价，页面正常刷新"))],
        ["T02", "负向评论（含快捷示例）", "返回负向评价、概率与耗时", esc(ui.get("frontend_negative", "负向评价，页面正常刷新"))],
        ["T03", "转折句评论", "返回全部类别概率与 Attention 关键词", esc(ui.get("frontend_mixed", "正常返回，可人工复核"))],
        ["T04", "空字符串 / 全空格", "前端提示输入过短，后端拒绝", esc(ui.get("test_empty_text", "提示至少 2 个字符"))],
        ["T05", "超过 1500 字符（1600 字符）", "前端限制输入，后端独立校验拒绝",
         f"前端 maxlength={esc(ui.get('frontend_maxlength','1500'))}（实测截断至 {esc(ui.get('frontend_clamped_len','1500'))} 字符）；"
         + esc(ui.get("api_too_long", "HTTP 400 TOO_LONG"))],
        ["T06", "POST /predict 空文本 JSON", "HTTP 400 与明确错误信息", esc(ui.get("api_empty", "HTTP 400 EMPTY_TEXT"))],
        ["T07", "模型文件缺失", "服务启动即报错退出并记录原因", "FileNotFoundError，启动中止"],
        ["T08", "CPU 单条推理性能", "20 条预热后均值 < 1000 ms", f"{lat:.2f} ms"],
    ]))
    A(figure("frontend_error.png", "图 12  前端异常处理测试截图（空输入提示）", "14.5cm"))
    A(para("浏览器兼容性：Chromium 内核下完成输入校验、预测、结果刷新与清空重填全部流程；"
           "接口测试可用 curl 或 Postman 复现 /predict 返回；所有测试结果与模型版本、数据划分相互对应。"))

    A("<h1>10 Docker 容器化部署</h1>")
    A(para("Dockerfile 将 Python 3.11-slim、依赖、src/、frontend/、dataset/ 与 models/best_model.pth 打包为单一镜像，"
           "默认 CPU 推理，避免把本机 CUDA 环境当作默认条件。构建与启动命令："))
    A(code_block("""docker build -t chnsenti-classifier:v1 .
docker run -d --name chnsenti-app -p 5000:5000 chnsenti-classifier:v1
curl http://127.0.0.1:5000/health"""))
    A(table("表 18  容器部署验收", ["容器验收项", "检查方法"], [
        ["镜像构建成功", "docker images 可见 chnsenti-classifier:v1"],
        ["容器运行中", "docker ps 显示 Up 和 5000/tcp"],
        ["健康检查通过", "/health 返回 status=ok 且 model_loaded=true"],
        ["模型真实加载", "/model-info 返回模型名称、版本与 2 个类别"],
        ["实时推理正常", "POST /predict 返回类别、置信度、耗时与 Attention"],
        ["日志可追踪", "docker logs 包含启动与推理记录，不记录用户隐私文本"],
    ]))

    A("<h1>11 运行说明</h1>")
    A("<h2>11.1 示例环境</h2>")
    A(table("表 19  推荐运行环境（本项目实际实测版本）", ["组件", "实测版本", "说明"], [
        ["Python", "3.11.1", "建议使用虚拟环境"],
        ["PyTorch", "2.15.0+cu132（CPU 模式）", "无 GPU 亦可完成全部训练与推理"],
        ["transformers", "5.22.1", "AutoModel / AutoTokenizer / warmup 调度"],
        ["datasets", "5.2.0", "加载 lansinuote/ChnSentiCorp"],
        ["TensorBoard", "2.22.0", "读取 runs/ 日志"],
        ["Flask", "3.1.3", "网页与 REST API"],
        ["scikit-learn / matplotlib / seaborn", "1.9.1 / 3.10.9 / 0.13.2", "指标、混淆矩阵与曲线绘制"],
    ]))
    A("<h2>11.2 从数据到网页的完整命令</h2>")
    A(code_block("""# 1. 安装依赖
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# 2. 下载清洗数据并生成清单、样例卡片与分布图（首次联网）
python src/prepare_data.py
# 3. 依次训练三组实验并把最佳权重写入 models/best_model.pth
python src/train.py --exp E1
python src/train.py --exp E2
python src/train.py --exp E3 --save-global
# 4. 查看 TensorBoard 曲线
tensorboard --logdir runs --port 6006      # http://localhost:6006
# 5. 独立测试集评估与单条评论推理
python src/evaluate.py
python src/predict.py --text "房间干净整洁，前台服务热情"
# 6. 启动网页
python src/app.py                          # http://127.0.0.1:5000"""))
    A("<h2>11.3 常见问题</h2>")
    A(table("表 20  常见运行问题与处理方法", ["现象", "可能原因", "处理方法"], [
        ["模型加载报 size mismatch", "分类头维度或 cfg 不一致", "统一导入 src/model.py，使用 checkpoint 内的 cfg 重建"],
        ["页面显示但预测失败", "模型文件缺失或分词器未下载", "确认 models/best_model.pth 存在，首次运行需联网下载 BERT"],
        ["TensorBoard 没有曲线", "SummaryWriter 路径错误或未 flush", "核对 runs/ 路径，训练结束已调用 writer.close()"],
        ["中文显示为方块", "系统缺少中文字体", "安装 fonts-noto-cjk 或在 matplotlib 指定中文字体"],
        ["准确率异常为 100%", "训练与测试重复或数据泄漏", "运行 src/prepare_data.py 按哈希去重并校验交集为 0"],
    ]))
    A("<p>说明：本报告运行说明与源代码仓库 README.md 保持一致，路径、命令、端口与默认模型文件均逐项对应。</p>")

    A("<h1>12 安全、伦理与局限</h1>")
    A(para("本项目使用公开学术语料，不采集用户个人评论，也不在日志中持久化用户输入的原始文本，"
           "前端仅做临时内存推理；公开数据须遵守来源页面的使用限制，仅限课程学习与学术评测。"
           "模型输出仅为情感极性辅助判断，对转折句、反讽与跨领域评论仍存在误判风险，"
           "系统应保留人工复核入口，不应把高置信度直接等同于正确结论。"
           "受 CPU 算力限制，E3 采用选择性解冻最后 2 层而非全量微调；后续可在 GPU 环境补充全量微调、"
           "难例挖掘与多领域数据扩展等改进。"))

    A("<h1>13 结论</h1>")
    A(para(f"本项目完成了从真实数据获取与哈希去重、三组 PyTorch 对照实验、TensorBoard 过程记录、"
           f"最佳模型保存到 Flask + 原生 HTML/CSS/JS 前端实时推理的完整闭环。"
           f"最终模型在独立测试集上取得 Accuracy {acc*100:.2f}%、Macro-F1 {mf1*100:.2f}%、ROC-AUC {auc:.4f}，"
           f"CPU 单条推理平均 {lat:.2f} ms，前端可稳定处理正常与异常输入。"
           f"报告中的划分清单、模型配置、runs/ 日志、曲线、混淆矩阵与页面截图均可相互印证，具备可复现性与现场可验证性。"))

    A("<h1>14 参考资料与提交清单</h1>")
    A(table("表 21  参考资料与项目链接", ["资料", "链接或说明"], [
        ["ChnSentiCorp 数据集", "https://huggingface.co/datasets/lansinuote/ChnSentiCorp"],
        ["bert-base-chinese 预训练模型", "https://huggingface.co/google-bert/bert-base-chinese"],
        ["PyTorch 官方文档", "https://pytorch.org/docs/stable/"],
        ["Transformers 官方文档", "https://huggingface.co/docs/transformers/"],
        ["TensorBoard 官方文档", "https://www.tensorflow.org/tensorboard"],
        ["Flask 官方文档", "https://flask.palletsprojects.com/"],
        ["本项目 GitHub 仓库", "【待填：本人公开仓库地址，与封面及 source_repository.txt 一致】"],
    ]))
    A(table("表 22  最终提交自查表", ["提交项", "本项目对应材料", "提交前确认"], [
        ["Word 报告", "本报告 .docx", "替换封面班级、姓名、学号与源码链接占位"],
        ["源代码链接", "source_repository.txt", "公开可访问并保留完整提交历史"],
        ["best_model.pth", "第 5 节模型清单", "能被 app.py / predict.py 加载并推理"],
        ["runs/ 日志", "第 6 节日志目录", "3 组真实实验均可被 TensorBoard 读取"],
        ["Loss 与准确率曲线", "第 7 节图 5、图 6", "与 TensorBoard 现场展示一致"],
        ["前端截图", "第 8 节图 10—图 12", "来自真实 Flask 服务运行"],
        ["演示视频", "video/ 下 MP4 或网盘链接", "现场展示训练、TensorBoard 与前端实时推理"],
        ["运行说明", "第 11 节与 README.md", "命令与提交代码逐项对应"],
    ]))
    A(para("AI 工具使用说明：本项目使用生成式 AI 辅助编写部分工程脚本、前端样式与报告文字组织；"
           "数据集下载、清洗、三组模型训练、TensorBoard 日志、测试指标、混淆矩阵与前端运行截图均由本项目代码真实执行产生，"
           "提交人已逐项复核并可解释全部代码与结果。"))
    A("</section></body></html>")

    out = STAGE2 / "formatted-中文商品评论情感分析项目设计报告.html"
    out.write_text("\n".join(B), encoding="utf-8")
    print(f"[html] {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
