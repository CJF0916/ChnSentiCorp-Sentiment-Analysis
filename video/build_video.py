"""合成 5~8 分钟真实演示视频 MP4：真实浏览器录屏 + 真实截图 + 中文讲解语音 + 字幕。

依赖：ffmpeg、edge-tts、Pillow。所有画面均来自本项目真实运行结果。
"""
import asyncio
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
VIDEO = ROOT / "video"
FIG = ROOT / "report" / "figures"
TMP = VIDEO / "_tmp"
TMP.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))

import edge_tts
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
W, H = 1280, 720


def font(size):
    return ImageFont.truetype(FONT, size) if Path(FONT).exists() else ImageFont.load_default()


def probe_duration(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "default=nw=1:nk=1", str(path)], capture_output=True, text=True)
    return float(r.stdout.strip())


async def tts(text, out_mp3):
    # 在线神经语音优先，限流时自动切换音色；全部失败则用本地 espeak-ng 兜底
    for voice in ["zh-CN-YunxiNeural", "zh-CN-XiaoxiaoNeural", "zh-CN-XiaoyiNeural"]:
        try:
            c = edge_tts.Communicate(text, voice, rate="-16%")
            await c.save(str(out_mp3))
            if Path(out_mp3).exists() and Path(out_mp3).stat().st_size > 1000:
                return
        except Exception as e:
            print(f"[tts warn] {voice}: {type(e).__name__}", flush=True)
    wav = Path(out_mp3).with_suffix(".wav")
    subprocess.run(["espeak-ng", "-v", "zh", "-s", "150", "-w", str(wav), text], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), str(out_mp3)], check=True)


def wrap(text, max_chars=58):
    lines, cur = [], ""
    for ch in text:
        cur += ch
        if len(cur) >= max_chars:
            # 避免把一个连续数字（如 8249）拆到两行
            if ch.isdigit():
                k = len(cur)
                while k > 0 and cur[k - 1].isdigit():
                    k -= 1
                if 0 < k < len(cur) and k > len(cur) - 8:
                    lines.append(cur[:k])
                    cur = cur[k:]
                    continue
            lines.append(cur)
            cur = ""
    if cur:
        lines.append(cur)
    return lines


def make_frame(image_path, title, subtitle, out_png):
    img = Image.new("RGB", (W, H), "#0F172A")
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 62], fill="#163463")
    d.text((28, 15), title, fill="#FFFFFF", font=font(24))
    # 主体图等比缩放居中
    if image_path and Path(image_path).exists():
        src = Image.open(image_path).convert("RGB")
        max_w, max_h = W - 60, H - 62 - 118
        scale = min(max_w / src.width, max_h / src.height)
        nw, nh = int(src.width * scale), int(src.height * scale)
        src = src.resize((nw, nh), Image.LANCZOS)
        img.paste(src, ((W - nw) // 2, 62 + (max_h - nh) // 2))
    # 底部字幕区
    d.rectangle([0, H - 112, W, H], fill="#111C30")
    y = H - 102
    for line in wrap(subtitle, 58)[:3]:
        d.text((28, y), line, fill="#F8FAFC", font=font(19))
        y += 27
    img.save(out_png)


def make_clip(idx, image_path, title, subtitle):
    audio = TMP / f"clip_{idx:02d}.mp3"
    frame = TMP / f"clip_{idx:02d}.png"
    clip = TMP / f"clip_{idx:02d}.mp4"
    asyncio.run(tts(subtitle, audio))
    dur = probe_duration(audio)
    make_frame(image_path, title, subtitle, frame)
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-loop", "1", "-i", str(frame), "-i", str(audio),
           "-vf", f"fade=t=in:st=0:d=0.4,fade=t=out:st={max(0,dur-0.4):.2f}:d=0.4",
           "-c:v", "libopenh264", "-r", "24",
           "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2", "-t", f"{dur+0.4:.2f}",
           "-pix_fmt", "yuv420p", str(clip)]
    subprocess.run(cmd, check=True)
    print(f"[clip {idx}] {dur:.1f}s | {title}", flush=True)
    return clip


def main():
    metrics = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    stats = json.loads((ROOT / "dataset" / "dataset_stats.json").read_text(encoding="utf-8"))
    clips = []

    clips.append(make_clip(1, FIG / "system_flowchart.png",
        "中文商品评论情感分析项目 · 选题与目标",
        "各位老师好，我的项目是中文商品评论情感分析。依据课程通知，本课题选择文本分类方向，"
        "基于公开真实语料 ChnSentiCorp 与 PyTorch 搭建二分类系统，目标是从真实数据、三组对照实验、"
        "TensorBoard 日志，到 Web 前端实时推理，形成完整可复现的证据链。"))

    clips.append(make_clip(2, FIG / "class_distribution.png",
        "真实数据来源、清洗与划分",
        f"数据来自 Hugging Face 的 lansinuote/ChnSentiCorp，原始共 12,000 条中文商品与酒店评论。"
        f"按文本 SHA-256 哈希去重 {stats.get('dropped_duplicate',0)} 条，其中跨集合重复 "
        f"{stats.get('cross_split_duplicate_removed',0)} 条被全部剔除，最终形成 "
        f"{stats.get('clean_counts',{}).get('train',0)} 条训练、{stats.get('clean_counts',{}).get('validation',0)} 条验证、"
        f"{stats.get('clean_counts',{}).get('test',0)} 条测试，三集合交集为零，无数据泄漏。"))

    clips.append(make_clip(3, FIG / "samples_grid_1.png",
        "真实评论样例与清洗记录",
        "屏幕上展示的是从数据集中抽取的真实评论样例卡片，每张标注情感类别、划分集合与文本哈希，"
        "可与 dataset_manifest.csv 逐条对应。评论平均长度约 109 字符，因此统一设置最大长度 128，"
        "使用 bert-base-chinese 分词器完成编码。"))

    clips.append(make_clip(4, FIG / "system_flowchart.png",
        "模型结构与三组对照实验",
        "实验共三组：E1 是从零训练的字符级 TextCNN 基线；E2 冻结 BERT 主干，仅训练分类头；"
        "E3 解冻最后两层 Transformer，加入随机词遮盖增强与 warmup 学习率调度，"
        "使用 CLS 与平均池化拼接特征，按验证集准确率保存为 best_model.pth。"))

    clips.append(make_clip(5, FIG / "tensorboard_scalars.png",
        "TensorBoard 现场日志与 Loss 曲线",
        "这是运行 tensorboard --logdir runs 后的真实 SCALARS 页面，记录了三组实验每个 Epoch 的"
        "训练 Loss、验证 Loss、训练准确率、验证准确率和当前学习率。E1 后期验证 Loss 回升，呈现过拟合；"
        "E3 收敛最稳定，验证准确率最高。"))

    clips.append(make_clip(6, FIG / "training_curves.png",
        "三组实验曲线对比分析",
        f"从对比曲线可以看出，冻结 BERT 主干的 E2 提升有限，而解冻高层并加入词遮盖增强后的 E3 明显收敛更稳，"
        f"在最佳 Epoch 达到验证准确率 {json.loads((ROOT/'runs'/'E3_bert_unfreeze2_lr2e-5_aug'/'training_history.json').read_text())['best_val_acc']*100:.2f}%。"
        "所有曲线均由 runs/ 中的真实日志绘制，与报告图表和现场 TensorBoard 完全一致。"))

    # 真实浏览器录屏片段（TensorBoard 与前端实时操作）
    webm = None
    for p in sorted((OUT / "raw_video").glob("*.webm")):
        webm = p
    if webm:
        live = TMP / "clip_live.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(webm),
                        "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono",
                        "-vf", "scale=1280:720", "-r", "24", "-c:v", "libopenh264", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-b:a", "128k", "-shortest", str(live)], check=True)
        clips.append(live)
        print(f"[clip live] {probe_duration(live):.1f}s | 真实浏览器现场操作录屏", flush=True)

    clips.append(make_clip(7, FIG / "frontend_positive.png",
        "前端页面实时推理演示",
        "接下来是 Flask 前端的真实运行效果。输入一条正向评论后，页面校验长度并发送 POST /predict，"
        "后端加载保存的 best_model.pth 实时计算，返回情感类别、置信度、两类概率分布、耗时以及"
        "对分类贡献最大的 Attention 关键词，全程没有写死任何预测结果。"))

    clips.append(make_clip(8, FIG / "frontend_negative.png",
        "负向评论与异常输入处理",
        "换一条负向评论后页面立即刷新为负向评价；空输入与超长输入会触发前后端双重校验并给出明确提示，"
        "模型文件缺失时服务拒绝启动，保证异常情况下不会返回误导性结果。"))

    clips.append(make_clip(9, FIG / "confusion_matrix.png",
        "测试集指标、混淆矩阵与错误案例",
        f"在 814 条独立测试集上，最终模型取得准确率 {metrics.get('accuracy',0)*100:.2f}%、"
        f"Macro-F1 {metrics.get('macro_f1',0)*100:.2f}%、ROC-AUC {metrics.get('roc_auc',0):.4f}，"
        f"CPU 单条推理平均 {metrics.get('avg_latency_ms',0):.2f} 毫秒。"
        "混淆矩阵显示两类召回均衡。"))

    clips.append(make_clip(10, FIG / "attention_error_1.png",
        "误差分析与可解释性",
        "错误案例主要集中在转折句和隐含否定评论，模型有时受前半句强情感词影响。"
        "通过最后一层 CLS Attention 权重可视化，可以看到模型关注的关键词，为误差诊断和改进提供依据。"))

    clips.append(make_clip(12, FIG / "attention_error_2.png",
        "错误案例 2 与难例归因",
        "再看第二个错误案例。最后一层 CLS Attention 权重显示，模型把高权重分配给了前半句的正面描述词，"
        "而弱化了转折之后的否定表达。报告表 13 给出了测试集中 5 条正确案例与 2 条错误案例的完整原文、"
        "真实标签、预测标签与置信度，可与混淆矩阵和此处热力图逐条互证。"))

    clips.append(make_clip(11, FIG / "frontend_error.png",
        "项目总结、不足与后续改进",
        "综上，本项目完成了真实数据、三组 PyTorch 实验、TensorBoard 日志、最佳权重保存与"
        "Web 实时推理的完整闭环。受 CPU 算力限制，后续可在 GPU 环境尝试全量微调、"
        "转折句难例挖掘与多领域评论扩展，进一步提升复杂语义场景的鲁棒性。谢谢各位老师。"))

    # 拼接
    concat = TMP / "concat.txt"
    concat.write_text("".join(f"file '{c}'\n" for c in clips), encoding="utf-8")
    final = VIDEO / "中文商品评论情感分析_演示.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                    "-i", str(concat), "-c:v", "libopenh264", "-r", "24", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(final)], check=True)
    (VIDEO / "演示视频链接.txt").write_text(
        "演示视频：随压缩包提交 MP4 文件 video/中文商品评论情感分析_演示.mp4\n"
        "如需网盘链接：【待填：上传后的长期有效网盘链接与提取码】\n"
        f"视频时长：{probe_duration(final)/60:.2f} 分钟\n"
        "内容：项目介绍、真实数据与样例、模型与训练、TensorBoard 曲线、前端实时推理、测试与误差分析、总结。\n",
        encoding="utf-8")
    print(f"[final video] {final}  {probe_duration(final)/60:.2f} min", flush=True)


if __name__ == "__main__":
    main()
