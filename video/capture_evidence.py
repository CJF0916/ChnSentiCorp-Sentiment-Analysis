"""用真实浏览器抓取 TensorBoard 与 Flask 前端运行截图，并执行前后端功能测试。

运行前需完成 E3 训练（models/best_model.pth 已存在）。
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from playwright.sync_api import sync_playwright

OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
VENV = Path(sys.executable)


def wait_http(url, timeout=60):
    import urllib.request
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(1)
    return False


def main():
    tensorboard = subprocess.Popen(
        [str(VENV.parent / "tensorboard"), "--logdir", str(ROOT / "runs"), "--port", "6006", "--bind_all"],
        cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    flask = subprocess.Popen(
        [str(VENV), str(ROOT / "src" / "app.py")],
        cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    results = {}
    try:
        assert wait_http("http://127.0.0.1:6006/", 90), "TensorBoard 启动失败"
        assert wait_http("http://127.0.0.1:5000/health", 90), "Flask 启动失败"
        print("[ok] TensorBoard :6006 与 Flask :5000 均已就绪", flush=True)

        raw_video = OUT / "raw_video"
        raw_video.mkdir(exist_ok=True)
        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                executable_path="/usr/bin/chromium",
                args=["--no-sandbox", "--disable-dev-shm-usage"],
            )
            context = browser.new_context(
                viewport={"width": 1280, "height": 720}, device_scale_factor=1,
                record_video_dir=str(raw_video), record_video_size={"width": 1280, "height": 720},
            )
            page = context.new_page()

            # 1) TensorBoard 曲线截图（展开 Loss 分组，确保 Loss / Accuracy / LearningRate 全部可见）
            page.set_viewport_size({"width": 1400, "height": 1700})
            page.goto("http://127.0.0.1:6006/#scalars", wait_until="networkidle", timeout=60000)
            page.wait_for_timeout(5000)
            try:
                loss_header = page.get_by_text("Loss", exact=True).first
                if loss_header.count():
                    loss_header.click()
                    page.wait_for_timeout(1500)
            except Exception as e:
                print("[warn] 展开 Loss 分组失败:", e, flush=True)
            page.screenshot(path=str(OUT / "tensorboard_scalars.png"), full_page=True)
            results["tensorboard"] = "outputs/tensorboard_scalars.png"
            page.set_viewport_size({"width": 1280, "height": 720})

            # 2) 前端初始页面
            page.goto("http://127.0.0.1:5000/", wait_until="networkidle", timeout=30000)
            page.wait_for_timeout(1200)
            page.screenshot(path=str(OUT / "frontend_initial.png"), full_page=True)

            # 3) 正向真实推理
            pos = "房间干净整洁，前台服务热情，早餐丰富，交通方便，下次还会再来，非常推荐！"
            page.fill("#comment-input", pos)
            page.click("#predict-btn")
            page.wait_for_selector("#result-body:not(.hidden)", timeout=60000)
            page.wait_for_timeout(400)
            page.screenshot(path=str(OUT / "frontend_positive.png"), full_page=True)
            results["frontend_positive"] = page.locator("#verdict").inner_text() + " | " + page.locator("#latency").inner_text()

            # 4) 负向真实推理
            neg = "房间隔音太差，半夜能听见走廊声音，空调坏了，服务态度也一般，很不满意。"
            page.fill("#comment-input", neg)
            page.click("#predict-btn")
            page.wait_for_timeout(2500)
            page.screenshot(path=str(OUT / "frontend_negative.png"), full_page=True)
            results["frontend_negative"] = page.locator("#verdict").inner_text() + " | " + page.locator("#latency").inner_text()

            # 5) 转折句（易错案例）
            mixed = "酒店位置确实很方便，但房间陈旧、卫生细节不到位，整体体验只能说一般，不太推荐。"
            page.fill("#comment-input", mixed)
            page.click("#predict-btn")
            page.wait_for_timeout(2500)
            page.screenshot(path=str(OUT / "frontend_mixed.png"), full_page=True)
            results["frontend_mixed"] = page.locator("#verdict").inner_text() + " | " + page.locator("#latency").inner_text()

            # 6) 异常输入测试：空文本
            page.fill("#comment-input", "   ")
            page.click("#predict-btn")
            page.wait_for_timeout(500)
            results["test_empty_text"] = page.locator("#input-error").inner_text()
            page.screenshot(path=str(OUT / "frontend_error.png"), full_page=True)

            # 7) 超长文本测试：textarea maxlength=1500 会截断输入，API 层独立校验 >1500
            page.fill("#comment-input", "很好" * 800)
            results["frontend_maxlength"] = page.locator("#comment-input").get_attribute("maxlength")
            results["frontend_clamped_len"] = len(page.locator("#comment-input").input_value())

            # 8) 接口层异常测试
            import urllib.request, urllib.error
            for tag, payload in [("api_empty", {"text": ""}), ("api_too_long", {"text": "很好" * 800})]:
                req = urllib.request.Request("http://127.0.0.1:5000/predict",
                                             data=json.dumps(payload).encode("utf-8"),
                                             headers={"Content-Type": "application/json"}, method="POST")
                try:
                    urllib.request.urlopen(req, timeout=10)
                    results[tag] = "unexpected 200"
                except urllib.error.HTTPError as e:
                    results[tag] = f"HTTP {e.code} {e.read().decode('utf-8')}"
            context.close()
            browser.close()

        (OUT / "ui_test_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)
    finally:
        flask.terminate()
        tensorboard.terminate()
        try:
            flask.wait(timeout=5); tensorboard.wait(timeout=5)
        except Exception:
            flask.kill(); tensorboard.kill()


if __name__ == "__main__":
    main()
