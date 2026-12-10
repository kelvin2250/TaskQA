"""Mở kết quả đã chấm trong `sealed_dev_test/` để báo cáo, có ghi nhật ký.

Nguyên tắc nghiên cứu của TaskQA:
  - Mọi quyết định chọn backbone, prompt, số shot BM25, ngưỡng Gated RAG, hay MBR đều thực hiện trên `dev` (5,146 câu).
  - Có thể mở điểm `dev_test` đã chấm của các run hoàn tất để báo cáo. Quy trình không giới hạn số lượt mở.
  - Mọi lần mở `sealed_dev_test` đều tự động ghi vào `runs/kaggle/unseal_audit.jsonl` để viết System Paper minh bạch.

Ví dụ:
    python tools/unseal_dev_test.py E4_lora_as_up --reason "Báo cáo kết quả Dev-test của run đã hoàn tất"
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import kaggle_run as kr  # noqa: E402

AUDIT_LOG = kr.RUNS_DIR / "unseal_audit.jsonl"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", help="tên experiment, experiment/name, hoặc đường dẫn thư mục run")
    ap.add_argument("--reason", required=True, help="lý do mở niêm phong dev_test (bắt buộc để lưu audit log)")
    args = ap.parse_args()

    run_dir, _ = kr.resolve_run(args.target)
    sealed = run_dir / "sealed_dev_test" / "dev_test_summary.json"
    if not sealed.exists():
        sys.exit(f"Không tìm thấy {sealed} (run chưa bật EVAL_DEV_TEST hoặc là bản smoke).")

    dt_sum = json.loads(sealed.read_text(encoding="utf-8"))
    sub_zip = run_dir / "submission_dev_test" / "task.zip"
    macro_f1 = float(dt_sum["BS_F1"])

    record = {
        "unsealed_at": datetime.now().isoformat(timespec="seconds"),
        "target": args.target,
        "run_dir": str(run_dir.relative_to(ROOT)),
        "reason": args.reason,
        "dev_test_BS_F1_100": round(macro_f1, 2),
        "dev_test_BS_F1_01": round(macro_f1 / 100.0, 4),
        "dev_test_BS_F1_raw_100": macro_f1,
        "n_qa": dt_sum.get("n_qa"),
        "by_lang": {k: round(float(v["BS_F1"]) / 100.0, 4) for k, v in (dt_sum.get("by_lang") or {}).items()},
    }
    AUDIT_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(AUDIT_LOG, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"=== UNSEALED DEV-TEST [{args.target}] ===")
    print(f"Lý do: {args.reason}")
    print(
        f"Dev-Test Macro BS-F1: {dt_sum['BS_F1']:.2f} (thang 0-1 BTC: {dt_sum['BS_F1']/100:.4f} vs mT5 baseline 0.5130) | "
        f"BS-P: {dt_sum['BS_P']:.2f} | BS-R: {dt_sum['BS_R']:.2f} | Script: {dt_sum['Script']:.2f}%"
    )
    for lg, m in (dt_sum.get("by_lang") or {}).items():
        print(f"  - {lg}: BS-F1 = {m['BS_F1']/100:.4f} ({m['BS_F1']:.2f}) | P={m['BS_P']:.1f} R={m['BS_R']:.1f} | Script={m['Script']:.1f}%")
    if sub_zip.exists():
        print(f"\nFile nộp EvalAI sẵn sàng tại: {sub_zip}")
    print(f"(Đã ghi nhật ký kiểm toán vào {AUDIT_LOG.relative_to(ROOT)})")


if __name__ == "__main__":
    main()
