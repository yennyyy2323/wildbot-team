"""收集資料：每秒存一張照片和一次 LiDAR，按 Ctrl+C 結束。不會讓車子或手臂移動。

存檔位置：logs/<時間>_collect_data/
    images/img_0001.jpg ...      相機照片（之後拿來標註 / 訓練 YOLO、調顏色閾值）
    scans/scan_0001.json ...     LiDAR（已轉成左正，含原始訊息）
    index.csv                    每一筆的時間、照片檔名、LiDAR 檔名、前方距離
    run.log                      完整 log

執行（在專案根目錄）：
    .\\.venv\\Scripts\\python.exe wildbot_workspace/team/field/collect_data.py --ip 192.168.x.x
    .\\.venv\\Scripts\\python.exe wildbot_workspace/team/field/collect_data.py --interval 0.5 --label panda_near
    .\\.venv\\Scripts\\python.exe wildbot_workspace/team/field/collect_data.py --backend sim
"""

from __future__ import annotations

import csv
import time

from common import make_parser, open_robot

from robot import NotConnectedError


def main():
    parser = make_parser("每隔一段時間存一張照片和一次 LiDAR，Ctrl+C 結束")
    parser.add_argument("--interval", type=float, default=1.0, help="間隔秒數（預設 1）")
    parser.add_argument("--duration", type=float, default=None, help="最多收集幾秒（預設無限，按 Ctrl+C 結束）")
    parser.add_argument("--label", default="", help="這次收集的標籤，會加進資料夾名稱，例如 panda_near")
    parser.add_argument("--no-camera", action="store_true", help="不存照片")
    parser.add_argument("--no-lidar", action="store_true", help="不存 LiDAR")
    args = parser.parse_args()
    if args.interval <= 0:
        raise SystemExit("--interval 必須 > 0")

    run_name = "collect_data" + (f"_{args.label}" if args.label else "")
    with open_robot(args, run_name) as robot:
        log = robot.log
        robot.cfg["log"]["save_images"] = True      # 這支程式的目的就是存檔，強制打開
        robot.cfg["log"]["save_scans"] = True
        robot.cfg["log"]["image_every"] = 1
        robot.cfg["log"]["scan_every"] = 1
        channels = [c for c, off in (("camera", args.no_camera), ("lidar", args.no_lidar)) if not off]
        if not channels:
            raise SystemExit("--no-camera 和 --no-lidar 不能同時用")
        index_path = robot.run_dir / "index.csv"
        count = images = scans = failures = 0
        start = time.monotonic()
        with open(index_path, "w", newline="", encoding="utf-8-sig") as f:   # utf-8-sig：Excel 開中文不會亂碼
            writer = csv.writer(f)
            writer.writerow(["index", "unix_time", "elapsed_s", "image_file", "scan_file",
                             "front_m", "nearest_m", "nearest_deg", "error"])
            try:
                robot.wait_ready(channels=channels, timeout=args.wait)
                log.info("開始收集：每 %.1f 秒一筆，存到 %s（按 Ctrl+C 結束）", args.interval, robot.run_dir)
                next_time = time.monotonic()
                while args.duration is None or time.monotonic() - start < args.duration:
                    count += 1
                    row = {"image_file": "", "scan_file": "", "front_m": "", "nearest_m": "",
                           "nearest_deg": "", "error": ""}
                    errors = []
                    if not args.no_camera:
                        try:
                            robot.get_image()
                            images += 1
                            row["image_file"] = f"images/img_{robot._image_count:04d}.jpg"
                        except (TimeoutError, ValueError, NotConnectedError) as error:
                            errors.append(f"camera: {error}")
                    if not args.no_lidar:
                        try:
                            scan = robot.get_lidar()
                            scans += 1
                            row["scan_file"] = f"scans/scan_{scan.index:04d}.json"
                            dist, ang = scan.nearest()
                            row.update(front_m=f"{scan.front_distance():.3f}", nearest_m=f"{dist:.3f}",
                                       nearest_deg="" if ang is None else f"{ang:.1f}")
                        except (TimeoutError, ValueError, NotConnectedError) as error:
                            errors.append(f"lidar: {error}")
                    if errors:
                        failures += 1
                        row["error"] = " | ".join(errors)
                        log.warning("第 %d 筆有錯誤：%s", count, row["error"])
                    writer.writerow([count, f"{time.time():.3f}", f"{time.monotonic() - start:.2f}",
                                     row["image_file"], row["scan_file"], row["front_m"],
                                     row["nearest_m"], row["nearest_deg"], row["error"]])
                    f.flush()
                    if count % 10 == 0:
                        log.info("已收集 %d 筆（照片 %d、LiDAR %d、失敗 %d）", count, images, scans, failures)
                    # 固定節奏：下一筆的時間 = 上一筆 + interval（落後太多就從現在重新算）
                    next_time += args.interval
                    delay = next_time - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                    else:
                        next_time = time.monotonic()
            except KeyboardInterrupt:
                log.info("Ctrl+C → 結束收集")
            except NotConnectedError as error:
                log.error("連線問題：%s", error)
        elapsed = time.monotonic() - start
        log.info("完成：%d 筆，照片 %d 張、LiDAR %d 次、失敗 %d 筆，共 %.0f 秒", count, images, scans, failures, elapsed)
        log.info("資料夾：%s", robot.run_dir)
        robot.save_json("collect_summary.json", {"records": count, "images": images, "scans": scans,
                                                 "failures": failures, "elapsed_s": elapsed,
                                                 "interval_s": args.interval, "label": args.label})


if __name__ == "__main__":
    main()
