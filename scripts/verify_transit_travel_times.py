#!/usr/bin/env python3
"""Read-only OTP audit. Put in the project's scripts directory.

Uses the SAME PLAN_QUERY, config loader, forecast files and shortest-duration
selection as 13_run_multimodal_benchmarks.py. Never rewrites benchmark results.

Example (from project root):
python scripts/verify_transit_travel_times.py --config configs/base_competitive.yaml --scenario-id 0 --limit 40

Outputs: requests.csv, itineraries.csv, legs.csv, raw/*.json, explanation.txt.
All durations are seconds. No additional GraphQL fields are required.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def timestamp(value):
    if not value:
        return None
    result = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if result.utcoffset() is None:
        raise ValueError(f"Timestamp lacks timezone: {value}")
    return result


def seconds(start, end):
    a, b = timestamp(start), timestamp(end)
    return (b - a).total_seconds() if a is not None and b is not None else None


def analyse(node, departure, key, candidate):
    """Scheduled leg durations/gaps are diagnostics, not extra time charges."""
    start, end = node.get("start"), node.get("end")
    duration = seconds(start, end)
    leg_rows, modes = [], []
    previous_end = start
    all_complete = True
    duration_sum = gap_sum = 0.0
    walk_sum = transit_sum = other_sum = 0.0
    legacy_transit_count = 0
    for index, leg in enumerate(node.get("legs") or []):
        mode = str(leg.get("mode", "")).upper()
        modes.append(mode)
        is_legacy_transit = mode not in {"WALK", "BICYCLE", "CAR"}
        legacy_transit_count += int(is_legacy_transit)
        ls = ((leg.get("from") or {}).get("departure") or {}).get("scheduledTime")
        le = ((leg.get("to") or {}).get("arrival") or {}).get("scheduledTime")
        ld = seconds(ls, le)
        gap = seconds(previous_end, ls)
        if ld is None or gap is None:
            all_complete = False
        else:
            duration_sum += ld
            gap_sum += gap
            if mode == "WALK":
                walk_sum += ld
            elif is_legacy_transit:
                transit_sum += ld
            else:
                other_sum += ld
        leg_rows.append(dict(**key, candidate_index=candidate, leg_index=index,
                             mode=mode, scheduled_start=ls, scheduled_end=le,
                             scheduled_duration_sec=ld, preceding_gap_sec=gap))
        previous_end = le
    tail = seconds(previous_end, end)
    complete = bool(leg_rows) and all_complete and tail is not None
    if complete:
        gap_sum += tail
    row = dict(**key, candidate_index=candidate, start=start, end=end,
               duration_sec=duration,
               requested_departure_to_start_sec=seconds(departure, start),
               requested_departure_to_arrival_sec=seconds(departure, end),
               modes="|".join(modes), pure_walk=bool(modes) and all(m == "WALK" for m in modes),
               legacy_transit_leg_count=legacy_transit_count,
               transfers_legacy_estimate=max(0, legacy_transit_count - 1),
               scheduled_times_complete=complete,
               scheduled_walk_sec=walk_sum if complete else None,
               scheduled_transit_sec=transit_sum if complete else None,
               scheduled_other_sec=other_sum if complete else None,
               scheduled_leg_sum_sec=duration_sum if complete else None,
               scheduled_gap_sum_sec=gap_sum if complete else None,
               scheduled_tail_gap_sec=tail,
               decomposition_residual_sec=(duration-duration_sum-gap_sum)
               if complete and duration is not None else None,
               negative_scheduled_leg_or_gap=any(
                   (r[k] is not None and r[k] < 0)
                   for r in leg_rows for k in ("scheduled_duration_sec", "preceding_gap_sec"))
                   or (tail is not None and tail < 0))
    return row, leg_rows


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or ["status"])
        writer.writeheader()
        writer.writerows(rows)


EXPLANATION = """公交时间核验说明

1. 本脚本直接使用项目 benchmark.otp.PLAN_QUERY，不修改现有查询模式、候选数量或选择规则。
   读取同一 forecast_dir/forecast_scenario_XXX.parquet，统一采用配置中的 departure_datetime。
   默认检查前40条请求；--limit 0 检查全部。未指定 scenario-id 时按文件排序取样。
2. duration_sec = 行程 end - start，是现有代码选择最短方案及判断15分钟可达的时间。
   requested_departure_to_start_sec 是指定出发时刻至实际行程开始的间隔，现有duration没有计入。
   此间隔不一定全部是站台等车；也可能是推迟离家出发。
   requested_departure_to_arrival_sec = 指定出发时刻至到达目的地。
   两个可达标志仅供诊断，不会替换论文结果；后者也未重新优化为最早到达方案。
3. legs.csv记录每段模式、计划起止时间、持续时间及前置间隔。
   scheduled_gap_sum_sec包括段间以及行程首尾的时间间隔，可用于检查等待是否落在行程内。
   它不是OTP官方waitingTime字段，不能直接断言全部是等车或换乘等待。
   scheduled_walk/transit等时间来自scheduledTime；若行程start/end受实时信息影响，可能不完全吻合。
   分解残差或负间隔提示需要检查raw JSON，不能自动补齐或当作零。
4. transfers_legacy_estimate复现原代码：非WALK/BICYCLE/CAR段数减一。
   它不是官方numberOfTransfers；未知模式也会按原规则计入，须结合modes检查。
   换乘步行和等车若已在行程起止范围内，不要再加到duration上。
5. 原查询允许纯步行方案。pure_walk=True表示该候选没有公交乘车段；
   若它被原规则选中，不能把它解释为实际乘公交的结果。
6. 原查询未读取walkTime、waitingTime、numberOfTransfers等额外字段。
   本脚本不猜测API字段是否支持，使用现有分段字段核验并保留原始响应。
7. 服务时段：本次响应只反映指定出发日期/时间下服务器加载的GTFS及路由设置。
   返回空方案不能单独证明GTFS无服务，还需检查服务日历、路由范围和服务器日志。
   本脚本不验证GTFS版本、完整服务日历，也不核验DRT接载延迟或步行路由。
8. 与历史benchmark的差值只作线索；GTFS/OTP数据或配置更新也可能导致差异。
   error表示查询/解析失败，no_itinerary表示成功查询但没有可选方案，两者不同。
   原始查询及响应见raw；脚本不覆盖任何benchmark文件。
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base_competitive.yaml")
    parser.add_argument("--scenario-id", type=int)
    parser.add_argument("--limit", type=int, default=40, help="Total requests; 0 = all")
    parser.add_argument("--output-dir", default="outputs/transit_time_verification")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be >= 0")
    import pandas as pd
    import requests
    from config import load_config, path_from_config
    from benchmark.otp import PLAN_QUERY

    cfg = load_config(args.config)
    otp = cfg["otp"]
    if not otp.get("enabled", True):
        raise ValueError("otp.enabled is false; enable OTP for live verification")
    departure = otp["departure_datetime"]
    timestamp(departure)  # Require timezone rather than silently assuming one.
    forecast = path_from_config(cfg, "forecast_dir")
    paths = ([forecast / f"forecast_scenario_{args.scenario_id:03d}.parquet"]
             if args.scenario_id is not None else sorted(forecast.glob("forecast_scenario_*.parquet")))
    if not paths:
        raise FileNotFoundError(f"No forecast_scenario_*.parquet in {forecast}")
    out = Path(args.output_dir)
    # Separate runs so earlier audit evidence is retained.
    out = out / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    (out / "raw").mkdir(parents=True, exist_ok=False)
    (out / "explanation.txt").write_text(EXPLANATION, encoding="utf-8-sig")
    (out / "run_settings.json").write_text(json.dumps(dict(
        config=str(Path(args.config).resolve()), endpoint=otp["graphql_endpoint"],
        departure_datetime=departure, first_itineraries=int(otp["first_itineraries"]),
        forecast_files=[str(p) for p in paths], limit=args.limit), indent=2), encoding="utf-8")
    totals, candidates, legs = [], [], []
    with requests.Session() as session:
        for path in paths:
            sid = int(path.stem.split("_")[-1])
            frame = pd.read_parquet(path)
            required = ["request_id", "origin_lon", "origin_lat", "destination_lon", "destination_lat"]
            missing = set(required) - set(frame.columns)
            if missing:
                raise ValueError(f"{path}: missing columns {sorted(missing)}")
            historical_path = path_from_config(cfg, "benchmark_dir") / f"scenario_{sid:03d}.parquet"
            historical = pd.read_parquet(historical_path) if historical_path.exists() else None
            for position, (_, request) in enumerate(frame.iterrows()):
                if args.limit and len(totals) >= args.limit:
                    break
                key = dict(scenario_id=sid, request_id=str(request["request_id"]))
                summary = dict(**key, requested_departure=departure)
                variables = dict(originLat=float(request.origin_lat), originLon=float(request.origin_lon),
                                 destinationLat=float(request.destination_lat), destinationLon=float(request.destination_lon),
                                 departure=departure, first=int(otp["first_itineraries"]))
                raw = dict(query=PLAN_QUERY, variables=variables)
                try:
                    if not all(math.isfinite(variables[k]) for k in ("originLat", "originLon", "destinationLat", "destinationLon")):
                        raise ValueError("Non-finite coordinates")
                    response = session.post(otp["graphql_endpoint"], json=raw.copy(), timeout=int(otp.get("timeout_sec", 90)))
                    raw["http_status"] = response.status_code
                    raw["response_text"] = response.text
                    response.raise_for_status()
                    payload = response.json()
                    raw["response"] = payload
                    if payload.get("errors"):
                        raise RuntimeError(json.dumps(payload["errors"], ensure_ascii=False))
                    connection = (payload.get("data") or {}).get("planConnection")
                    if connection is None:
                        raise ValueError("Missing/null data.planConnection")
                    valid = []
                    for i, edge in enumerate(connection.get("edges") or []):
                        node = (edge or {}).get("node") or {}
                        if not node.get("start") or not node.get("end"):
                            continue  # Same eligibility as original OTP client.
                        item, parts = analyse(node, departure, key, i)
                        valid.append(item)
                        legs.extend(parts)
                    selected = min(valid, key=lambda x: x["duration_sec"], default=None)
                    for item in valid:
                        item["selected_by_existing_rule"] = item is selected
                    candidates.extend(valid)
                    summary.update(status="ok" if selected else "no_itinerary", candidate_count=len(valid))
                    if selected:
                        summary.update(selected)
                        summary.update(within_15min_existing=selected["duration_sec"] <= 900,
                                       within_15min_from_requested_departure=selected["requested_departure_to_arrival_sec"] <= 900)
                        if historical is not None and "request_id" in historical:
                            matched = historical[historical.request_id.astype(str) == key["request_id"]]
                            if len(matched) == 1 and "transit_time_sec" in matched:
                                old = matched.iloc[0]["transit_time_sec"]
                                if pd.notna(old):
                                    summary.update(historical_transit_time_sec=float(old),
                                                   difference_from_historical_sec=selected["duration_sec"] - float(old))
                except Exception as exc:
                    summary.update(status="error", error=f"{type(exc).__name__}: {exc}")
                    raw["error"] = summary["error"]
                (out / "raw" / f"scenario_{sid:03d}_row_{position:06d}.json").write_text(
                    json.dumps(raw, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
                totals.append(summary)
                # Incremental saving preserves completed evidence if a later query is interrupted.
                write_csv(out / "requests.csv", totals)
                write_csv(out / "itineraries.csv", candidates)
                write_csv(out / "legs.csv", legs)
                print(f"scenario={sid:03d} request={key['request_id']} status={summary['status']}", flush=True)
            if args.limit and len(totals) >= args.limit:
                break
    print(f"Audit complete: {len(totals)} requests. Output: {out.resolve()}")


if __name__ == "__main__":
    main()
